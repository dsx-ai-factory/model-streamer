# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark itself: which tests to run, and one fresh measured process per run."""
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from . import (DISK_READ_MIN, ENTRY, GIB, GPU_IDLE_GIB, LEFT_MAX_BYTES, LEFT_WAIT_S, QUIET_READ_MAX, QUIET_S, SCRATCH, SKIPPED, TESTS,
               TIMEOUT_S, group_of, is_dist, is_vllm, loader_of)
from .files import describe, evict, is_remote, model_files
from .profile import get_profile
from .report import report


def gpu_memory_gib():
    """The memory of each GPU on this machine, in GiB; empty without a GPU or without torch."""
    try:
        import torch
        return [torch.cuda.get_device_properties(i).total_memory / GIB for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def gpu_count():
    return len(gpu_memory_gib())


def gpu_used_gib(env=None):
    """The memory already in use on each GPU the tests can see, in GiB, as nvidia-smi reports it, or None
    where that cannot be told. Asked of nvidia-smi and not of torch, so that this process does not
    itself hold memory on the GPUs it is about to measure."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60)
        used = [float(x) / 1024 for x in out.stdout.split()]
        visible = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
        if visible is not None:  # nvidia-smi lists every GPU, the tests see only these
            used = [used[int(i)] for i in visible.split(",") if i.strip()]
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None
    if not used:
        return None
    if env is not None and env.get("CUDA_VISIBLE_DEVICES") != os.environ.get("CUDA_VISIBLE_DEVICES"):
        return used
    return used if len(used) == gpu_count() else None


def gpu_processes(group, nproc=None, env=None):
    """How many processes nvidia-smi lists on the GPUs this group loads to, or None where it cannot tell."""
    gpus = gpus_of(group, nproc)
    if not gpus:
        return 0
    visible = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if visible is not None:  # nvidia-smi lists every GPU, the tests see only these
        phys = [x.strip() for x in visible.split(",") if x.strip()]
        ids = [phys[i] for i in gpus if i < len(phys)]
    else:
        ids = [str(i) for i in gpus]
    if not ids:
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "-i", ",".join(ids), "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return len(out.stdout.split()) if out.returncode == 0 else None


def parse_stat(text):
    """(name, state, session id) from a /proc/<pid>/stat line. The name is between the first "(" and the
    last ")": it may itself hold spaces and parentheses."""
    name = text[text.index("(") + 1:text.rindex(")")]
    rest = text[text.rindex(")") + 2:].split()
    return name, rest[0], int(rest[3])


def session_processes(sid, proc="/proc"):
    """{pid: name} of the live processes in session sid: what a run started with start_new_session left
    behind. Kernel threads (session 0) and the user's other processes are in other sessions."""
    out = {}
    if not sid:
        return out
    for pid in filter(str.isdigit, os.listdir(proc)):
        try:
            with open(os.path.join(proc, pid, "stat")) as f:
                name, state, session = parse_stat(f.read())
        except (OSError, ValueError, IndexError):
            continue
        if session == sid and state != "Z":
            out[int(pid)] = name
    return out


def machine_state(group, nproc=None, env=None, sid=None):
    """What others, or a run, may leave on the machine: GPU memory in use, GPU processes, /dev/shm, locked
    memory, and the processes still in the run's session sid."""
    try:
        with open("/proc/meminfo") as f:
            locked = next(int(line.split()[1]) << 10 for line in f if line.startswith("Mlocked:"))
    except (OSError, StopIteration):
        locked = None
    try:
        shm = shutil.disk_usage("/dev/shm").used
    except OSError:
        shm = None
    return {"gpus_in_use": gpus_in_use(group, nproc, env), "gpu_processes": gpu_processes(group, nproc, env),
            "shm": shm, "locked": locked, "processes": session_processes(sid)}


CLEAN_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TEMP", "TMP",
    "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ",
    "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_PATH", "CUDA_CACHE_PATH",
    "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
})
CLEAN_ENV_PREFIXES = ("NCCL_", "AWS_", "AZURE_")
UNSAFE_ENV_VARS = ("LD_PRELOAD", "PYTHONSTARTUP")


def build_env(extra, clean=False, base=None):
    """(child env, recorded env for settings["env"]). When clean is True, only essential runtime variables
    and --env overrides are passed to measured processes. Otherwise inherited RUNAI_STREAMER_* variables
    are also recorded so the results file shows every streamer setting that was in effect."""
    src = os.environ if base is None else base
    if clean:
        env = {k: v for k, v in src.items() if k in CLEAN_ENV_EXACT or k.startswith(CLEAN_ENV_PREFIXES)}
        recorded = dict(extra)
    else:
        env = dict(src)
        recorded = {k: v for k, v in sorted(src.items()) if k.startswith("RUNAI_STREAMER_")}
        recorded.update(extra)
    env.update(RUNAI_STREAMER_LOG_LEVEL="INFO", RUNAI_STREAMER_LOG_TO_STDERR="1")
    env.update(extra)  # --env wins over these defaults
    return env, recorded


def _env_warnings(env):
    return [("unsafe_env", f"{var} is set in the environment") for var in UNSAFE_ENV_VARS if env.get(var)]


def _leftover_warnings(before, after):
    """(code, message) warnings for state the run left on the machine that was not there before it."""
    if after is None:
        return []
    out = []
    if after["gpus_in_use"] and not before["gpus_in_use"]:
        out.append(("gpu_memory_leftover",
                    "GPU memory still in use after the run: " + ", ".join(f"GPU {i} ({gib} GiB)" for i, gib in sorted(after["gpus_in_use"].items()))))
    if after["gpu_processes"] and not before["gpu_processes"]:
        out.append(("gpu_processes_leftover", f"{after['gpu_processes']} processes still on the GPUs after the run"))
    for key, code, what in (("shm", "shm_leftover", "/dev/shm"), ("locked", "locked_memory_leftover", "locked memory")):
        if None not in (before[key], after[key]) and after[key] - before[key] > LEFT_MAX_BYTES:
            out.append((code, f"{(after[key] - before[key]) / GIB:.2f} GiB more {what} in use after the run than before it"))
    if after["processes"]:
        out.append(("processes_leftover",
                    "processes left by the run: " + ", ".join(f"{n} ({p})" for p, n in sorted(after["processes"].items()))))
    return out


def leftover_warnings(before, after):
    """Warnings for state the run left on the machine that was not there before it."""
    return [msg for _, msg in _leftover_warnings(before, after)]


def _before_warnings(before):
    out = []
    if before["gpus_in_use"]:
        out.append(("gpu_memory_in_use_before",
                    "GPUs in use before the run: " + ", ".join(f"GPU {i} ({gib} GiB)" for i, gib in sorted(before["gpus_in_use"].items()))))
    if before["gpu_processes"]:
        out.append(("gpu_processes_before", f"{before['gpu_processes']} processes on the GPUs before the run"))
    return out


def machine_warnings(before, after):
    """Warnings for a machine that was not idle before a run, or that the run did not leave as it found it."""
    return [msg for _, msg in _before_warnings(before) + _leftover_warnings(before, after)]


def settled(group, nproc, before, wait_s=None, env=None, sid=None):
    """The machine's state after a run, given up to wait_s (LEFT_WAIT_S) for GPU memory and processes to go."""
    end = time.monotonic() + (LEFT_WAIT_S if wait_s is None else wait_s)
    while True:
        after = machine_state(group, nproc, env, sid)
        if not leftover_warnings(before, after) or time.monotonic() > end:
            return after
        time.sleep(1)


def place_of(group):
    """The destination behind a group: a vLLM test loads to one GPU or to the ranks' GPUs like the others."""
    return {"vllm": "cuda", "vllm_dist": "dist"}.get(group, group)


def gpus_of(group, nproc=None):
    """The GPUs a destination loads to: the first one, or one per rank."""
    group = place_of(group)
    return list(range(nproc or 0)) if group == "dist" else [0] if group == "cuda" else []


def gpus_in_use(group, nproc=None, env=None):
    """{GPU: GiB in use} for the GPUs a destination loads to that something else is already using.
    A GPU nobody uses still shows a few MiB, so a little is not counted."""
    gpus = gpus_of(group, nproc)
    if not gpus:
        return {}
    used = gpu_used_gib(env) or []
    return {i: round(used[i], 1) for i in gpus if i < len(used) and used[i] > GPU_IDLE_GIB}


def host_memory_gib():
    """Host memory a load may take here, within the container's limit; None where it cannot be told."""
    try:
        from calibration.memory import memory_budget_gib
        return memory_budget_gib()
    except OSError:
        return None


def misfit(group, size_gib, nproc=None):
    """Why a model of this size cannot be loaded to a destination on this machine, or None when it can.
    Host memory or one GPU has to hold the whole model; with N ranks each GPU keeps a 1/N share of it.
    What counts is the memory that is free now, and some room is left for the loader's own buffers."""
    group = place_of(group)
    if group == "cpu":
        free = host_memory_gib()
        if free is not None and size_gib > 0.9 * free:
            return f"the model is {size_gib:.0f} GiB and {free:.0f} GiB of host memory is available"
        return None
    gpus = gpu_memory_gib()
    used = gpu_used_gib() or [0.0] * len(gpus)
    free = [total - taken for total, taken in zip(gpus, used)]
    taken = lambda i: f", of which {used[i]:.0f} GiB is in use by something else" if used[i] > GPU_IDLE_GIB else ""
    if group == "cuda" and gpus and size_gib > 0.95 * free[0]:
        return f"the model is {size_gib:.0f} GiB and one GPU has {gpus[0]:.0f} GiB{taken(0)}"
    if group == "dist" and gpus and nproc and size_gib / nproc > 0.9 * min(free[:nproc]):
        tight = min(range(nproc), key=lambda i: free[i])
        need = next((n for n in range(nproc + 1, len(gpus) + 1) if size_gib / n <= 0.9 * min(free[:n])), None)
        return (f"each of {nproc} ranks keeps {size_gib / nproc:.0f} GiB of the model and a GPU has "
                f"{gpus[tight]:.0f} GiB{taken(tight)}" + (f"; it needs at least {need} ranks" if need else ""))
    return None


def has_config(model, remote):
    """Whether config.json is next to the weights, which vLLM needs. In a bucket it is looked for with
    s5cmd; without s5cmd it is taken to be there, and vLLM says so itself when it is not."""
    if not remote:
        return os.path.exists(os.path.join(model, "config.json"))
    if not shutil.which("s5cmd"):
        return True
    from calibration.s3 import s5cmd
    return subprocess.run(s5cmd("ls", model.rstrip("/") + "/config.json"), capture_output=True).returncode == 0


def unavailable(a, test, remote=False):
    """Why a test cannot run here, or None. Its loader has to be installed, and a loader that reads only
    local files needs s5cmd to download an s3:// model first."""
    if loader_of(test) == "instanttensor" and importlib.util.find_spec("instanttensor") is None:
        return f"instanttensor is not installed in this Python ({sys.executable}): pip install instanttensor"
    if is_vllm(test):
        if importlib.util.find_spec("vllm") is None:
            return f"vllm is not installed in this Python ({sys.executable}): pip install vllm"
        if not has_config(a.model_dir, remote):
            return f"the model's config.json is not in {a.model_dir}, next to the weights"
    if remote and loader_of(test) != "streamer" and not shutil.which("s5cmd"):
        return "it reads local files, and downloading the s3:// model needs s5cmd on PATH (pip install s5cmd)"
    return None


def download(uri, scratch, profile):
    """Download an s3:// model's *.safetensors files into the emptied scratch directory with s5cmd:
    (seconds, None), or (None, why it failed). The files in flight, the parts in flight per file and
    the part size are the profile's best S3 setting when it has one, so that the download asks of the
    storage what the calibration found it serves fastest."""
    from calibration.s3 import s5cmd
    best = ((profile or {}).get("params") or {}).get("s3_best") or {}
    clear(scratch)
    cmd = s5cmd("--numworkers", str(best.get("objects", 16)), "cp", "-c", str(best.get("concurrency_per_object", 8)),
                "-p", str(best.get("part_mib", 8)), f"{uri.rstrip('/')}/*.safetensors", scratch.rstrip("/") + "/")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        return None, f"s5cmd could not download {uri}: {p.stderr[-800:]}"
    return time.perf_counter() - t0, None


# Weights in any format. A prefix may hold other checkpoints of the model next to the *.safetensors files,
# and none of them is what vLLM needs beside the weights it is given.
WEIGHTS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf", "*.h5", "*.msgpack", "*.onnx", "*.ot")


def download_rest(uri, scratch):
    """Download what an s3:// model has besides weights (config.json and the like, which vLLM needs
    next to them) into the scratch directory: (seconds, what it added there, None), or
    (None, [], why it failed)."""
    from calibration.s3 import s5cmd
    before = set(os.listdir(scratch))
    t0 = time.perf_counter()
    exclude = [arg for pattern in WEIGHTS for arg in ("--exclude", pattern)]
    p = subprocess.run(s5cmd("cp", *exclude, f"{uri.rstrip('/')}/*", scratch.rstrip("/") + "/"),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    took = time.perf_counter() - t0
    added = [os.path.join(scratch, name) for name in sorted(set(os.listdir(scratch)) - before)]
    if p.returncode:
        remove(added)
        return None, [], f"s5cmd could not download the files next to the weights of {uri}: {p.stderr[-800:]}"
    return took, added, None


def remove(paths):
    for path in paths:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)


def clear(scratch):
    """Empty the scratch directory of model files, and make it when it is missing."""
    os.makedirs(scratch, exist_ok=True)
    for name in os.listdir(scratch):
        if name.endswith(".safetensors"):
            os.remove(os.path.join(scratch, name))


def describe_machine(a, remote):
    """The machine the benchmark ran on, for the results: kernel, CPUs, memory and the model's storage."""
    from calibration.host import cpu_model, fs_type, memory_dimms, read_text
    from calibration.memory import meminfo_gib
    info = {"kernel": platform.release(), "python": platform.python_version(),
            "cpus": len(os.sched_getaffinity(0)), "mem_total_gib": round(meminfo_gib("MemTotal") or 0, 1),
            "thp": read_text("/sys/kernel/mm/transparent_hugepage/enabled")}
    model, sockets = cpu_model()
    if model:
        info.update(cpu_model=model, cpu_sockets=sockets)
    if memory_dimms():
        info["memory_dimms"] = memory_dimms()
    if not remote:
        info["storage"] = fs_type(a.model_dir)
    return info


def nothing_fits(why):
    """Leave with the status that says no test ran because the model does not fit, not because one failed."""
    print(f"nothing to run: {why}", file=sys.stderr)
    sys.exit(SKIPPED)


def select_tests(a, remote, size_gib=0.0):
    """The tests to run: --tests, else the distributed ones with --nproc, else the single-process ones
    that apply here (to host memory and, with a GPU, to one GPU; --device keeps one of the two). Unless
    --tests names them, they are the streamer's alone: --loaders adds the other loaders and --vllm the
    same loads inside vLLM. A test that cannot run here is left out with a note unless --tests asked
    for it."""
    if a.tests:
        names = [n for n in a.tests.split(",") if n not in TESTS or not a.loaders or loader_of(n) in a.loaders]
    else:
        gpu = gpu_count() > 0
        names = [t for t in TESTS if is_dist(t) == bool(a.nproc) and (gpu or TESTS[t]["device"] == "cpu")]
        if a.device and not a.nproc:
            names = [n for n in names if TESTS[n]["device"] == a.device]
        names = [n for n in names if loader_of(n) in (a.loaders or ["streamer"]) and (a.in_vllm or not is_vllm(n))]
        for n in list(names):
            why = unavailable(a, n, remote) or (None if is_dist(n) else misfit(group_of(n), size_gib))
            if why:
                print(f"skipping {n}: {why}", file=sys.stderr)
                names.remove(n)
        if a.nproc and misfit("dist", size_gib, a.nproc):
            nothing_fits(misfit("dist", size_gib, a.nproc))
        if not names and a.device and misfit(a.device, size_gib):
            nothing_fits(misfit(a.device, size_gib))
    for n in names:
        if n not in TESTS:
            sys.exit(f"unknown test {n}; choose from {', '.join(TESTS)}")
        why = a.tests and (unavailable(a, n, remote) or misfit(group_of(n), size_gib, a.nproc))
        if why:
            sys.exit(f"{n} cannot run: {why}")
    if not names:
        sys.exit("no test applies here" + (f" with --device {a.device}: this machine has no GPU" if a.device else ""))
    dist = [n for n in names if is_dist(n)]
    if dist and not a.nproc:
        sys.exit(f"{dist[0]} needs --nproc N")
    if a.nproc and not dist:
        sys.exit("--nproc is for the distributed tests, which --tests leaves out")
    if a.nproc and a.nproc > gpu_count():  # each rank loads onto its own GPU; NCCL does not share one
        sys.exit(f"--nproc {a.nproc} needs {a.nproc} GPUs, one per rank; this machine has {gpu_count()}")
    return names


def launch(cmd, env, timeout, started=None):
    """(stdout, stderr, None or why it was killed). The whole process group goes on a timeout. started,
    when given, is called with the process's pid, which is also its session id.

    The output goes to files, not pipes: a process the measured one leaves behind would hold a pipe open
    and stall the benchmark, and where signals are restricted it cannot be killed either."""
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env, start_new_session=True)
        if started:
            started(p.pid)

        def kill():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass  # it could not be signalled; go on without it

        def text():
            out.seek(0)
            err.seek(0)
            return out.read(), err.read()

        try:
            p.wait(timeout=timeout)
            return (*text(), None)
        except subprocess.TimeoutExpired:
            kill()
            return (*text(), f"timed out after {timeout} s")
        except BaseException:
            kill()
            raise


def run_once(a, test, files, remote, env, tag, profile=None):
    """One measured process: (the run's record, facts about the model and the streamer). A run that gave
    no result is ({"failed": why}, None). The record holds what differs from run to run; the measured
    process's full record is in the log under --log-dir.

    An s3:// model is read from S3 by the streamer, also inside vLLM, which is given the s3:// address.
    The other loaders read local files only, so for them the run is the download to --scratch-dir
    followed by the load from there, as it is downloaded: its load time is the two together, and
    download_s says how much of it the download was. For a vLLM test the download includes the files
    next to the weights."""
    warnings = []
    checks = {}
    model_dir, download_s, extras = a.model_dir, None, []
    if remote and loader_of(test) != "streamer":
        download_s, why = download(a.model_dir, a.scratch_dir, profile)
        if not why and is_vllm(test):
            rest_s, extras, why = download_rest(a.model_dir, a.scratch_dir)
            download_s = None if why else download_s + rest_s
        if why:
            clear(a.scratch_dir)
            return {"failed": why}, None
        model_dir = a.scratch_dir
    cache_checked = None
    if not remote:
        left = evict(files)
        cache_checked = left is not None
        checks["page_cache"] = "skipped" if left is None else ("fail" if left else "pass")
        if left:
            warnings.append(("page_cache_residual", f"{left / GIB:.1f} GiB still in the page cache before the run"))
    args = [ENTRY, model_dir, "--child", test, "--validate", a.validate]
    if a.ref_dir and model_dir == a.model_dir:
        args += ["--ref-dir", a.ref_dir]
    if a.vllm_args and is_vllm(test):
        args += ["--vllm-args", json.dumps(a.vllm_args)]
    strict = getattr(a, "strict", False)
    if strict:
        args.append("--strict")
        env_w = _env_warnings(env)
        checks["env_hygiene"] = "fail" if env_w else "pass"
        warnings += env_w
    cmd = [sys.executable]
    if is_dist(test):
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}"]
    before = machine_state(group_of(test), a.nproc, env) if strict else None
    sid = []
    out, err, killed = launch(cmd + args, env, TIMEOUT_S, started=sid.append)
    if strict:
        after = settled(group_of(test), a.nproc, before, env=env, sid=sid[0] if sid else None)
        before_w = _before_warnings(before)
        after_w = _leftover_warnings(before, after)
        checks["machine_idle_before"] = "fail" if before_w else "pass"
        checks["machine_clean_after"] = "fail" if after_w else "pass"
        warnings += before_w + after_w
    if download_s is not None:
        clear(a.scratch_dir)
        remove(extras)
    if a.log_dir:
        with open(os.path.join(a.log_dir, f"{tag.replace(' ', '-')}.log"), "w") as f:
            f.write(out + "\n--- stderr ---\n" + err)
    line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
    if killed or not line:
        return failed_record(killed or (err or out)[-1500:], warnings, cache_checked, checks)

    raw = json.loads(line[7:])
    if is_vllm(test):
        return vllm_record(a, test, raw, out, err, warnings, download_s, cache_checked, checks)
    ranks = raw if is_dist(test) else [raw]
    load_s = max(x["load_s"] for x in ranks)  # the slowest rank
    if download_s is not None:
        load_s = round(download_s + load_s, 3)
    r = {"load_s": load_s, "gibps": round(ranks[0]["gib"] / load_s, 2) if load_s else 0.0,
         "cpu_s": round(sum(x["cpu_s"] for x in ranks), 2), "peak_rss_gib": max(x["peak_rss_gib"] for x in ranks)}
    if download_s is not None:
        r["download_s"] = round(download_s, 3)
    if cache_checked is False:
        r["page_cache_checked"] = False  # dropped, but this user cannot see whether it was
    if is_dist(test):
        r["rank_s"] = [x["rank_s"] for x in ranks]
        r["peak_gpu_gib"] = max(x["peak_gpu_gib"] for x in ranks)
        if loader_of(test) == "streamer":
            has_dist = "[Distributed]" in err + out
            checks["distributed_log"] = "pass" if has_dist else "fail"
            if not has_dist:
                warnings.append(("missing_distributed_log", "the streamer logged no [Distributed] line"))
    read = ranks[0].get("disk_read_gib")
    if read is not None:
        r["disk_read_gib"] = read
    if strict:
        if not remote and download_s is None:
            if read is None:
                checks["disk_read"] = "skipped"
            elif read < DISK_READ_MIN * ranks[0]["gib"]:
                checks["disk_read"] = "fail"
                warnings.append(("low_disk_read",
                                 f"only {read} GiB of the {ranks[0]['gib']} GiB model was read from disk: "
                                 "the rest came from memory, not from the disk"))
            else:
                checks["disk_read"] = "pass"
        quiet_w = _after_the_clock(ranks)
        checks["post_clock_quiet"] = "fail" if quiet_w else "pass"
        build_w = _local_builds(ranks[0].get("versions", {}))
        checks["local_builds"] = "fail" if build_w else "pass"
        warnings += quiet_w + build_w
    errors = [e for x in ranks for e in x["errors"]]
    checks["validation"] = "fail" if errors else "pass"
    warn_msgs = [msg for _, msg in warnings]
    if strict:
        errors += [f"--strict: {w}" for w in warn_msgs]
    if errors:
        r["errors"] = errors
    if warnings:
        r["warnings"] = warn_msgs
        r["warning_codes"] = list(dict.fromkeys(code for code, _ in warnings))
    if checks:
        r["checks"] = checks
    facts = {"gib": ranks[0]["gib"], "tensors": ranks[0]["tensors"], "pkg": ranks[0]["pkg"],
             "versions": ranks[0].get("versions", {}), "gpus": ranks[0].get("gpus"),
             "fs_strategy": sorted(set(re.findall(r"Filesystem strategy: (\S+)", out + err)))}
    return r, facts


def _local_builds(versions, measured="runai-model-streamer"):
    return [("local_build", f"{name} is a local build, not the installed {name}") for name, v in sorted(versions.items())
            if v == "local build" and name != measured]


def local_builds(versions, measured="runai-model-streamer"):
    """A warning for each package other than the streamer under test that the measured process imported from
    somewhere other than where pip installed it: a build put first on the path is not the version pip knows,
    and could be anything, including another safetensors to validate against."""
    return [msg for _, msg in _local_builds(versions, measured)]


def _after_the_clock(ranks):
    out = []
    reads = [x["quiet_read_gib"] for x in ranks if x.get("quiet_read_gib") is not None]
    quiet = round(sum(reads), 3) if reads else None
    if quiet is not None and quiet > max(1 / 16, QUIET_READ_MAX * ranks[0]["gib"]):
        out.append(("post_clock_disk_read", f"{quiet} GiB read from disk in the {QUIET_S:g} s after the clock stopped"))
    for x in ranks:
        if x.get("threads_busy"):
            where = f"rank {x['rank']}: " if "rank" in x else ""
            out.append(("post_clock_threads_busy",
                        f"{where}threads the load started were still working after the clock stopped: {', '.join(x['threads_busy'])}"))
    return out


def after_the_clock(ranks):
    """Warnings for work a loader still did after the clock stopped: reads from storage by the measured
    processes, over every rank, in the QUIET_S after it, or threads it started that kept using CPU until the
    tensors were validated."""
    return [msg for _, msg in _after_the_clock(ranks)]


def failed_record(reason, warnings, cache_checked, checks=None):
    r = {"failed": reason}
    if cache_checked is False:
        r["page_cache_checked"] = False
    if warnings:
        r["warnings"] = [msg for _, msg in warnings]
        r["warning_codes"] = list(dict.fromkeys(code for code, _ in warnings))
    if checks:
        r["checks"] = checks
    return r, None


def vllm_record(a, test, raw, out, err, warnings, download_s=None, cache_checked=None, checks=None):
    """A vLLM run's record. Its load time is the weight loading step, which every rank times itself and
    prints: the slowest rank's counts, with the download before it for a loader that needed one. vLLM's
    own "Model loading took" line, which also covers building the model, is kept as model_load_s, with the GPU memory it reports. kv_cache_gib is the KV cache vLLM
    then fits on one GPU, the smallest over the ranks: what a loader leaves on the GPU comes out of it."""
    checks = dict(checks or {})
    ranks = a.nproc if is_dist(test) else 1
    weights = [float(s) for s in re.findall(r"^WEIGHTS ([\d.]+)", out, re.M)]
    if len(weights) < ranks or not max(weights):
        return failed_record(f"{len(weights)} of {ranks} ranks reported a weight loading time", warnings, cache_checked, checks)
    took = re.findall(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", out + err)[-ranks:]
    load_s = round(max(weights) + (download_s or 0), 3)
    r = {"load_s": load_s, "gibps": round(raw["gib"] / load_s, 2) if load_s else 0.0, "startup_s": raw["startup_s"]}
    if download_s is not None:
        r["download_s"] = round(download_s, 3)
    if cache_checked is False:
        r["page_cache_checked"] = False  # dropped, but this user cannot see whether it was
    if took:
        r["model_load_s"] = round(max(float(s) for _, s in took), 3)
        r["gpu_gib"] = round(sum(float(g) for g, _ in took), 2)
        low_gpu = r["gpu_gib"] < 0.9 * raw["gib"]
        checks["vllm_gpu_memory"] = "fail" if low_gpu else "pass"
        if low_gpu:  # the weights did not all reach the GPU, or were converted
            warnings.append(("vllm_low_gpu_memory", f"vLLM reports {r['gpu_gib']} GiB on the GPU for {raw['gib']} GiB of weights"))
    kv = re.findall(r"Extended KV cache to \d+ blocks \(([\d.]+) GiB\)|Available KV cache memory: ([\d.]+) GiB",
                    out + err)[-ranks:]
    if kv:
        r["kv_cache_gib"] = round(min(float(a or b) for a, b in kv), 2)
    if getattr(a, "strict", False):
        build_w = _local_builds(raw.get("versions", {}))
        checks["local_builds"] = "fail" if build_w else "pass"
        warnings += build_w
        if warnings:
            r["errors"] = [f"--strict: {msg}" for _, msg in warnings]
    if warnings:
        r["warnings"] = [msg for _, msg in warnings]
        r["warning_codes"] = list(dict.fromkeys(code for code, _ in warnings))
    if checks:
        r["checks"] = checks
    facts = {"gib": raw["gib"], "tensors": raw["tensors"], "pkg": raw["pkg"], "versions": raw.get("versions", {}),
             "gpus": raw.get("gpus"),
             "fs_strategy": sorted(set(re.findall(r"Filesystem strategy: (\S+)", out + err)))}
    return r, facts


def prepare_s3(a):
    """What an s3:// model needs on this machine: a scratch directory for the loaders that read only
    local files, and a local copy of the files for the tensor names and for validation. Without
    --ref-dir that copy is downloaded once, into the scratch directory, and removed after the run.
    Returns the directory to remove, or None."""
    a.scratch_dir = a.scratch_dir or SCRATCH
    if a.ref_dir:
        if os.path.realpath(a.ref_dir) == os.path.realpath(a.scratch_dir):
            sys.exit("--ref-dir and --scratch-dir are the same directory: the scratch directory is emptied "
                     "before each download, which would delete the reference copy")
        os.makedirs(a.scratch_dir, exist_ok=True)  # calibration writes its test files here
        return None
    if not shutil.which("s5cmd"):
        sys.exit("an s3:// model needs s5cmd on PATH to fetch a reference copy (pip install s5cmd), "
                 "or a local copy of the same files given with --ref-dir")
    from calibration.s3 import s3_objects
    size = sum(n for _, n in s3_objects(a.model_dir))
    os.makedirs(a.scratch_dir, exist_ok=True)
    free = shutil.disk_usage(a.scratch_dir).free
    if free < 2.1 * size:  # the reference copy, and the copy each download-then-load run makes
        sys.exit(f"{a.scratch_dir} has {free / GIB:.0f} GiB free and this {size / GIB:.0f} GiB model needs twice its "
                 "size there: give --scratch-dir on a larger disk, or --ref-dir with a local copy")
    ref = os.path.join(a.scratch_dir, "ref")
    print(f"downloading a reference copy of {a.model_dir} to {ref} (--ref-dir DIR uses a local one)", flush=True)
    _, why = download(a.model_dir, ref, None)
    if why:
        sys.exit(why)
    a.ref_dir = ref
    return ref


def main(a):
    remote = is_remote(a.model_dir)
    fetched = prepare_s3(a) if remote else None
    try:
        run(a, remote)
    finally:
        if fetched:
            clear(fetched)


def run(a, remote):
    files, ref = model_files(a)
    names = select_tests(a, remote, sum(os.path.getsize(f) for f in ref) / GIB)

    extra = {}
    for kv in a.env:
        k, sep, v = kv.partition("=")
        if not sep:
            sys.exit(f"--env {kv}: expected K=V")
        extra[k] = v
    env, recorded_env = build_env(extra, clean=getattr(a, "clean_env", False))
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)

    profile, profile_path = get_profile(a, remote)
    if remote and profile and not profile["ceilings_gibps"].get("s3_get_parallel"):
        print("warning: the profile has no s3_get_parallel; run calibrate.py with --s3-uri", file=sys.stderr)

    runs_of = {n: [] for n in names}
    strategy_of = {n: set() for n in names}
    environment = describe_machine(a, remote)
    busy = {}
    for name in names:
        busy.update(gpus_in_use(group_of(name), a.nproc, env))
    if busy:  # the numbers are then not this machine's best, and the results have to say so
        environment["gpus_in_use"] = {str(i): gib for i, gib in sorted(busy.items())}
        print("warning: something else is using " + ", ".join(f"GPU {i} ({gib} GiB)" for i, gib in sorted(busy.items()))
              + "; the GPU tests share it, and their times may be slower than on an idle GPU", file=sys.stderr)
    versions = {}
    model = {"path": a.model_dir if remote else os.path.abspath(a.model_dir), **describe(ref)}
    pkgs = set()
    for rep in range(a.repeats):  # interleaved across the tests, so drift hits all alike
        for name in names:
            tag = f"{name} run {rep}"
            r, facts = run_once(a, name, files, remote, env, tag, profile)
            runs_of[name].append(r)
            if facts is None:
                print(f"  {tag}: FAILED\n{r['failed']}", file=sys.stderr, flush=True)
                continue
            model.setdefault("gib", facts["gib"])
            model.setdefault("tensors", facts["tensors"])
            strategy_of[name].update(facts["fs_strategy"])
            if facts["pkg"]:
                pkgs.add(facts["pkg"])
            versions.update(facts["versions"])
            if facts["gpus"]:
                environment["gpus"] = facts["gpus"]
            print(f"  {tag}: {r['load_s']}s {r['gibps']} GiB/s"
                  + (f" (download {r['download_s']}s)" if "download_s" in r else "")
                  + (f" [{','.join(facts['fs_strategy'])}]" if facts["fs_strategy"] else "")
                  + (f"  INVALID: {r['errors'][0]}" if "errors" in r else ""), flush=True)
            for w in r.get("warnings", []):
                print(f"  {tag}: warning: {w}", file=sys.stderr, flush=True)

    if not report(a, runs_of, strategy_of, model, sorted(pkgs), versions, environment, recorded_env, profile,
                  profile_path, remote):
        sys.exit(1)
