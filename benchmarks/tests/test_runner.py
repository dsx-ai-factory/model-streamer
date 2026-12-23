# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner and the report with the measured processes stubbed out: no torch, GPU or Linux needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import LOADERS, markdown, profile, runner  # noqa: E402

DIST = "streamer_dist"

PKG = "/site/runai_model_streamer"
MACHINE = {"kernel": "6.8", "python": "3.12", "cpus": 32, "mem_total_gib": 64.0, "thp": "always",
           "cpu_model": "Xeon 8570", "cpu_sockets": 2, "memory_dimms": {"type": "DDR5", "count": 4, "gib": 16.0},
           "storage": {"mount": "/mnt", "type": "ext4"}}
PROFILE = {"schema": 1, "created": "2026-11-18T00:00:00+00:00", "raw_gibps": {"h2d_pinned": [6.0]},
           "notes": ["a note"], "params": {"repeats": 3, "files": 8, "file_gib": 2.0, "mem_gib": 4, "threads": 32},
           "host": {"hostname": "h", "storage": {"mount": "/mnt", "type": "ext4"}},
           "ceilings_gibps": {"disk_direct_read_parallel": 10.0, "h2d_pinned": 6.0, "host_memcpy_nt": 30.0}}


def child_output(cmd, load_s=None, errors=()):
    """What a measured process prints for the test named in cmd: safetensors takes 20 s, the others 5 s."""
    test = cmd[cmd.index("--child") + 1]
    if load_s is None:
        load_s = 20.0 if test.startswith("safetensors") else 5.0
    one = {"load_s": load_s, "gib": 40.0, "tensors": 7, "cpu_s": 8.0, "peak_rss_gib": 4.0, "gpus": ["H200"],
           "versions": {"runai-model-streamer": "0.17.1", "instanttensor": "0.2.3"},
           "pkg": PKG if test.startswith("streamer") else None, "errors": list(errors)}
    log = "Filesystem strategy: io_uring\n[RunAI Streamer][Distributed] x"
    if test.startswith("vllm"):  # a vLLM run: each rank prints its weight loading time, vLLM logs its own line
        ranks = 2 if "_dist_" in test else 1
        weights = 8.0 if "streamer" in test else 10.0 if "instanttensor" in test else 40.0
        one = {"startup_s": weights + 20, "gib": 40.0, "tensors": 7, "errors": [], "gpus": ["H200"],
               "versions": {"vllm": "0.34.0", "runai-model-streamer": "0.17.1"},
               "pkg": PKG if "streamer" in test else None}
        out = "\n".join([f"WEIGHTS {weights + i:.3f}" for i in range(ranks)] + ["RESULT " + json.dumps(one)])
        cache = 99.4 if "instanttensor" in test else 100.0  # its communicator stays on the GPU
        return out, "\n".join(f"Model loading took {40.2 / ranks} GiB memory and {weights + 2 + i:.6f} seconds\n"
                              f"Extended KV cache to {700 + i} blocks ({cache + i} GiB)."
                              for i in range(ranks)), None
    if test.endswith("_dist"):
        one = [dict(one, rank=i, rank_s=load_s - 1, peak_gpu_gib=6.0) for i in range(2)]
    return "RESULT " + json.dumps(one), log, None


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        header = json.dumps({"a": {"dtype": "BF16", "shape": [6], "data_offsets": [0, 12]},
                             "b": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]}}).encode()
        with open(os.path.join(self.dir.name, "m.safetensors"), "wb") as f:
            f.write(len(header).to_bytes(8, "little") + header + bytes(16))
        self.out = os.path.join(self.dir.name, "results.json")
        # the page cache call is Linux only, and the host's memory is not the test's business
        clean = {"gpus_in_use": {}, "gpu_processes": 0, "shm": 0, "locked": 0, "processes": {}}
        for name, value in (("evict", 0), ("host_memory_gib", None), ("machine_state", clean)):
            p = mock.patch.object(runner, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def run_bench(self, launch=child_output, prof=PROFILE, missing=None, gpus=0, vllm=False, **over):
        # every loader and the vLLM tests, as --loaders all --vllm: most tests here are about all of them
        a = argparse.Namespace(model_dir=self.dir.name, ref_dir=None, nproc=None, device=None, loaders=list(LOADERS),
                               in_vllm=True, tests="",
                               env=[], scratch_dir=None, vllm_args={},
                               profile=None, no_calibrate=True, repeats=2, out=self.out, log_dir=None,
                               validate="20")
        vars(a).update(over)
        self.calls = []

        def fake(cmd, env, timeout, started=None):
            self.calls.append((cmd, env))
            if started:
                started(4242)
            return launch(cmd)

        code = 0
        with mock.patch.object(runner, "launch", fake), \
                mock.patch.object(runner, "unavailable",
                                  lambda a, test, remote=False: "vllm is not installed"
                                  if test.startswith("vllm") and not vllm
                                  else missing if "instanttensor" in test else None), \
                mock.patch.object(runner, "gpu_count", return_value=gpus), \
                mock.patch.object(runner, "describe_machine", return_value=dict(MACHINE)), \
                mock.patch.object(runner, "get_profile", return_value=(prof, "p.json" if prof else None)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                runner.main(a)
            except SystemExit as e:
                code = e.code
        if not os.path.exists(self.out):
            return code, None
        with open(self.out) as f:
            return code, json.load(f)

    def test_validate_all_reaches_the_measured_process_and_picks_every_tensor(self):
        from benchmark import worker
        self.run_bench(tests="streamer_cpu", repeats=1, validate="all")
        cmd = self.calls[0][0]
        self.assertEqual(cmd[cmd.index("--validate") + 1], "all")
        expected = {"a": ((6,), 12, "bfloat16"), "big": ((1 << 28,), 1 << 30, "float32")}
        self.assertEqual(worker.pick(sorted(expected), expected, "all", 128), {"a", "big"})

    def test_the_ranks_shares_cover_every_tensor_once_and_move_with_the_salt(self):
        from benchmark import worker
        names = [f"model.layers.{i}.mlp.weight" for i in range(400)]
        shares = [worker.share(names, r, 8, "5eed") for r in range(8)]
        self.assertEqual(sorted(n for s in shares for n in s), sorted(names))  # each tensor kept by one rank
        self.assertNotEqual(worker.share(names, 0, 8, "5eed"), worker.share(names, 0, 8, "0ther"))
        self.assertEqual(worker.share(names, 0, 8, ""), {n for n in names if worker.zlib.crc32(n.encode()) % 8 == 0})

    def test_a_tensor_off_the_destination_is_an_error(self):
        from benchmark import worker
        on_gpu, on_host = mock.Mock(), mock.Mock()
        on_gpu.device, on_host.device = "cuda:0", "cpu"
        self.assertEqual(worker.placement([("a", on_gpu), ("b", on_gpu)], "cuda:0"), [])
        self.assertEqual(worker.placement([("a", on_gpu), ("b", on_host)], "cuda:0"),
                         ["b: on cpu, not on cuda:0 (1 tensors)"])

    def test_a_cold_load_that_reads_less_than_the_model_from_disk_is_a_warning(self):
        def reads(gib):
            def out(cmd):
                o, e, k = child_output(cmd)
                one = json.loads(o[7:])
                for x in one if isinstance(one, list) else [one]:
                    x["disk_read_gib"] = gib
                return "RESULT " + json.dumps(one), e, k
            return out
        short = "only 12.0 GiB of the 40.0 GiB model was read from disk: the rest came from memory, not from the disk"
        _, out = self.run_bench(launch=reads(40.0), tests="streamer_cpu", repeats=1, strict=True)
        run = out["results"][0]["runs"][0]
        self.assertEqual((run["disk_read_gib"], run.get("warnings")), (40.0, None))
        _, out = self.run_bench(launch=reads(12.0), tests="streamer_cpu", repeats=1, strict=True)
        self.assertEqual(out["results"][0]["runs"][0]["warnings"], [short])
        self.assertEqual(out["results"][0]["runs"][0]["errors"], ["--strict: " + short])
        # without --strict the counter is kept, and nothing is judged by it
        code, out = self.run_bench(launch=reads(12.0), tests="streamer_cpu", repeats=1)
        run = out["results"][0]["runs"][0]
        self.assertEqual((code, run["disk_read_gib"], run.get("warnings"), run.get("errors")), (0, 12.0, None, None))

    def test_the_disk_counters_are_the_raid_members_when_the_raid_keeps_none(self):
        from benchmark import files
        sysfs = os.path.join(self.dir.name, "sys")
        for dev, sectors in (("md0", 0), ("md0/slaves/nvme0n1", 10), ("md0/slaves/nvme1n1", 6)):
            os.makedirs(os.path.join(sysfs, dev))
            with open(os.path.join(sysfs, dev, "stat"), "w") as f:
                f.write(f"1 0 {sectors} 0 0 0 0 0 0 0 0\n")
        with mock.patch.object(files.os.path, "realpath", return_value=os.path.join(sysfs, "md0")):
            stats = files.disk_stats(os.path.join(self.dir.name, "m.safetensors"))
        self.assertEqual([os.path.relpath(s, sysfs) for s in stats], ["md0/slaves/nvme0n1/stat", "md0/slaves/nvme1n1/stat"])
        self.assertEqual(files.disk_read(stats), 16 * 512)

    def test_disk_stats_deduplicates_devices_and_returns_none_on_partial_coverage(self):
        from benchmark import files
        sysfs = os.path.join(self.dir.name, "sys_multi")
        for dev, sectors in (("nvme0n1", 10), ("nvme1n1", 6)):
            os.makedirs(os.path.join(sysfs, dev))
            with open(os.path.join(sysfs, dev, "stat"), "w") as f:
                f.write(f"1 0 {sectors} 0 0 0 0 0 0 0 0\n")
        devs = {"a": os.makedev(259, 0), "b": os.makedev(259, 0), "c": os.makedev(259, 1), "nfs": os.makedev(0, 42)}
        mapping = {"/sys/dev/block/259:0": os.path.join(sysfs, "nvme0n1"),
                   "/sys/dev/block/259:1": os.path.join(sysfs, "nvme1n1"),
                   "/sys/dev/block/0:42": os.path.join(sysfs, "missing")}
        real_stat = os.stat
        with (mock.patch.object(files.os, "stat",
                                side_effect=lambda p, *a, **kw: mock.Mock(st_dev=devs[p]) if p in devs else real_stat(p, *a, **kw)),
              mock.patch.object(files.os.path, "realpath", side_effect=lambda p: mapping[p])):
            stats = files.disk_stats(["a", "b", "c"])
            self.assertEqual([os.path.relpath(s, sysfs) for s in stats], ["nvme0n1/stat", "nvme1n1/stat"])
            self.assertEqual(files.disk_read(stats), 16 * 512)
            # one shard on an unreadable/network device skips the whole check rather than false-failing --strict
            self.assertIsNone(files.disk_stats(["a", "c", "nfs"]))
            self.assertIsNone(files.disk_stats([]))

    def test_results_layout_and_ceilings(self):
        code, out = self.run_bench(tests="streamer_cpu,streamer_cuda,safetensors_cuda")
        self.assertEqual(code, 0)
        self.assertEqual(out["streamer"], [PKG])
        self.assertEqual(out["model"]["gib"], 40.0)
        self.assertEqual((out["model"]["files"], out["model"]["tensor_bytes_largest"], out["model"]["dtypes"]),
                         (1, 12, {"BF16": 0.75, "F32": 0.25}))
        cpu, cuda, base = out["results"]
        self.assertEqual((cpu["gibps"], cpu["load_s"], cpu["cpu_s_per_gib"]), (8.0, 5.0, 0.2))
        self.assertEqual(cpu["ceiling"], {"name": "disk_direct_read_parallel", "gibps": 10.0, "pct": 80.0,
                                          "nearest": "disk_direct_read_parallel"})
        self.assertEqual(cuda["ceiling"]["name"], "h2d_pinned")  # the lower of storage and host-to-GPU
        self.assertEqual(cpu["runs"][0], {"load_s": 5.0, "gibps": 8.0, "cpu_s": 8.0, "peak_rss_gib": 4.0,
                                          "checks": {"page_cache": "pass", "validation": "pass"}})
        self.assertEqual(base["fs_strategy"], ["io_uring"])
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        # interleaved: every test once, then every test again
        order = [c[c.index("--child") + 1] for c, _ in self.calls]
        self.assertEqual(order, ["streamer_cpu", "streamer_cuda", "safetensors_cuda"] * 2)

    def test_no_profile_has_no_ceiling(self):
        code, out = self.run_bench(prof=None, tests="streamer_cpu")
        self.assertEqual(code, 0)
        self.assertNotIn("ceiling", out["results"][0])
        self.assertIsNone(out["calibration"])
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            self.assertNotIn("parallel direct read", f.read())

    def test_distributed_runs_under_torchrun(self):
        code, out = self.run_bench(gpus=2, nproc=2, env=["X=1"], tests=DIST)
        self.assertEqual(code, 0)
        cmd, env = self.calls[0]
        self.assertIn("torch.distributed.run", cmd)
        self.assertIn("--nproc_per_node=2", cmd)
        self.assertEqual(env["X"], "1")
        (r,) = out["results"]
        self.assertEqual(r["test"], DIST)
        self.assertEqual(r["runs"][0]["rank_s"], [4.0, 4.0])
        self.assertEqual(r["runs"][0]["cpu_s"], 16.0)  # summed over the ranks
        self.assertEqual(r["ceiling"]["name"], "disk_direct_read_parallel")
        self.assertEqual(out["settings"], {"repeats": 2, "nproc": 2, "env": {"X": "1"}})

    def test_calibration_is_kept_with_the_results(self):
        code, out = self.run_bench(tests="streamer_cpu", repeats=1)
        cal = out["calibration"]
        self.assertEqual((cal["path"], cal["created"], cal["notes"]), ("p.json", PROFILE["created"], ["a note"]))
        self.assertEqual(cal["ceilings_gibps"]["h2d_pinned"], 6.0)
        self.assertNotIn("raw_gibps", cal)
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        self.assertIn("- Storage: ext4, 10 GiB/s parallel direct read", page)
        self.assertIn("- CPUs: 2 × Xeon 8570, 32 CPUs", page)
        self.assertIn(f"| {os.path.basename(self.dir.name)} | 40.0 GiB | 1 | 2 | 8 B | 12 B | BF16 75%, F32 25% |",
                      page)
        self.assertIn("- Memory: 64.0 GiB DDR5 (4 × 16 GiB)", page)
        self.assertNotIn("/mnt", page)
        self.assertIn("## Test on local disk (10 GiB/s parallel direct read)", page)

    def ran(self):
        return [c[c.index("--child") + 1] for c, _ in self.calls]

    def test_every_loader_runs_to_each_destination_by_default(self):
        code, out = self.run_bench(gpus=1, repeats=1)
        self.assertEqual(code, 0)
        self.assertEqual(self.ran(), ["safetensors_cpu", "streamer_cpu", "safetensors_cuda",
                                      "instanttensor_cuda", "streamer_cuda"])
        self.assertFalse(any("torch.distributed.run" in c for c, _ in self.calls))
        self.run_bench(gpus=0, repeats=1)  # without a GPU, to host memory only
        self.assertEqual(self.ran(), ["safetensors_cpu", "streamer_cpu"])
        self.run_bench(gpus=1, repeats=1, device="cuda")
        self.assertEqual(self.ran(), ["safetensors_cuda", "instanttensor_cuda", "streamer_cuda"])
        self.assertIn("no test applies", self.run_bench(gpus=0, device="cuda")[0])
        self.run_bench(gpus=1, repeats=1, device="cuda", loaders=["safetensors", "streamer"])
        self.assertEqual(self.ran(), ["safetensors_cuda", "streamer_cuda"])
        # the same filter applies to tests that are named
        self.run_bench(gpus=1, repeats=1, loaders=["streamer"], tests="safetensors_cuda,streamer_cuda,streamer_cpu")
        self.assertEqual(self.ran(), ["streamer_cuda", "streamer_cpu"])

    def test_speedup_is_against_safetensors_to_the_same_destination(self):
        code, out = self.run_bench(gpus=1, repeats=1, device="cuda")
        by = {s["test"]: s for s in out["results"]}
        self.assertEqual([by[t]["speedup"] for t in ("safetensors_cuda", "instanttensor_cuda", "streamer_cuda")],
                         [1.0, 4.0, 4.0])
        self.assertEqual((by["streamer_cuda"]["loader"], by["streamer_cuda"]["group"]), ("streamer", "cuda"))
        self.assertEqual(out["versions"], {"runai-model-streamer": "0.17.1", "instanttensor": "0.2.3"})
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        for text in ("| Qwen | 1 × H200 | Safetensors | 20.00 | 2.0 | 1.00x |",
                     "| | | **InstantTensor** | **5.00** | **8.0** | **4.00x** |",
                     "| | | **Model Streamer** | **5.00** | **8.0** | **4.00x** |", "- instanttensor: 0.2.3",
                     "- runai_model_streamer: 0.17.1", "- GPUs: 1 × H200",
                     "- Runs: median of 1 per loader\n",
                     "- Page cache, for the models on local disk: cold before every run"):
            self.assertIn(text.replace("Qwen", os.path.basename(self.dir.name)), page)
        self.assertTrue(page.rstrip().endswith("|"))  # the report ends with its table
        self.assertNotIn("s5cmd", page)
        # without the safetensors test there is nothing to compare with
        _, out = self.run_bench(tests="streamer_cuda", repeats=1)
        self.assertNotIn("speedup", out["results"][0])
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        self.assertIn("| Model Streamer | 5.00 | 8.0 |\n", page)  # and no speedup column
        self.assertNotIn("Speedup", page)

    def test_a_missing_loader_leaves_out_only_its_tests(self):
        code, _ = self.run_bench(gpus=1, repeats=1, device="cuda", missing="instanttensor is not installed")
        self.assertEqual(code, 0)
        self.assertEqual(self.ran(), ["safetensors_cuda", "streamer_cuda"])
        # asked for by name, it is an error instead
        self.assertIn("cannot run",
                      self.run_bench(tests="instanttensor_cuda", missing="instanttensor is not installed")[0])

    def test_an_s3_model_is_downloaded_for_the_loaders_that_read_local_files(self):
        scratch = os.path.join(self.dir.name, "scratch")
        with mock.patch.object(runner, "download", return_value=(15.0, None)) as download, \
                mock.patch.object(runner, "clear") as clear:
            code, out = self.run_bench(gpus=1, repeats=1, device="cuda", model_dir="s3://b/Qwen",
                                       ref_dir=self.dir.name, scratch_dir=scratch)
        self.assertEqual(code, 0)
        self.assertEqual(download.call_count, 2)  # not for the streamer
        self.assertEqual(clear.call_count, 2)
        by = {c[c.index("--child") + 1]: c for c, _ in self.calls}
        self.assertEqual(by["safetensors_cuda"][2], scratch)  # loads what was downloaded
        self.assertEqual(by["streamer_cuda"][2], "s3://b/Qwen")
        self.assertIn("--ref-dir", by["streamer_cuda"])
        self.assertNotIn("--ref-dir", by["safetensors_cuda"])
        st, it, streamer = out["results"]
        self.assertEqual((st["load_s"], st["download_s"], st["runs"][0]["download_s"]), (35.0, 15.0, 15.0))
        self.assertEqual((it["load_s"], streamer["load_s"]), (20.0, 5.0))
        self.assertEqual((it["speedup"], streamer["speedup"]), (1.75, 7.0))
        self.assertNotIn("download_s", streamer)
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        self.assertIn("## Test on S3\n", page)
        self.assertIn("| Qwen | 1 × H200 | download + Safetensors | 35.00 (15.00 download + 20.00 load) |", page)
        self.assertIn("| | | **Model Streamer** | **5.00** | **8.0** | **7.00x** |", page)
        self.assertIn("Safetensors and InstantTensor read local files only. For them the model is first "
                      "downloaded to local disk with s5cmd, and then loaded", page)

    def test_without_s5cmd_only_the_streamer_reads_s3(self):
        a = argparse.Namespace(scratch_dir=None)
        with mock.patch.object(runner.shutil, "which", return_value=None):
            self.assertIn("s5cmd", runner.unavailable(a, "safetensors_cuda", remote=True))
            self.assertIsNone(runner.unavailable(a, "streamer_cuda", remote=True))
            self.assertIsNone(runner.unavailable(a, "safetensors_cuda"))

    def test_an_s3_model_without_a_local_copy_gets_a_reference_download(self):
        a = argparse.Namespace(model_dir="s3://b/Qwen", ref_dir=None, scratch_dir=None)
        with mock.patch.object(runner.shutil, "which", return_value="/bin/s5cmd"), \
                mock.patch("calibration.s3.s3_objects", return_value=[("s3://b/Qwen/m", 1 << 30)]), \
                mock.patch.object(runner.os, "makedirs"), \
                mock.patch.object(runner.shutil, "disk_usage", return_value=mock.Mock(free=10 << 30)), \
                mock.patch.object(runner, "download", return_value=(1.0, None)) as download, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.prepare_s3(a), os.path.join("bench_scratch", "ref"))
        self.assertEqual((a.scratch_dir, a.ref_dir), ("bench_scratch", os.path.join("bench_scratch", "ref")))
        download.assert_called_once_with("s3://b/Qwen", os.path.join("bench_scratch", "ref"), None)
        # too little room for the reference copy and a download is said before anything is fetched
        a = argparse.Namespace(model_dir="s3://b/Qwen", ref_dir=None, scratch_dir="/small")
        with mock.patch.object(runner.shutil, "which", return_value="/bin/s5cmd"), \
                mock.patch("calibration.s3.s3_objects", return_value=[("s3://b/Qwen/m", 8 << 30)]), \
                mock.patch.object(runner.os, "makedirs"), \
                mock.patch.object(runner.shutil, "disk_usage", return_value=mock.Mock(free=10 << 30)):
            with self.assertRaises(SystemExit) as stop:
                runner.prepare_s3(a)
        self.assertIn("needs twice its size", str(stop.exception))
        # a local copy given: nothing is downloaded
        a = argparse.Namespace(model_dir="s3://b/Qwen", ref_dir="/local", scratch_dir=None)
        self.assertIsNone(runner.prepare_s3(a))
        # the scratch directory is emptied before each download: it must not be the local copy
        a = argparse.Namespace(model_dir="s3://b/Qwen", ref_dir="/local/", scratch_dir="/local")
        with self.assertRaises(SystemExit) as stop:
            runner.prepare_s3(a)
        self.assertIn("same directory", str(stop.exception))

    def test_only_the_streamer_runs_by_default(self):
        self.run_bench(gpus=1, repeats=1, vllm=True, loaders=[], in_vllm=False)
        self.assertEqual(self.ran(), ["streamer_cpu", "streamer_cuda"])
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            self.assertNotIn("Speedup", f.read())  # nothing to compare with
        self.run_bench(gpus=8, nproc=2, repeats=1, vllm=True, loaders=[], in_vllm=False)
        self.assertEqual(self.ran(), ["streamer_dist"])
        # --vllm adds the same loads inside vLLM, --loaders the other loaders
        self.run_bench(gpus=1, repeats=1, vllm=True, loaders=[], in_vllm=True, device="cuda")
        self.assertEqual(self.ran(), ["streamer_cuda", "vllm_streamer"])
        self.run_bench(gpus=1, repeats=1, vllm=True, loaders=["safetensors", "streamer"], in_vllm=False, device="cuda")
        self.assertEqual(self.ran(), ["safetensors_cuda", "streamer_cuda"])
        # --tests names its tests whatever the defaults
        self.run_bench(gpus=1, repeats=1, loaders=[], in_vllm=False, tests="safetensors_cuda")
        self.assertEqual(self.ran(), ["safetensors_cuda"])

    def test_env_overrides_the_logging_defaults(self):
        code, _ = self.run_bench(tests="streamer_cpu", env=["RUNAI_STREAMER_LOG_LEVEL=DEBUG"])
        self.assertEqual(code, 0)
        self.assertEqual(self.calls[0][1]["RUNAI_STREAMER_LOG_LEVEL"], "DEBUG")
        self.assertEqual(self.calls[0][1]["RUNAI_STREAMER_LOG_TO_STDERR"], "1")

    def test_a_profile_from_another_s3_endpoint_is_not_reused(self):
        a = argparse.Namespace(model_dir="s3://b/Qwen")
        prof = {"host": {"hostname": profile.platform.node(), "s3": {"uri": "s3://b/x", "endpoint": "http://one"}},
                "ceilings_gibps": {"s3_get_parallel": 5.0}}
        with mock.patch("calibration.s3.s3_endpoint", return_value="http://one"):
            self.assertIsNone(profile.profile_mismatch(prof, a, True))
        with mock.patch("calibration.s3.s3_endpoint", return_value="http://two"):
            self.assertIn("endpoint", profile.profile_mismatch(prof, a, True))

    def test_a_rate_of_zero_is_near_no_ceiling(self):
        self.assertIsNone(profile.nearest(0.0, {"disk_direct_read_parallel": 10.0}))
        self.assertEqual(profile.nearest(8.0, {"a": 10.0, "b": 100.0}), "a")

    def test_dtype_is_compared_where_the_header_names_one(self):
        from benchmark import worker
        self.assertFalse(worker.differs(((2, 3), 12, "bfloat16"), ((2, 3), 12, "bfloat16")))
        self.assertTrue(worker.differs(((2, 3), 12, "float16"), ((2, 3), 12, "bfloat16")))
        self.assertTrue(worker.differs(((3, 2), 12, "bfloat16"), ((2, 3), 12, "bfloat16")))
        self.assertFalse(worker.differs(((2, 3), 12, "float16"), ((2, 3), 12, None)))

    def test_gpus_used_by_something_else_are_counted_and_reported(self):
        smi = lambda used: mock.patch.object(runner.subprocess, "run", return_value=mock.Mock(stdout=used))
        with mock.patch.object(runner, "gpu_memory_gib", return_value=[80.0, 80.0]):
            with smi("4\n4\n"):  # idle: a few MiB each
                self.assertEqual(runner.gpus_in_use("dist", 2), {})
                self.assertIsNone(runner.misfit("cuda", 61.0))
            with smi("40960\n4\n"):  # 40 GiB taken on GPU 0
                self.assertEqual(runner.gpus_in_use("cuda"), {0: 40.0})
                self.assertEqual(runner.gpus_in_use("cpu"), {})
                self.assertIn("of which 40 GiB is in use by something else", runner.misfit("cuda", 61.0))
                self.assertIsNone(runner.misfit("cuda", 20.0))
                self.assertIn("in use by something else", runner.misfit("dist", 100.0, 2))
            with smi("40960\n4\n"), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}), \
                    mock.patch.object(runner, "gpu_memory_gib", return_value=[80.0]):
                self.assertEqual(runner.gpu_used_gib(), [4 / 1024])  # only the GPU the tests see
            with mock.patch.object(runner.subprocess, "run", side_effect=OSError):  # no nvidia-smi: not told
                self.assertIsNone(runner.gpu_used_gib())
                self.assertIsNone(runner.misfit("cuda", 61.0))
        with mock.patch.object(runner, "gpus_in_use", lambda group, nproc=None, env=None: {0: 40.0} if group == "cuda" else {}):
            _, out = self.run_bench(gpus=1, repeats=1, tests="streamer_cuda")
        self.assertEqual(out["environment"]["gpus_in_use"], {"0": 40.0})
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            self.assertIn("- GPUs already in use by something else during the run: GPU 0 (40.0 GiB)", f.read())

    def test_a_model_that_does_not_fit_the_gpus_is_not_run(self):
        with mock.patch.object(runner, "gpu_memory_gib", return_value=[80.0] * 8):
            self.assertIsNone(runner.misfit("cuda", 61.0))
            self.assertIn("one GPU has 80 GiB", runner.misfit("cuda", 100.0))
            self.assertIsNone(runner.misfit("cpu", 1000.0))  # host memory unknown: not checked
            with mock.patch.object(runner, "host_memory_gib", return_value=1000.0):
                self.assertIsNone(runner.misfit("cpu", 780.0))
                self.assertIn("1000 GiB of host memory", runner.misfit("cpu", 950.0))
            self.assertIsNone(runner.misfit("dist", 500.0, 8))
            self.assertIn("needs at least 4 ranks", runner.misfit("dist", 280.0, 2))
            self.assertNotIn("needs at least", runner.misfit("dist", 1000.0, 8))  # no rank count would do
        big = os.path.join(self.dir.name, "m.safetensors")
        with open(big, "r+b") as f:  # a sparse 2 GiB file with the same header
            f.truncate(2 << 30)
        with mock.patch.object(runner, "gpu_memory_gib", return_value=[1.0, 1.0]):
            # asked for nothing in particular: the GPU tests are left out and the rest runs
            code, out = self.run_bench(gpus=2, repeats=1)
            self.assertEqual((code, self.ran()), (0, ["safetensors_cpu", "streamer_cpu"]))
            # asked for the GPU: nothing to run, said with its own exit status
            self.assertEqual(self.run_bench(gpus=2, repeats=1, device="cuda")[0], 3)
            self.assertEqual(self.run_bench(gpus=2, repeats=1, nproc=2)[0], 3)
            self.assertIn("cannot run", self.run_bench(gpus=2, tests="streamer_cuda")[0])

    def test_nproc_runs_the_distributed_tests(self):
        code, out = self.run_bench(gpus=8, nproc=2, repeats=1)
        self.assertEqual(code, 0)
        self.assertEqual(self.ran(), ["safetensors_dist", "instanttensor_dist", DIST])
        self.assertTrue(all("torch.distributed.run" in c for c, _ in self.calls))
        self.assertEqual([s["group"] for s in out["results"]], ["dist"] * 3)
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        self.assertIn("| 2 × H200 | Safetensors |", page)

    def test_vllm_tests_time_the_weight_loading(self):
        code, out = self.run_bench(gpus=1, repeats=1, vllm=True, vllm_args={"trust_remote_code": True},
                                   tests="streamer_cuda,vllm_safetensors,vllm_instanttensor,vllm_streamer")
        self.assertEqual(code, 0)
        _, st, it, streamer = out["results"]
        self.assertEqual(st["runs"], [{"load_s": 40.0, "gibps": 1.0, "startup_s": 60.0, "model_load_s": 42.0,
                                       "gpu_gib": 40.2, "kv_cache_gib": 100.0,
                                       "checks": {"page_cache": "pass", "vllm_gpu_memory": "pass"}}])
        # the KV cache vLLM fits afterwards: smaller where a loader left something on the GPU
        self.assertEqual((it["kv_cache_gib"], streamer["kv_cache_gib"]), (99.4, 100.0))
        self.assertEqual((streamer["load_s"], streamer["model_load_s"], streamer["group"]), (8.0, 10.0, "vllm"))
        # compared with safetensors in vLLM, not with the standalone safetensors test
        self.assertEqual([s["speedup"] for s in (st, it, streamer)], [1.0, 4.0, 5.0])
        self.assertNotIn("cpu_s_per_gib", streamer)
        by = {c[c.index("--child") + 1]: c for c, _ in self.calls}
        self.assertNotIn("--vllm-args", by["streamer_cuda"])
        self.assertEqual(json.loads(by["vllm_streamer"][by["vllm_streamer"].index("--vllm-args") + 1]),
                         {"trust_remote_code": True})
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        # the loads inside vLLM have a table of their own, after the standalone ones
        alone, _, inside = page.partition("## Test in vLLM, from local disk")
        self.assertIn("| 1 × H200 | Model Streamer | 5.00 | 8.0 |\n", alone)
        self.assertNotIn("| Safetensors |", alone)
        self.assertIn("| 1 × H200 | Safetensors | 40.00 | 1.0 | 1.00x |", inside)
        self.assertIn("| | | **Model Streamer** | **8.00** | **5.0** | **5.00x** |", inside)
        self.assertNotIn("KV cache", page)  # kept in the results file only
        self.assertIn("- vllm: 0.34.0", page)
        # with tensor parallelism: the slowest rank's weight loading, and the GPU memory of all ranks
        code, out = self.run_bench(gpus=8, nproc=2, repeats=1, vllm=True, tests="vllm_dist_streamer")
        self.assertEqual(out["results"][0]["runs"], [{"load_s": 9.0, "gibps": 4.44, "startup_s": 28.0,
                                                      "model_load_s": 11.0, "gpu_gib": 40.2, "kv_cache_gib": 100.0,
                                                      "checks": {"page_cache": "pass", "vllm_gpu_memory": "pass"}}])
        self.assertTrue(all("torch.distributed.run" in c for c, _ in self.calls))
        # a rank that reported no time fails the run
        code, out = self.run_bench(launch=lambda cmd: ('RESULT {"startup_s": 1, "gib": 1, "tensors": 1, '
                                                       '"pkg": null, "errors": []}', "", None),
                                   gpus=1, repeats=1, vllm=True, tests="vllm_streamer")
        self.assertEqual(code, 1)
        self.assertIn("reported a weight loading time", out["results"][0]["runs"][0]["failed"])

    def test_vllm_tests_are_left_out_where_they_cannot_run(self):
        self.run_bench(gpus=1, repeats=1, device="cuda")  # vllm is not installed here
        self.assertFalse([t for t in self.ran() if t.startswith("vllm")])
        self.run_bench(gpus=1, repeats=1, device="cuda", vllm=True)
        self.assertEqual(self.ran()[-3:], ["vllm_safetensors", "vllm_instanttensor", "vllm_streamer"])
        a = argparse.Namespace(model_dir=self.dir.name)
        with mock.patch.object(runner.importlib.util, "find_spec", return_value=object()):
            self.assertIn("config.json", runner.unavailable(a, "vllm_streamer"))
            open(os.path.join(self.dir.name, "config.json"), "w").close()
            self.assertIsNone(runner.unavailable(a, "vllm_streamer"))
            # in a bucket config.json is looked for with s5cmd, and taken to be there without it
            a = argparse.Namespace(model_dir="s3://b/Qwen")
            ls = lambda code: mock.patch.object(runner.subprocess, "run", return_value=mock.Mock(returncode=code))
            with mock.patch.object(runner.shutil, "which", return_value="/bin/s5cmd"):
                with ls(1):
                    self.assertIn("config.json", runner.unavailable(a, "vllm_streamer", remote=True))
                with ls(0):
                    self.assertIsNone(runner.unavailable(a, "vllm_streamer", remote=True))

    def test_the_files_next_to_an_s3_models_weights_leave_other_checkpoints_out(self):
        scratch = os.path.join(self.dir.name, "scratch")
        os.makedirs(scratch)
        with mock.patch.object(runner.subprocess, "run", return_value=mock.Mock(returncode=0)) as run:
            self.assertEqual(runner.download_rest("s3://b/Qwen/", scratch)[1:], ([], None))
        cmd = run.call_args[0][0]
        excluded = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--exclude"]
        for pattern in ("*.safetensors", "*.bin", "*.pt", "*.gguf"):
            self.assertIn(pattern, excluded)
        self.assertEqual(cmd[-2:], ["s3://b/Qwen/*", scratch + "/"])

    def test_vllm_tests_run_on_an_s3_model(self):
        scratch = os.path.join(self.dir.name, "scratch")
        rest = os.path.join(scratch, "config.json")
        with mock.patch.object(runner, "download", return_value=(15.0, None)), \
                mock.patch.object(runner, "download_rest", return_value=(1.0, [rest], None)) as download_rest, \
                mock.patch.object(runner, "clear"), mock.patch.object(runner, "remove") as remove:
            code, out = self.run_bench(gpus=1, repeats=1, vllm=True, model_dir="s3://b/Qwen", ref_dir=self.dir.name,
                                       scratch_dir=scratch, tests="vllm_safetensors,vllm_streamer")
        self.assertEqual(code, 0)
        download_rest.assert_called_once_with("s3://b/Qwen", scratch)  # not for the streamer
        remove.assert_called_once_with([rest])
        by = {c[c.index("--child") + 1]: c for c, _ in self.calls}
        self.assertEqual((by["vllm_safetensors"][2], by["vllm_streamer"][2]), (scratch, "s3://b/Qwen"))
        st, streamer = out["results"]
        self.assertEqual((st["load_s"], st["download_s"], streamer["load_s"]), (56.0, 16.0, 8.0))
        self.assertNotIn("download_s", streamer)
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            page = f.read()
        self.assertIn("## Test in vLLM, from S3\n", page)
        self.assertIn("| download + Safetensors | 56.00 (16.00 download + 40.00 load) |", page)
        self.assertIn("Safetensors reads local files only.", page)

    def test_several_results_make_one_page_and_one_table(self):
        self.run_bench(gpus=1, repeats=1, device="cuda")
        first = os.path.join(self.dir.name, "first.json")
        os.rename(self.out, first)
        self.run_bench(gpus=0, repeats=1)
        page = os.path.join(self.dir.name, "report.md")
        table = markdown.combine([first, self.out], page)
        name = os.path.basename(self.dir.name)
        self.assertIn(f"| {name} | 1 × H200 | Safetensors | 20.00 | 2.0 | 1.00x |", table)
        self.assertIn("| | | **Model Streamer** | **5.00** | **8.0** | **4.00x** |", table)
        self.assertIn(f"| {name} | host memory | Safetensors | 20.00 | 2.0 | 1.00x |", table)
        self.assertTrue(table.startswith("## Test on local disk"))  # every table of the page, under its heading
        with open(page) as f:
            self.assertIn(table, f.read())

    def test_a_setting_with_several_values_names_the_models(self):
        out = lambda model, env: {"model": {"path": model}, "settings": {"env": env}}
        self.assertEqual(markdown._settings([out("/m/A", {"X": "4", "Y": "1"}), out("/m/B", {"X": "4", "Y": "2"}),
                                             out("s3://b/A", {"Y": "1"})]), "X=4, Y=1 (A), 2 (B)")

    def test_more_ranks_than_gpus_is_refused(self):
        self.assertIn("needs 8 GPUs, one per rank; this machine has 1", self.run_bench(gpus=1, nproc=8)[0])

    def test_nproc_alone_runs_only_the_distributed_test(self):
        self.run_bench(gpus=8, nproc=2, repeats=1, tests=DIST)
        self.assertEqual(self.ran(), [DIST])

    def test_wrong_data_fails_the_test(self):
        code, out = self.run_bench(launch=lambda cmd: child_output(cmd, errors=["w: data differs from safetensors"]),
                                   tests="streamer_cpu")
        self.assertEqual(code, 1)
        self.assertFalse(out["results"][0]["ok"])
        self.assertEqual(out["results"][0]["runs"][0]["errors"], ["w: data differs from safetensors"])

    def test_a_run_without_a_result_fails_the_test(self):
        code, out = self.run_bench(launch=lambda cmd: ("", "boom", "timed out after 3600 s"), tests="streamer_cpu")
        self.assertEqual(code, 1)
        self.assertEqual(out["results"][0], {"test": "streamer_cpu", "loader": "streamer", "group": "cpu", "ok": False,
                                             "runs": [{"failed": "timed out after 3600 s",
                                                       "checks": {"page_cache": "pass"}}] * 2})
        with open(os.path.splitext(self.out)[0] + ".md") as f:
            self.assertIn("| Model Streamer | failed | |\n", f.read())

    def test_cache_left_before_a_cold_run_is_a_warning(self):
        with mock.patch.object(runner, "evict", return_value=2 << 30):
            code, out = self.run_bench(tests="streamer_cpu", repeats=1)
        self.assertEqual(code, 0)
        self.assertEqual(out["results"][0]["runs"][0]["warnings"], ["2.0 GiB still in the page cache before the run"])
        # and the report does not call that run cold
        self.assertEqual(markdown._page_cache([out]), "not fully evicted before 1 run")
        self.assertEqual(markdown._page_cache([out, out]), "not fully evicted before 2 runs")  # counted, not merged
        out["results"][0]["runs"][0].pop("warnings")
        out["results"][0]["runs"][0].pop("warning_codes")
        self.assertEqual(markdown._page_cache([out]), "cold before every run")
        out["model"]["path"] = "s3://b/Qwen"  # nothing is evicted or checked for an S3 model
        self.assertIsNone(markdown._page_cache([out]))

    def test_a_page_cache_this_user_cannot_see_is_not_a_warning(self):
        with mock.patch.object(runner, "evict", return_value=None):
            _, out = self.run_bench(tests="streamer_cpu", repeats=1)
        run = out["results"][0]["runs"][0]
        self.assertEqual((run.get("warnings"), run["page_cache_checked"]), (None, False))
        self.assertEqual(markdown._page_cache([out]), "evicted, not verified")
        cold = {"model": {"path": "/m"}, "results": [{"runs": [{}]}]}
        self.assertEqual(markdown._page_cache([out, cold]), "not verified before 1 run")
        dirty = {"model": {"path": "/m"}, "results": [{"runs": [{"warnings": ["1.0 GiB still in the page cache before the run"]}]}]}
        self.assertEqual(markdown._page_cache([out, dirty]), "not fully evicted before 1 run; not verified before 1 run")
        from benchmark import files
        with (mock.patch.object(files.os, "geteuid", return_value=1000),
              mock.patch.object(files.os, "access", return_value=False),
              mock.patch.object(files, "resident", return_value=1 << 30)):
            self.assertIsNone(files.evict([os.path.join(self.dir.name, "m.safetensors")]))

    def test_work_after_the_clock_is_a_warning(self):
        self.assertEqual(runner.after_the_clock([{"gib": 40.0, "quiet_read_gib": 0.01, "threads_left": ["idle"]}]), [])
        self.assertEqual(runner.after_the_clock([{"gib": 40.0, "quiet_read_gib": 3.0, "rank": 0, "threads_left": ["filler"],
                                                  "threads_busy": ["filler"]}]),
                         ["3.0 GiB read from disk in the 1 s after the clock stopped",
                          "rank 0: threads the load started were still working after the clock stopped: filler"])
        # the ranks' own reads add up; a rank that cannot count its reads adds nothing
        ranks = [{"gib": 40.0, "rank": i, "quiet_read_gib": q} for i, q in enumerate((0.15, 0.15, None))]
        self.assertEqual(runner.after_the_clock(ranks[:1]), [])
        self.assertEqual(runner.after_the_clock(ranks), ["0.3 GiB read from disk in the 1 s after the clock stopped"])
        self.assertEqual(runner.after_the_clock([dict(r, quiet_read_gib=None) for r in ranks]), [])

    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "needs Linux")
    def test_quiet_counts_only_this_processs_own_reads(self):
        from benchmark import worker
        before = set(os.listdir("/proc/self/task"))
        counter = iter([1 << 30, (1 << 30) + (3 << 20)])  # read_bytes at the clock's stop and after the window
        read, _, _ = worker.quiet(before, 0.01, read=lambda: next(counter))
        self.assertEqual(read, 3 << 20)
        read, _, _ = worker.quiet(before, 0.01, read=lambda: None)  # not counted here: no check, not a warning
        self.assertIsNone(read)
        own = worker.process_read()  # /proc/self/io: this process's reads, not the disk's
        self.assertTrue(own is None or isinstance(own, int))
        with mock.patch("builtins.open", mock.mock_open(read_data="rchar: 9\nread_bytes: 4096\nwrite_bytes: 0\n")):
            self.assertEqual(worker.process_read(), 4096)
        with mock.patch("builtins.open", side_effect=PermissionError):
            self.assertIsNone(worker.process_read())

    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "needs Linux")
    def test_a_thread_left_behind_by_the_load_is_seen_and_its_work_counted(self):
        import threading
        from benchmark import worker
        before = set(os.listdir("/proc/self/task"))
        go, stop = threading.Event(), threading.Event()

        def filler():
            go.wait()
            end = time.thread_time() + 0.3
            while time.thread_time() < end and not stop.is_set():
                pass
        t = threading.Thread(target=filler)
        t.start()
        try:
            read, left, mark = worker.quiet(before, 0.05, read=lambda: None)
            self.assertEqual((read, len(left), worker.busy(left, mark)), (None, 1, []))  # alive, idle
            go.set()
            t.join()
            self.assertEqual(len(worker.busy(left, mark)), 1)  # worked, then ended after the clock
        finally:
            go.set()
            stop.set()
            t.join()

    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "needs Linux")
    def test_a_thread_that_ends_in_the_quiet_window_counts_only_if_it_worked(self):
        import threading
        from benchmark import worker
        before = set(os.listdir("/proc/self/task"))

        def ending_in_window(work_s):
            started, release = threading.Event(), threading.Event()

            def thread():
                started.set()
                release.wait()  # alive at the clock's stop
                end = time.thread_time() + work_s
                while time.thread_time() < end:
                    pass

            def ends_meanwhile(_wait_s):
                release.set()
                t.join()

            t = threading.Thread(target=thread)
            t.start()
            try:
                started.wait()
                with mock.patch.object(worker.time, "sleep", side_effect=ends_meanwhile):
                    _, left, mark = worker.quiet(before, 0.1, read=lambda: None)
                return len(left), worker.busy(left, mark)
            finally:
                release.set()
                t.join()

        self.assertEqual(ending_in_window(0)[0], 1)  # seen, though gone after the window
        self.assertEqual(ending_in_window(0)[1], [])  # a teardown thread that ends idle is not work
        self.assertEqual(len(ending_in_window(0.3)[1]), 1)  # one that works and then ends is

    def test_a_thread_clock_refused_by_the_kernel_never_counts_an_ended_thread(self):
        from benchmark import worker
        with (mock.patch.object(worker, "thread_clock", return_value=None),
              mock.patch.object(worker, "thread_cpu", side_effect=[{"1": (1.0, 0.0), "2": (0.0, 0.0)}, {"1": (1.0, 0.0)}]),
              mock.patch.object(worker, "process_cpu", side_effect=[1.0, 9.0])):
            mark = (worker.thread_runtime(), worker.process_cpu(), time.monotonic())
            self.assertEqual(mark[0], ({"1": 1.0, "2": 0.0}, False))
            self.assertEqual(worker.busy({"2": "gone"}, mark), [])  # ticks are too coarse to tell what it did

    def test_the_session_and_name_come_from_proc_stat_whatever_the_name_holds(self):
        line = "4321 (my (odd) name) S 1 4321 4300 0 -1 4194560 0 0 0 0 0 0 0 0 20 0 1 0 1 0 0\n"
        self.assertEqual(runner.parse_stat(line), ("my (odd) name", "S", 4300))
        self.assertEqual(runner.parse_stat("7 (a b) Z 1 7 7 0"), ("a b", "Z", 7))

    def test_only_the_runs_own_session_counts_as_left_behind(self):
        proc = os.path.join(self.dir.name, "proc")
        for pid, line in ((10, "10 (daemon) S 1 10 4242 0"), (11, "11 (kworker/0:1) I 2 0 0 0"),
                          (12, "12 (bash) S 1 12 12 0"), (13, "13 (my (tool) x) S 1 13 4242 0"),
                          (14, "14 (defunct) Z 1 14 4242 0")):
            os.makedirs(os.path.join(proc, str(pid)))
            with open(os.path.join(proc, str(pid), "stat"), "w") as f:
                f.write(line)
        os.makedirs(os.path.join(proc, "15"))  # gone before its stat was read
        os.makedirs(os.path.join(proc, "self"))
        self.assertEqual(runner.session_processes(4242, proc), {10: "daemon", 13: "my (tool) x"})
        self.assertEqual(runner.session_processes(None, proc), {})

    @unittest.skipUnless(os.path.isdir("/proc/self/task"), "needs Linux")
    def test_a_process_a_real_run_leaves_in_its_session_is_found(self):
        import signal
        sid = []
        out, _, killed = runner.launch(["sh", "-c", "sleep 30 & echo started"], dict(os.environ), 30, started=sid.append)
        try:
            self.assertEqual((out, killed), ("started\n", None))
            self.assertEqual(list(runner.session_processes(sid[0]).values()), ["sleep"])
            self.assertNotEqual(sid[0], os.getsid(0))  # its own session, apart from this user's other processes
        finally:
            os.killpg(sid[0], signal.SIGKILL)

    def test_a_machine_left_unclean_by_a_run_or_busy_before_it_is_a_warning(self):
        clean = {"gpus_in_use": {}, "gpu_processes": 0, "shm": 0, "locked": 0, "processes": {}}
        self.assertEqual(runner.machine_warnings(clean, clean), [])
        busy = dict(clean, gpus_in_use={3: 40.0}, gpu_processes=1)
        self.assertEqual(runner.machine_warnings(busy, busy), ["GPUs in use before the run: GPU 3 (40.0 GiB)",
                                                               "1 processes on the GPUs before the run"])
        left = dict(clean, gpus_in_use={0: 2.0}, gpu_processes=1, shm=1 << 30, locked=1 << 30,
                    processes={77: "daemon"})
        self.assertEqual(runner.machine_warnings(clean, left), [
            "GPU memory still in use after the run: GPU 0 (2.0 GiB)", "1 processes still on the GPUs after the run",
            "1.00 GiB more /dev/shm in use after the run than before it",
            "1.00 GiB more locked memory in use after the run than before it", "processes left by the run: daemon (77)"])
        states = iter([left, clean])
        with (mock.patch.object(runner, "machine_state", lambda group, nproc=None, env=None, sid=None: next(states)),
              mock.patch.object(runner.time, "sleep")):
            self.assertEqual(runner.settled("dist", 2, clean, wait_s=60), clean)  # given time to go
        with (mock.patch.object(runner, "machine_state", return_value=busy),
              mock.patch.object(runner.time, "sleep") as sleep):
            self.assertEqual(runner.settled("dist", 2, busy, wait_s=60), busy)  # pre-existing load: do not wait
            sleep.assert_not_called()
        seen = []
        states = iter([clean] + [left] * 9)

        def state(group, nproc=None, env=None, sid=None):
            seen.append(sid)
            return next(states)
        with mock.patch.object(runner, "machine_state", state), mock.patch.object(runner, "LEFT_WAIT_S", 0):
            _, out = self.run_bench(tests="streamer_cpu", repeats=1, strict=True)
        self.assertIn("processes left by the run: daemon (77)", out["results"][0]["runs"][0]["warnings"])
        self.assertEqual(seen[:2], [None, 4242])  # after the run: the processes of the run's own session

    def test_a_clean_strict_run_moves_on_at_once_and_a_default_run_checks_nothing(self):
        with (mock.patch.object(runner, "machine_state", wraps=runner.machine_state) as state,
              mock.patch.object(runner.time, "sleep") as sleep):
            code, out = self.run_bench(tests="streamer_cpu", repeats=1, strict=True)
            self.assertEqual((code, out["results"][0]["ok"], state.call_count, sleep.call_count), (0, True, 2, 0))
            self.assertIn("--strict", self.calls[0][0])
            state.reset_mock()
            code, out = self.run_bench(tests="streamer_cpu", repeats=1)
            self.assertEqual((code, state.call_count, sleep.call_count), (0, 0, 0))
            self.assertNotIn("--strict", self.calls[0][0])

    def test_without_strict_the_integrity_checks_give_no_warnings(self):
        def suspicious(cmd):
            o, e, k = child_output(cmd)
            one = json.loads(o[7:])
            one.update(disk_read_gib=1.0, quiet_read_gib=5.0, threads_busy=["filler"],
                       versions={"safetensors": "local build"})
            return "RESULT " + json.dumps(one), e, k
        busy = {"gpus_in_use": {0: 40.0}, "gpu_processes": 3, "shm": 0, "locked": 0, "processes": {77: "daemon"}}
        with mock.patch.object(runner, "machine_state", return_value=busy), mock.patch.object(runner, "LEFT_WAIT_S", 0):
            code, out = self.run_bench(launch=suspicious, tests="streamer_cpu", repeats=1)
            run = out["results"][0]["runs"][0]
            self.assertEqual((code, run.get("warnings"), run.get("errors")), (0, None, None))
            code, out = self.run_bench(launch=suspicious, tests="streamer_cpu", repeats=1, strict=True)
        self.assertEqual(code, 1)
        self.assertEqual(len(out["results"][0]["runs"][0]["warnings"]), 7)

    def test_gpu_processes_is_scoped_to_the_tests_gpus_and_skipped_for_cpu(self):
        fake = mock.Mock(returncode=0, stdout="101\n202\n")
        with mock.patch.object(runner.subprocess, "run", return_value=fake) as run:
            self.assertEqual(runner.gpu_processes("cpu"), 0)
            run.assert_not_called()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                self.assertEqual(runner.gpu_processes("cuda"), 2)
                self.assertEqual(run.call_args[0][0][:3], ["nvidia-smi", "-i", "0"])
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3,5"}):
                self.assertEqual(runner.gpu_processes("dist", 2), 2)
                self.assertEqual(run.call_args[0][0][:3], ["nvidia-smi", "-i", "2,3"])
            run.reset_mock()
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                self.assertEqual(runner.gpu_processes("cuda"), 0)
                run.assert_not_called()

    def test_machine_checks_use_child_env_gpu_visibility(self):
        child_env = {"CUDA_VISIBLE_DEVICES": "2"}
        with (mock.patch.dict(os.environ, {}, clear=False),
              mock.patch.object(runner, "gpu_memory_gib", return_value=[80.0, 80.0, 80.0])):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(runner.subprocess, "run",
                                   return_value=mock.Mock(returncode=0, stdout="4\n4\n40960\n")) as run:
                self.assertEqual(runner.gpus_in_use("cuda", env=child_env), {0: 40.0})
                self.assertEqual(runner.gpus_in_use("cpu", env=child_env), {})
                self.assertEqual(run.call_count, 1)  # CPU test did not query nvidia-smi
            with mock.patch.object(runner.subprocess, "run",
                                   return_value=mock.Mock(returncode=0, stdout="101\n")) as run:
                self.assertEqual(runner.gpu_processes("cuda", env=child_env), 1)
                self.assertEqual(run.call_args[0][0][:3], ["nvidia-smi", "-i", "2"])
                run.reset_mock()
                self.assertEqual(runner.gpu_processes("cpu", env=child_env), 0)
                run.assert_not_called()

    def test_failed_runs_retain_page_cache_state_and_warnings(self):
        with mock.patch.object(runner, "evict", return_value=None):
            code, out = self.run_bench(launch=lambda cmd: ("", "boom", "timed out after 3600 s"),
                                       tests="streamer_cpu", repeats=1)
        self.assertEqual(code, 1)
        self.assertIs(out["results"][0]["runs"][0]["page_cache_checked"], False)
        self.assertEqual(markdown._page_cache([out]), "evicted, not verified")
        with mock.patch.object(runner, "evict", return_value=2 << 30):
            code, out = self.run_bench(launch=lambda cmd: ('RESULT {"startup_s": 1, "gib": 1, "tensors": 1, '
                                                           '"pkg": null, "errors": []}', "", None),
                                       gpus=1, repeats=1, vllm=True, tests="vllm_streamer")
        self.assertEqual(code, 1)
        self.assertEqual(out["results"][0]["runs"][0]["warnings"], ["2.0 GiB still in the page cache before the run"])
        self.assertEqual(markdown._page_cache([out]), "not fully evicted before 1 run")

    def test_a_local_build_of_anything_but_the_streamer_is_a_warning(self):
        self.assertEqual(runner.local_builds({"runai-model-streamer": "local build", "torch": "2.9.0"}), [])
        self.assertEqual(runner.local_builds({"safetensors": "local build", "torch": "2.9.0"}),
                         ["safetensors is a local build, not the installed safetensors"])

    def test_strict_makes_a_warning_fail_the_run(self):
        with mock.patch.object(runner, "evict", return_value=2 << 30):
            code, out = self.run_bench(tests="streamer_cpu", repeats=1)
            self.assertEqual((code, out["results"][0]["ok"]), (0, True))
            code, out = self.run_bench(tests="streamer_cpu", repeats=1, strict=True)
        self.assertEqual((code, out["results"][0]["ok"]), (1, False))
        self.assertEqual(out["results"][0]["runs"][0]["errors"], ["--strict: 2.0 GiB still in the page cache before the run"])

    def test_vllm_checks_local_builds_and_honors_strict(self):
        def vllm_local(cmd):
            o, e, k = child_output(cmd)
            lines = o.splitlines()
            rec = json.loads(lines[-1][7:])
            rec["versions"] = {"runai-model-streamer": "local build", "vllm": "local build", "torch": "2.9.0"}
            lines[-1] = "RESULT " + json.dumps(rec)
            return "\n".join(lines), e, k
        code, out = self.run_bench(launch=vllm_local, gpus=1, repeats=1, vllm=True, tests="vllm_streamer")
        self.assertEqual((code, out["results"][0]["ok"]), (0, True))
        self.assertNotIn("warnings", out["results"][0]["runs"][0])  # checked only with --strict
        self.assertNotIn("errors", out["results"][0]["runs"][0])
        code, out = self.run_bench(launch=vllm_local, gpus=1, repeats=1, vllm=True, tests="vllm_streamer", strict=True)
        self.assertEqual((code, out["results"][0]["ok"]), (1, False))
        self.assertEqual(out["results"][0]["runs"][0]["warnings"], ["vllm is a local build, not the installed vllm"])
        self.assertEqual(out["results"][0]["runs"][0]["errors"], ["--strict: vllm is a local build, not the installed vllm"])

    def test_test_selection_errors(self):
        self.assertIn("needs --nproc", self.run_bench(tests=DIST)[0])
        self.assertIn("--nproc is for", self.run_bench(gpus=2, nproc=2, tests="streamer_cuda")[0])
        self.assertIn("unknown test", self.run_bench(tests="nope")[0])

    def test_an_s3_run_without_an_s3_ceiling_is_not_scored(self):
        self.assertEqual(profile.ceilings_for("streamer_cpu", PROFILE, remote=True)[0], None)  # no S3 ceiling

    def test_structured_checks_and_warning_codes_on_strict_run(self):
        def noisy(cmd):
            o, e, k = child_output(cmd)
            rec = json.loads(o[7:])
            rec.update(disk_read_gib=10.0, quiet_read_gib=2.0, threads_busy=["worker"],
                       versions={"runai-model-streamer": "local build", "torch": "local build", "safetensors": "local build"})
            return "RESULT " + json.dumps(rec), e, k

        busy = {"gpus_in_use": {0: 4.0}, "gpu_processes": 1, "shm": 0, "locked": 0, "processes": {}}
        left = {"gpus_in_use": {0: 4.0}, "gpu_processes": 1, "shm": 128 << 20, "locked": 0, "processes": {99: "bg"}}
        with mock.patch.object(runner, "evict", return_value=1 << 30), \
                mock.patch.object(runner, "machine_state", side_effect=[busy, left]), \
                mock.patch.object(runner, "settled", return_value=left), \
                mock.patch.dict(os.environ, {"LD_PRELOAD": "/tmp/hook.so"}, clear=False):
            code, out = self.run_bench(launch=noisy, tests="streamer_cpu", repeats=1, strict=True)
        self.assertEqual(code, 1)
        run = out["results"][0]["runs"][0]
        self.assertEqual(run["checks"], {
            "page_cache": "fail",
            "env_hygiene": "fail",
            "machine_idle_before": "fail",
            "machine_clean_after": "fail",
            "disk_read": "fail",
            "post_clock_quiet": "fail",
            "local_builds": "fail",
            "validation": "pass",
        })
        self.assertEqual(run["warning_codes"], [
            "page_cache_residual",
            "unsafe_env",
            "gpu_memory_in_use_before",
            "gpu_processes_before",
            "shm_leftover",
            "processes_leftover",
            "low_disk_read",
            "post_clock_disk_read",
            "post_clock_threads_busy",
            "local_build",
        ])

    def test_clean_strict_run_reports_all_checks_passing(self):
        def clean_child(cmd):
            o, e, k = child_output(cmd)
            rec = json.loads(o[7:])
            rec["disk_read_gib"] = 40.0
            return "RESULT " + json.dumps(rec), e, k

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LD_PRELOAD", None)
            os.environ.pop("PYTHONSTARTUP", None)
            code, out = self.run_bench(launch=clean_child, tests="streamer_cpu", repeats=1, strict=True)
        self.assertEqual(code, 0)
        run = out["results"][0]["runs"][0]
        self.assertNotIn("warnings", run)
        self.assertNotIn("warning_codes", run)
        self.assertEqual(run["checks"], {
            "page_cache": "pass",
            "env_hygiene": "pass",
            "machine_idle_before": "pass",
            "machine_clean_after": "pass",
            "disk_read": "pass",
            "post_clock_quiet": "pass",
            "local_builds": "pass",
            "validation": "pass",
        })

    def test_inherited_runai_streamer_env_is_recorded_in_settings(self):
        base = {
            "PATH": "/usr/bin",
            "RUNAI_STREAMER_FS_STRATEGY": "sync_buffered",
            "RUNAI_STREAMER_FS_QUEUE_DEPTH": "32",
            "UNRELATED_VAR": "ignored",
        }
        with mock.patch.dict(os.environ, base, clear=True):
            code, out = self.run_bench(tests="streamer_cpu", repeats=1,
                                       env=["RUNAI_STREAMER_FS_QUEUE_DEPTH=64", "EXTRA=1"])
        self.assertEqual(code, 0)
        self.assertEqual(out["settings"]["env"], {
            "RUNAI_STREAMER_FS_STRATEGY": "sync_buffered",
            "RUNAI_STREAMER_FS_QUEUE_DEPTH": "64",
            "EXTRA": "1",
        })
        self.assertNotIn("clean_env", out["settings"])

    def test_clean_env_strips_overrides_and_keeps_essentials(self):
        base = {
            "PATH": "/usr/bin",
            "HOME": "/home/u",
            "LD_LIBRARY_PATH": "/opt/cuda/lib64",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "NCCL_DEBUG": "WARN",
            "AWS_ENDPOINT_URL": "https://s3.local",
            "PYTHONPATH": "/src/streamer",
            "RUNAI_STREAMER_FS_STRATEGY": "sync_buffered",
            "LD_PRELOAD": "/tmp/hook.so",
            "PYTHONSTARTUP": "/tmp/start.py",
            "CUSTOM_NOISE": "drop-me",
        }
        with mock.patch.dict(os.environ, base, clear=True):
            code, out = self.run_bench(tests="streamer_cpu", repeats=1, clean_env=True, strict=True,
                                       env=["RUNAI_STREAMER_FS_QUEUE_DEPTH=128"])
        self.assertEqual(code, 0)
        _, child_env = self.calls[0]
        for kept in ("PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NCCL_DEBUG",
                     "AWS_ENDPOINT_URL", "PYTHONPATH"):
            self.assertEqual(child_env[kept], base[kept])
        for stripped in ("RUNAI_STREAMER_FS_STRATEGY", "LD_PRELOAD", "PYTHONSTARTUP", "CUSTOM_NOISE"):
            self.assertNotIn(stripped, child_env)
        self.assertEqual(child_env["RUNAI_STREAMER_FS_QUEUE_DEPTH"], "128")
        self.assertEqual(child_env["RUNAI_STREAMER_LOG_LEVEL"], "INFO")
        self.assertEqual(child_env["RUNAI_STREAMER_LOG_TO_STDERR"], "1")
        self.assertTrue(out["settings"]["clean_env"])
        self.assertEqual(out["settings"]["env"], {"RUNAI_STREAMER_FS_QUEUE_DEPTH": "128"})
        self.assertEqual(out["results"][0]["runs"][0]["checks"]["env_hygiene"], "pass")

    def test_strict_warns_on_ld_preload_and_pythonstartup(self):
        for var, val in (("LD_PRELOAD", "/tmp/a.so"), ("PYTHONSTARTUP", "/tmp/s.py")):
            with mock.patch.dict(os.environ, {"PATH": "/usr/bin", var: val}, clear=True):
                code, out = self.run_bench(tests="streamer_cpu", repeats=1, strict=False)
                self.assertEqual(code, 0)
                self.assertNotIn("warnings", out["results"][0]["runs"][0])
                code, out = self.run_bench(tests="streamer_cpu", repeats=1, strict=True)
                self.assertEqual(code, 1)
                run = out["results"][0]["runs"][0]
                self.assertEqual(run["warnings"], [f"{var} is set in the environment"])
                self.assertEqual(run["warning_codes"], ["unsafe_env"])
                self.assertEqual(run["checks"]["env_hygiene"], "fail")


if __name__ == "__main__":
    unittest.main()
