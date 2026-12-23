# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""peak_gpu_gib from the measured process to the report, with torch and the GPU stood in for: no torch, GPU,
CUDA driver or NVML needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import GIB, report, worker  # noqa: E402

import test_runner  # noqa: E402

MEASURE = {"mem_get_info", "device_memory_used", "memory_reserved", "max_memory_reserved", "reset_peak_memory_stats"}


class FakeCuda:
    """torch.cuda on one GPU whose counters the fake load moves. driver and nvml are False where that count
    is not available. Every call is logged, with "load" marking the timed load's start and end."""

    def __init__(self, used=1 * GIB, reserved=2 << 20, driver=True, nvml=True, total=80 * GIB):
        self.total, self.used, self.reserved, self.max_reserved = total, used, reserved, reserved
        self.driver, self.nvml, self.calls = driver, nvml, []

    def _log(self, name):
        self.calls.append(name)

    def mem_get_info(self, device=None):
        self._log("mem_get_info")
        if not self.driver:
            raise RuntimeError("CUDA driver initialization failed")
        return self.total - self.used, self.total

    def device_memory_used(self, device=None):
        self._log("device_memory_used")
        if not self.nvml:
            raise ModuleNotFoundError("No module named 'pynvml'")
        return self.used

    def memory_reserved(self, device=None):
        self._log("memory_reserved")
        return self.reserved

    def max_memory_reserved(self, device=None):
        self._log("max_memory_reserved")
        return self.max_reserved

    def reset_peak_memory_stats(self, device=None):
        self._log("reset_peak_memory_stats")
        self.max_reserved = self.reserved

    def torch_alloc(self, n):
        self.reserved += n
        self.used += n
        self.max_reserved = max(self.max_reserved, self.reserved)

    def torch_release(self, n):
        """Cached blocks given back to the driver (empty_cache)."""
        self.reserved -= n
        self.used -= n

    def outside_alloc(self, n):
        self.used += n

    def current_device(self):
        return 0

    def set_device(self, i):
        pass

    def synchronize(self):
        pass

    def get_device_name(self, i):
        return "H200"

    def device_count(self):
        return 1


class NoCuda:
    def __getattr__(self, name):
        raise AssertionError(f"torch.cuda.{name} used by a run to host memory")


class FakeDist:
    """torch.distributed as one rank of a world of one."""
    GroupMember = types.SimpleNamespace(WORLD=None)

    def init_process_group(self, backend):
        pass

    def get_rank(self):
        return 0

    def get_world_size(self):
        return 1

    def new_group(self, backend=None):
        return object()

    def broadcast_object_list(self, objects, src, group=None):
        pass

    def barrier(self, group=None):
        pass

    def all_gather_object(self, out, obj):
        out[0] = obj


class FakeTensor:
    def __init__(self, nbytes, device):
        self.shape, self.device, self.dtype, self.n = (nbytes,), device, "torch.uint8", nbytes

    def numel(self):
        return self.n

    def element_size(self):
        return 1


def fake_torch(cuda):
    t = types.ModuleType("torch")
    t.cuda, t.distributed = cuda, FakeDist()
    t.zeros = lambda *a, **k: None
    t.device = lambda kind, index=None: kind if index is None else f"{kind}:{index}"
    return t


def as_gib(n):
    return round(n / GIB, 2)


class GpuMeasureTest(unittest.TestCase):
    def test_the_driver_counts_first_then_nvml_then_nothing(self):
        cuda = FakeCuda(used=3 * GIB)
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda)}):
            self.assertEqual(worker.gpu_used(0), 3 * GIB)
            self.assertEqual(cuda.calls, ["mem_get_info"])  # NVML is not asked when the driver answers
            cuda.driver, cuda.calls = False, []
            self.assertEqual(worker.gpu_used(0), 3 * GIB)
            self.assertEqual(cuda.calls, ["mem_get_info", "device_memory_used"])
            cuda.nvml = False
            self.assertIsNone(worker.gpu_used(0))

    def test_a_torch_without_device_memory_used_falls_back_to_nothing(self):
        cuda = FakeCuda(driver=False)
        cuda.device_memory_used = None  # torch older than 2.6 has no NVML count: calling None raises
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda)}):
            self.assertIsNone(worker.gpu_used(0))

    def peak(self, cuda, load):
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda)}):
            mark = worker.gpu_mark(0)
            load(cuda)
            return worker.gpu_peak(0, mark)

    def test_memory_held_outside_torch_at_the_end_is_counted(self):
        def load(cuda):
            cuda.torch_alloc(10 * GIB)
            cuda.outside_alloc(GIB // 2)  # a communicator, CUDA streams: cuMemAlloc'd, not torch's
        self.assertEqual(self.peak(FakeCuda(), load),
                         {"peak_gpu_gib": as_gib((2 << 20) + 10 * GIB + GIB // 2), "gpu_outside_torch_gib": 0.5})

    def test_torchs_peak_reserve_wins_when_it_was_freed_before_the_end(self):
        def load(cuda):
            cuda.torch_alloc(12 * GIB)
            cuda.torch_release(4 * GIB)  # staging given back before the clock stopped
            cuda.outside_alloc(GIB)
        self.assertEqual(self.peak(FakeCuda(), load),
                         {"peak_gpu_gib": as_gib((2 << 20) + 12 * GIB), "gpu_outside_torch_gib": 1.0})

    def test_the_reserve_counts_cached_blocks_that_allocated_memory_would_miss(self):
        def load(cuda):
            cuda.torch_alloc(8 * GIB)
        self.assertEqual(self.peak(FakeCuda(), load)["peak_gpu_gib"], as_gib((2 << 20) + 8 * GIB))

    def test_memory_freed_outside_torch_does_not_make_the_peak_smaller(self):
        cuda = FakeCuda(used=5 * GIB)

        def load(cuda):
            cuda.torch_alloc(4 * GIB)
            cuda.used -= 2 * GIB  # something else let go of memory during the load
        self.assertEqual(self.peak(cuda, load),
                         {"peak_gpu_gib": as_gib((2 << 20) + 4 * GIB), "gpu_outside_torch_gib": 0.0})

    def test_without_a_driver_or_nvml_count_the_peak_is_torchs_alone(self):
        def load(cuda):
            cuda.torch_alloc(6 * GIB)
            cuda.outside_alloc(3 * GIB)  # there, but nobody can count it
        self.assertEqual(self.peak(FakeCuda(driver=False, nvml=False), load),
                         {"peak_gpu_gib": as_gib((2 << 20) + 6 * GIB), "gpu_outside_torch_gib": None})

    def test_the_nvml_count_stands_in_for_the_driver(self):
        def load(cuda):
            cuda.torch_alloc(6 * GIB)
            cuda.outside_alloc(3 * GIB)
        self.assertEqual(self.peak(FakeCuda(driver=False), load),
                         {"peak_gpu_gib": as_gib((2 << 20) + 9 * GIB), "gpu_outside_torch_gib": 3.0})


class MeasuredProcessTest(unittest.TestCase):
    """single() and distributed() themselves, with the loader, the validation and the exit stood in for."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        header = json.dumps({"a": {"dtype": "U8", "shape": [12], "data_offsets": [0, 12]},
                             "b": {"dtype": "U8", "shape": [4], "data_offsets": [12, 16]}}).encode()
        with open(os.path.join(self.dir.name, "m.safetensors"), "wb") as f:
            f.write(len(header).to_bytes(8, "little") + header + bytes(16))

    def run_worker(self, fn, child, cuda, torch_gib=10, outside_gib=0.5):
        a = argparse.Namespace(model_dir=self.dir.name, ref_dir=None, child=child, validate="20", strict=False)
        in_load, calls = [], cuda.calls if isinstance(cuda, FakeCuda) else []

        def load(loader, files, device, distributed=False):
            in_load.append(len(calls))
            if device == "cuda":
                cuda.torch_alloc(int(torch_gib * GIB))
                cuda.outside_alloc(int(outside_gib * GIB))
            for name, n in (("a", 12), ("b", 4)):
                yield name, FakeTensor(n, "cuda:0" if device == "cuda" else device)
            in_load.append(len(calls))

        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda), "torch.distributed": FakeDist()}), \
                mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}), \
                mock.patch.object(worker, "load", load), mock.patch.object(worker, "check", return_value=[]), \
                mock.patch.object(worker, "placement", return_value=[]), \
                mock.patch.object(worker, "start_thread_pool"), mock.patch.object(worker, "versions", return_value={}), \
                mock.patch.object(worker, "streamer_pkg", return_value="/site/runai_model_streamer"), \
                mock.patch.object(worker, "disk_stats", return_value=None), \
                mock.patch.object(worker, "resident", return_value=0), \
                mock.patch.object(worker.os, "_exit", side_effect=SystemExit), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit):
                fn(a)
        line = next(l for l in out.getvalue().splitlines() if l.startswith("RESULT "))
        self.calls_in_load = in_load
        return json.loads(line[7:])

    def assert_nothing_measured_during_the_load(self, cuda):
        start, end = self.calls_in_load
        self.assertEqual([c for c in cuda.calls[start:end] if c in MEASURE], [])

    def test_a_single_gpu_run_reports_its_peak_with_what_is_held_outside_torch(self):
        cuda = FakeCuda()
        r = self.run_worker(worker.single, "streamer_cuda", cuda)
        self.assertEqual((r["peak_gpu_gib"], r["gpu_outside_torch_gib"]), (as_gib((2 << 20) + 10.5 * GIB), 0.5))
        self.assertIn("reset_peak_memory_stats", cuda.calls)
        self.assert_nothing_measured_during_the_load(cuda)

    def test_a_single_gpu_run_without_a_driver_or_nvml_count_still_reports_torchs_peak(self):
        cuda = FakeCuda(driver=False, nvml=False)
        r = self.run_worker(worker.single, "safetensors_cuda", cuda)
        self.assertEqual((r["peak_gpu_gib"], r["gpu_outside_torch_gib"]), (as_gib((2 << 20) + 10 * GIB), None))

    def test_a_run_to_host_memory_has_no_gpu_fields_and_never_touches_cuda(self):
        r = self.run_worker(worker.single, "streamer_cpu", NoCuda())
        self.assertNotIn("peak_gpu_gib", r)
        self.assertNotIn("gpu_outside_torch_gib", r)
        self.assertEqual((r["tensors"], r["errors"]), (2, []))

    def test_a_rank_reports_its_peak_with_what_is_held_outside_torch(self):
        cuda = FakeCuda()
        (r,) = self.run_worker(worker.distributed, "streamer_dist", cuda, torch_gib=4, outside_gib=1)
        self.assertEqual((r["rank"], r["peak_gpu_gib"], r["gpu_outside_torch_gib"]),
                         (0, as_gib((2 << 20) + 5 * GIB), 1.0))
        self.assert_nothing_measured_during_the_load(cuda)

    def test_a_rank_without_a_driver_count_uses_nvml(self):
        (r,) = self.run_worker(worker.distributed, "instanttensor_dist", FakeCuda(driver=False), torch_gib=4,
                               outside_gib=1)
        self.assertEqual((r["peak_gpu_gib"], r["gpu_outside_torch_gib"]), (as_gib((2 << 20) + 5 * GIB), 1.0))


def gpu_child(peaks):
    """A measured process's output with each test's own peak_gpu_gib: {test: one value, or one per rank}."""
    def launch(cmd):
        out, err, killed = test_runner.child_output(cmd)
        test = cmd[cmd.index("--child") + 1]
        one = json.loads(out[7:])
        if test in peaks:
            if isinstance(one, list):
                for x, gib in zip(one, peaks[test]):
                    x["peak_gpu_gib"] = gib
            else:
                one["peak_gpu_gib"] = peaks[test]
        return "RESULT " + json.dumps(one), err, killed
    return launch


class ReportTest(unittest.TestCase):
    """peak_gpu_gib through the runner, the summary and the table."""
    setUp = test_runner.RunnerTest.setUp
    run_bench = test_runner.RunnerTest.run_bench

    def test_a_single_gpu_run_keeps_its_peak_and_a_host_run_has_none(self):
        code, out = self.run_bench(launch=gpu_child({"streamer_cuda": 15.2}), tests="streamer_cpu,streamer_cuda")
        self.assertEqual(code, 0)
        cpu, cuda = out["results"]
        self.assertEqual([r["peak_gpu_gib"] for r in cuda["runs"]], [15.2, 15.2])
        self.assertEqual(cuda["peak_gpu_gib"], 15.2)
        self.assertNotIn("peak_gpu_gib", cpu)
        self.assertFalse(any("peak_gpu_gib" in r for r in cpu["runs"]))

    def test_a_distributed_run_keeps_the_fullest_ranks_peak(self):
        code, out = self.run_bench(launch=gpu_child({"streamer_dist": [6.0, 7.5]}), gpus=2, nproc=2,
                                   tests="streamer_dist")
        self.assertEqual(code, 0)
        (r,) = out["results"]
        self.assertEqual([x["peak_gpu_gib"] for x in r["runs"]], [7.5, 7.5])
        self.assertEqual(r["peak_gpu_gib"], 7.5)

    def test_a_rank_without_a_peak_leaves_the_others(self):
        _, out = self.run_bench(launch=gpu_child({"streamer_dist": [None, 6.5]}), gpus=2, nproc=2,
                                tests="streamer_dist", repeats=1)
        self.assertEqual(out["results"][0]["runs"][0]["peak_gpu_gib"], 6.5)
        _, out = self.run_bench(launch=gpu_child({"streamer_dist": [None, None]}), gpus=2, nproc=2,
                                tests="streamer_dist", repeats=1)
        self.assertNotIn("peak_gpu_gib", out["results"][0]["runs"][0])
        self.assertNotIn("peak_gpu_gib", out["results"][0])

    def test_the_test_keeps_the_largest_peak_of_its_good_runs(self):
        model = {"gib": 40.0}
        runs = [{"load_s": 5.0, "gibps": 8.0, "cpu_s": 8.0, "peak_rss_gib": 4.0, "peak_gpu_gib": g}
                for g in (15.2, 16.4, 15.9)]
        s = report.summarize("streamer_cuda", runs + [{"failed": "boom"}], model, set(), None, False)
        self.assertEqual(s["peak_gpu_gib"], 16.4)
        # a good run without it, as from an older results file: the test gives none rather than a partial one
        s = report.summarize("streamer_cuda", runs + [{"load_s": 5.0, "gibps": 8.0}], model, set(), None, False)
        self.assertNotIn("peak_gpu_gib", s)
        s = report.summarize("streamer_cuda", [{"failed": "boom"}], model, set(), None, False)
        self.assertNotIn("peak_gpu_gib", s)

    def test_the_table_has_a_gpu_column(self):
        printed = io.StringIO()
        with mock.patch.object(report, "markdown") as md, contextlib.redirect_stdout(printed):
            md.write.return_value = "results.md"
            runs = {"streamer_cpu": [{"load_s": 5.0, "gibps": 8.0, "cpu_s": 8.0, "peak_rss_gib": 4.0}],
                    "streamer_cuda": [{"load_s": 5.0, "gibps": 8.0, "cpu_s": 8.0, "peak_rss_gib": 4.0,
                                       "peak_gpu_gib": 15.24}],
                    "streamer_dist": [{"failed": "boom"}]}
            a = argparse.Namespace(repeats=1, nproc=None, vllm_args={}, out=self.out)
            report.report(a, runs, {n: set() for n in runs}, {"gib": 40.0}, [], {}, {}, {}, None, None, False)
        header, cpu, cuda, dist = printed.getvalue().strip().splitlines()[1:5]
        self.assertIn("rss GiB  gpu GiB  valid", header)
        self.assertTrue(cpu.endswith("     4.0      n/a  yes"), cpu)
        self.assertTrue(cuda.endswith("     4.0     15.2  yes"), cuda)
        self.assertTrue(dist.endswith("FAILED"), dist)
        with open(self.out) as f:
            results = {s["test"]: s for s in json.load(f)["results"]}
        self.assertEqual(results["streamer_cuda"]["peak_gpu_gib"], 15.24)
        self.assertNotIn("peak_gpu_gib", results["streamer_cpu"])


if __name__ == "__main__":
    unittest.main()
