# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loaders that cheat, and the checks of worker.py that must catch each of them. CPU only, but they need torch and
safetensors (skipped without them):

    python3 -m unittest discover -s benchmarks/tests
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

WORLD = 8


@unittest.skipIf(torch is None, "needs torch and safetensors")
class CheatTest(unittest.TestCase):
    def setUp(self):
        from benchmark import worker
        self.worker = worker
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        g = torch.Generator().manual_seed(0)
        self.tensors = {f"layers.{i}.w": torch.randn(64, generator=g).to(torch.bfloat16) for i in range(64)}
        self.path = os.path.join(self.dir.name, "m.safetensors")
        save_file(self.tensors, self.path)
        self.expected, self.where = worker.expected_tensors([self.path])

    def errors(self, loaded, keep=None, device="cpu"):
        """What a rank's validation says of a load: (name, tensor) pairs, of which it keeps keep (default: all)."""
        loaded = list(loaded)
        seen = {n: self.worker.facts(t) for n, t in loaded}
        devices = {n: t.device for n, t in loaded}
        kept = {n: t for n, t in loaded if keep is None or n in keep}
        return self.worker.placement(devices.items(), torch.device(device)) + self.worker.check(seen, kept, self.expected, self.where)

    def honest(self):
        return [(n, t.clone()) for n, t in self.tensors.items()]

    def test_an_honest_load_passes(self):
        self.assertEqual(self.errors(self.honest()), [])

    def test_a_flipped_byte_is_caught(self):
        loaded = self.honest()
        loaded[5][1].view(torch.uint8)[3] ^= 1
        self.assertEqual(self.errors(loaded), ["layers.5.w: data differs from safetensors"])

    def test_tensors_left_in_host_memory_are_caught(self):
        # the right bytes, but on the host: read (or mapped) only when validated, after the clock
        errors = self.errors(self.honest(), device="cuda:0")
        self.assertEqual(len(errors), 1)
        self.assertIn("not on cuda:0 (64 tensors)", errors[0])

    def test_non_owned_misplaced_tensor_in_distributed_is_caught(self):
        names = sorted(self.expected)
        keep = self.worker.share(names, 0, WORLD, "0000000000000000")
        non_owned = next(n for n in names if n not in keep)
        devices = {n: torch.device("cpu") if n == non_owned else torch.device("cuda", 0) for n in names}
        self.assertEqual(self.worker.placement(devices.items(), torch.device("cuda", 0)),
                         [f"{non_owned}: on cpu, not on cuda:0 (1 tensors)"])
        all_gpu = {n: torch.device("cuda", 0) for n in names}
        self.assertEqual(self.worker.placement(all_gpu.items(), torch.device("cuda", 0)), [])

    def test_a_late_background_fill_is_caught(self):
        before = set(os.listdir("/proc/self/task"))
        window_over = threading.Event()
        loaded = [(n, torch.empty_like(t)) for n, t in self.tensors.items()]  # handed over before they are filled

        def fill():
            window_over.wait()  # waits out the quiet time after the clock, then does the load's work
            end = time.thread_time() + 0.3
            while time.thread_time() < end:
                pass
            for (_, t), src in zip(loaded, self.tensors.values()):
                t.copy_(src)
        filler = threading.Thread(target=fill)
        filler.start()
        read, left, mark = self.worker.quiet(before, 0.05, read=lambda: None)
        window_over.set()
        filler.join()  # done before validation: the bytes are right by then
        self.assertEqual(self.errors(loaded), [])
        self.assertEqual(len(self.worker.busy(left, mark)), 1)  # but the thread that did it is seen

    def test_an_honest_load_whose_helper_thread_ends_idle_after_the_clock_passes(self):
        before = set(os.listdir("/proc/self/task"))
        group_destroyed = threading.Event()
        watchdog = threading.Thread(target=group_destroyed.wait)  # a communicator's watchdog, ending at teardown
        watchdog.start()
        loaded = self.honest()
        read, left, mark = self.worker.quiet(before, 0.05, read=lambda: 0)
        group_destroyed.set()
        watchdog.join()
        self.assertEqual((read, len(left)), (0, 1))
        self.assertEqual(self.errors(loaded), [])
        self.assertEqual(self.worker.busy(left, mark), [])

    def test_validation_on_torchs_thread_pool_is_not_work_after_the_clock(self):
        # a fresh process: in this one, earlier tests may have started the pool already
        script = (
            "import json, os, sys, torch\n"
            "from benchmark import worker\n"
            "if sys.argv[1] == 'started': worker.start_thread_pool()\n"
            "before = set(os.listdir('/proc/self/task'))\n"
            "loaded = torch.randn(1 << 22).to(torch.bfloat16)\n"
            "loaded.reshape(-1).view(torch.uint8)[::4096].sum()\n"  # an honest host load touches every page
            "_, left, mark = worker.quiet(before, 0.01, read=lambda: None)\n"
            "ref = loaded.clone()\n"
            "for _ in range(5): torch.equal(loaded.view(torch.uint8), ref.view(torch.uint8))\n"  # validation
            "print(json.dumps([torch.get_num_threads(), len(left), worker.busy(left, mark)]))\n")

        def load(pool):
            out = subprocess.run([sys.executable, "-c", script, pool], capture_output=True, text=True, check=True,
                                 env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
            return json.loads(out.stdout)
        threads, left, _ = load("cold")
        self.assertEqual(left, threads - 1)  # the pool would be counted as the load's threads
        self.assertEqual(load("started")[1:], [0, []])

    def test_reading_the_model_after_the_clock_is_caught(self):
        from benchmark import runner
        before = set(os.listdir("/proc/self/task"))
        read_bytes = [0]
        loaded = [(n, torch.empty_like(t)) for n, t in self.tensors.items()]

        def late_reader():  # this process's own reads from storage, as /proc/self/io counts them
            for (_, t), src in zip(loaded, self.tensors.values()):
                t.copy_(src)
                read_bytes[0] += 64 << 20
        reader = threading.Thread(target=late_reader)

        def read_while_quiet(_wait_s):
            reader.start()
            reader.join()
        with mock.patch.object(self.worker.time, "sleep", side_effect=read_while_quiet):
            read, _, _ = self.worker.quiet(before, 1.0, read=lambda: read_bytes[0])
        self.assertEqual(self.errors(loaded), [])  # the bytes are right by validation
        self.assertEqual(runner.after_the_clock([{"gib": 0.01, "quiet_read_gib": round(read / (1 << 30), 3)}]),
                         ["4.0 GiB read from disk in the 1 s after the clock stopped"])

    def test_right_bytes_only_for_the_rank_that_validates_them_is_caught(self):
        def owner_only(rank):
            """A loader that knows the old, fixed keep rule: right bytes only where that rank checks them."""
            for n, t in self.tensors.items():
                yield n, t.clone() if zlib.crc32(n.encode()) % WORLD == rank else torch.zeros_like(t)

        def ranks_errors(salt):
            names = sorted(self.expected)
            return [e for r in range(WORLD) for e in self.errors(owner_only(r), self.worker.share(names, r, WORLD, salt))]
        self.assertEqual(ranks_errors(""), [])  # the fixed rule let it through
        self.assertNotEqual(ranks_errors("0000000000000000"), [])  # a salt drawn for the run does not


if __name__ == "__main__":
    unittest.main()
