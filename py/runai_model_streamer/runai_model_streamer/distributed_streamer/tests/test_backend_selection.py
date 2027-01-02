# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from runai_model_streamer.distributed_streamer import distributed_streamer
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    dist_device_bytes_required,
    get_backend_for_device,
    get_backends,
)

MAX_CHUNK = 1000
# From the function the check itself calls, so the boundary cannot drift from the production one.
# No request is set on these streamers, so their params carry the empty-request height.
REQUIRED = dist_device_bytes_required(MAX_CHUNK, 1)


def init_string(backend: str, config: str, cuda_available: bool = False):
    """Patches for a default process group created by init_process_group(backend).

    config is what torch reports for it: the device:backend form that BackendConfig builds."""
    return (
        patch.object(distributed_streamer.dist, "is_initialized", return_value=True),
        patch.object(distributed_streamer.dist, "get_world_size", return_value=2),
        patch.object(distributed_streamer.dist, "get_backend", return_value=backend),
        patch.object(distributed_streamer.dist, "get_backend_config", return_value=config),
        patch.object(distributed_streamer.torch.cuda, "is_available", return_value=cuda_available),
    )


@contextlib.contextmanager
def without_torch_xpu():
    """torch without the xpu module, as in older versions."""
    had_xpu = hasattr(torch, "xpu")
    saved = getattr(torch, "xpu", None)
    if had_xpu:
        del torch.xpu
    try:
        yield
    finally:
        if had_xpu:
            torch.xpu = saved


class TestBackendLookup(unittest.TestCase):
    """get_backends reads the backend of each device type, whichever way the group was initialized."""

    def lookup(self, backend, config):
        patches = init_string(backend, config)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return get_backends()

    def test_real_gloo_group(self):
        # The configs above are mocked; this one comes from torch itself.
        with tempfile.TemporaryDirectory() as store:
            dist.init_process_group("gloo", init_method=f"file://{store}/store", rank=0, world_size=1)
            try:
                backends = get_backends()
                self.assertEqual(backends["cpu"], "gloo")
                self.assertEqual(set(backends.values()), {"gloo"})
            finally:
                dist.destroy_process_group()

    def test_device_prefixed_strings(self):
        self.assertEqual(
            self.lookup("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo"), {"cuda": "nccl", "cpu": "gloo"})
        self.assertEqual(self.lookup("cuda:nccl", "cuda:nccl"), {"cuda": "nccl"})

    def test_plain_strings(self):
        self.assertEqual(self.lookup("nccl", "cuda:nccl"), {"cuda": "nccl"})
        self.assertEqual(self.lookup("gloo", "cpu:gloo,cuda:gloo"), {"cpu": "gloo", "cuda": "gloo"})

    def test_device_strings(self):
        self.lookup("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo")
        self.assertEqual(get_backend_for_device("cuda"), "nccl")
        self.assertEqual(get_backend_for_device("cuda:3"), "nccl")
        self.assertEqual(get_backend_for_device("cpu"), "gloo")
        self.assertIsNone(get_backend_for_device("xpu"))


class TestSetIsDistributed(unittest.TestCase):
    """set_is_distributed decides from the backend that serves the device."""

    def decide(self, backend, config, device, enable_dist="auto", cuda_free_memory=None,  # noqa: PLR0913
               xpu_free_memory=None, torch_has_xpu=True):
        """cuda_free_memory and xpu_free_memory, when given, make that device available with that
        much free memory. torch_has_xpu=False removes torch.xpu, which older torch does not have."""
        patches = init_string(backend, config, cuda_available=cuda_free_memory is not None)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        xpu = MagicMock()
        xpu.is_available.return_value = xpu_free_memory is not None
        with (patch.object(distributed_streamer.torch, "xpu", xpu, create=True) if torch_has_xpu
              else without_torch_xpu()):
            with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": enable_dist}):
                with DistributedStreamer() as streamer:
                    streamer.params.max_chunk = MAX_CHUNK
                    # ONE seam for both vendors: the check reads the group minimum through
                    # get_min_device_free_memory, which also takes the collective these tests
                    # have no group for.
                    free = (xpu_free_memory if distributed_streamer.torch.device(device).type == "xpu"
                            else cuda_free_memory)
                    with patch.object(streamer, "get_min_device_free_memory", return_value=free):
                        streamer.set_is_distributed(True, device)
                    return streamer.is_distributed

    def test_auto_mode_distributes_on_nccl_whichever_way_it_was_initialized(self):
        for backend, config in [("nccl", "cuda:nccl"),
                                ("cuda:nccl", "cuda:nccl"),
                                ("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo")]:
            with self.subTest(backend=backend):
                self.assertTrue(self.decide(backend, config, "cuda"))

    def test_an_indexed_device_is_served_by_the_backend_of_its_type(self):
        for backend, config in [("nccl", "cuda:nccl"), ("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo")]:
            with self.subTest(backend=backend):
                self.assertTrue(self.decide(backend, config, "cuda:0"))
                self.assertFalse(self.decide(backend, config, "cuda:0", cuda_free_memory=REQUIRED - 1))

    def test_torch_without_the_xpu_module_still_decides_for_cuda(self):
        # An nccl group never needs torch.xpu, which older torch does not have.
        for backend, config in [("nccl", "cuda:nccl"), ("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo")]:
            with self.subTest(backend=backend):
                self.assertTrue(self.decide(backend, config, "cuda", torch_has_xpu=False))
                self.assertFalse(self.decide(backend, config, "cuda", cuda_free_memory=REQUIRED - 1,
                                             torch_has_xpu=False))
                self.assertTrue(self.decide(backend, config, "cuda", cuda_free_memory=REQUIRED,
                                            torch_has_xpu=False))

    def test_auto_mode_does_not_distribute_on_gloo(self):
        self.assertFalse(self.decide("gloo", "cpu:gloo,cuda:gloo", "cpu"))
        # The CPU backend of a mixed group is gloo as well.
        self.assertFalse(self.decide("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo", "cpu"))

    def test_nccl_does_not_serve_a_cpu_device(self):
        # torch 2.0 lists a plain nccl group under cpu as well, as the last config shows
        for backend, config in [("nccl", "cuda:nccl"),
                                ("cuda:nccl", "cuda:nccl"),
                                ("nccl", "cpu:nccl,cuda:nccl")]:
            for enable_dist in ("auto", "1"):
                with self.subTest(config=config, enable_dist=enable_dist):
                    self.assertFalse(self.decide(backend, config, "cpu", enable_dist=enable_dist))

    def test_gloo_does_not_serve_a_cuda_device(self):
        self.assertFalse(self.decide("gloo", "cpu:gloo,cuda:gloo", "cuda", enable_dist="1"))

    def test_forcing_distributed_still_allows_gloo_on_cpu(self):
        self.assertTrue(self.decide("gloo", "cpu:gloo,cuda:gloo", "cpu", enable_dist="1"))
        self.assertTrue(self.decide("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo", "cpu", enable_dist="1"))

    def test_low_gpu_memory_disables_distributed_streaming_to_a_cuda_device(self):
        for backend, config in [("nccl", "cuda:nccl"),
                                ("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo")]:
            with self.subTest(backend=backend):
                self.assertFalse(self.decide(backend, config, "cuda", cuda_free_memory=REQUIRED - 1))
                self.assertTrue(self.decide(backend, config, "cuda", cuda_free_memory=REQUIRED))

    def test_gpu_memory_does_not_limit_streaming_to_a_cpu_device(self):
        self.assertTrue(self.decide("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo", "cpu",
                                    enable_dist="1", cuda_free_memory=0))

    def test_auto_mode_distributes_on_xccl_whichever_way_it_was_initialized(self):
        for backend, config in [("xccl", "xpu:xccl"), ("xpu:xccl,cpu:gloo", "xpu:xccl,cpu:gloo")]:
            for device in ("xpu", "xpu:1"):
                with self.subTest(config=config, device=device):
                    self.assertTrue(self.decide(backend, config, device))

    def test_xccl_does_not_serve_a_cpu_or_cuda_device(self):
        # xccl is listed under xpu only, so these devices find no backend at all. The last config
        # is hypothetical: it shows that listing xccl under other devices would not let it through.
        for backend, config in [("xccl", "xpu:xccl"), ("xccl", "cpu:xccl,cuda:xccl,xpu:xccl")]:
            for device in ("cpu", "cuda"):
                with self.subTest(config=config, device=device):
                    self.assertFalse(self.decide(backend, config, device, enable_dist="1"))

    def test_low_xpu_memory_disables_distributed_streaming_to_an_xpu_device(self):
        for backend, config in [("xccl", "xpu:xccl"), ("xpu:xccl,cpu:gloo", "xpu:xccl,cpu:gloo")]:
            with self.subTest(backend=backend):
                self.assertFalse(self.decide(backend, config, "xpu", xpu_free_memory=REQUIRED - 1))
                self.assertTrue(self.decide(backend, config, "xpu", xpu_free_memory=REQUIRED))

    def test_disabled_stays_disabled(self):
        self.assertFalse(self.decide("cuda:nccl,cpu:gloo", "cuda:nccl,cpu:gloo", "cuda", enable_dist="0"))

    def test_fallback_logs_specific_reason(self):
        cases = [
            ("cuda:nccl", "cuda:nccl", "cpu", "1", "has no backend for cpu device (cuda:nccl)"),
            ("nccl", "cpu:nccl,cuda:nccl", "cpu", "1", "backend nccl is not supported for CPU device"),
            ("gloo", "cpu:gloo,cuda:gloo", "cuda", "1", "backend gloo is not supported for cuda device"),
            ("xccl", "cpu:xccl,cuda:xccl,xpu:xccl", "cuda", "1", "backend xccl is not supported for cuda device"),
            ("gloo", "cpu:gloo,cuda:gloo", "cpu", "auto", "To allow this backend, set RUNAI_STREAMER_DIST to `1`"),
        ]
        for backend, config, device, enable_dist, expected in cases:
            with self.subTest(config=config, device=device, enable_dist=enable_dist):
                with self.assertLogs(distributed_streamer.logger, level="INFO") as logs:
                    self.assertFalse(self.decide(backend, config, device, enable_dist=enable_dist))
                self.assertTrue(any(expected in message for message in logs.output), logs.output)


if __name__ == "__main__":
    unittest.main()
