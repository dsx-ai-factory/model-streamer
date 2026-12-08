# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from runai_model_streamer.file_streamer.requests_iterator import (
    RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME,
    RunaiStreamerMemoryLimitException,
)
from runai_model_streamer.safetensors_streamer.safetensors_streamer import (
    SafetensorsStreamer,
)


class TestExcludeSliceAndDirectDst(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _save_shard(self, filename: str, tensors: dict) -> str:
        path = os.path.join(self.test_dir, filename)
        save_file(tensors, path)
        return path

    def test_exclude_tensor_names_filters_across_files_and_ignores_unknown(self):
        t_a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        t_b = torch.arange(16, dtype=torch.int32).reshape(4, 4)
        t_c = torch.arange(20, dtype=torch.uint8).reshape(5, 4)
        p1 = self._save_shard("s1.safetensors", {"a": t_a, "b": t_b})
        p2 = self._save_shard("s2.safetensors", {"c": t_c})

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1, p2],
                exclude_tensor_names={"b", "not_in_checkpoint"},
            )
            loaded = dict(streamer.get_tensors())

        self.assertEqual(set(loaded.keys()), {"a", "c"})
        self.assertTrue(torch.equal(loaded["a"], t_a))
        self.assertTrue(torch.equal(loaded["c"], t_c))

    def test_exclude_all_tensors_yields_empty(self):
        p1 = self._save_shard("only.safetensors", {"a": torch.ones(4, dtype=torch.float32)})
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1], exclude_tensor_names={"a"})
            loaded = list(streamer.get_tensors())
        self.assertEqual(loaded, [])

    def test_exclude_tensor_names_validation(self):
        p1 = self._save_shard("v.safetensors", {"a": torch.ones(4, dtype=torch.float32)})
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "str"):
                streamer.stream_files([p1], exclude_tensor_names="a")
            with self.assertRaisesRegex(ValueError, "both"):
                streamer.stream_files(
                    [p1], tensor_names={"a"}, exclude_tensor_names={"a"}
                )

    def test_tensor_slices_reads_exact_dim0_rows_and_empty_slice(self):
        table = torch.arange(80, dtype=torch.int32).reshape(10, 8)
        small = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        p1 = self._save_shard("sliced.safetensors", {"table": table, "small": small})

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1],
                tensor_slices={"table": (3, 7)},
            )
            loaded = dict(streamer.get_tensors())

        self.assertEqual(loaded["table"].shape, (4, 8))
        self.assertTrue(torch.equal(loaded["table"], table[3:7]))
        self.assertTrue(torch.equal(loaded["small"], small))

        # Empty slice [5, 5) should yield a 0-row tensor of the expected shape & dtype.
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1],
                tensor_names={"table"},
                tensor_slices={"table": (5, 5)},
            )
            loaded_empty = dict(streamer.get_tensors())

        self.assertEqual(loaded_empty["table"].shape, (0, 8))
        self.assertEqual(loaded_empty["table"].dtype, torch.int32)

    def test_tensor_slices_validation(self):
        table = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        scalar = torch.tensor(3.0, dtype=torch.float32)
        p1 = self._save_shard("bad_slice.safetensors", {"table": table, "scalar": scalar})

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError):
                streamer.stream_files([p1], tensor_slices={"table": (2, 5)})
            with self.assertRaises(ValueError):
                streamer.stream_files([p1], tensor_slices={"table": (3, 1)})
            with self.assertRaises(ValueError):
                streamer.stream_files([p1], tensor_slices={"scalar": (0, 1)})
            with self.assertRaisesRegex(ValueError, "missing_key"):
                streamer.stream_files([p1], tensor_slices={"missing_key": (0, 1)})

    def test_tensor_dsts_streams_directly_with_slices_bypassing_memory_limit(self):
        # Simulates a huge CPU-resident Engram table sharded across ranks:
        # even with RUNAI_STREAMER_MEMORY_LIMIT=1 byte, direct dst streaming succeeds
        # with zero staging ring allocation and writes straight into dst memory.
        weight = torch.arange(1024, dtype=torch.uint8).reshape(16, 64)
        scale = torch.arange(128, dtype=torch.uint8).reshape(16, 8)
        gpu_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        p1 = self._save_shard(
            "engram.safetensors",
            {"engram.weight": weight, "engram.scale": scale, "gpu.w": gpu_w},
        )

        # Shared host buffer (per_node style): rank writes into its own contiguous row slice.
        shared_w = torch.zeros_like(weight)
        shared_s = torch.zeros_like(scale)
        dst_w = shared_w[4:10]
        dst_s = shared_s[4:10]

        # 512 bytes is larger than the safetensors header (~200 bytes) but smaller than
        # engram.weight (1024 bytes), mirroring the real 40 GB limit vs 91.55 GiB Engram tensor.
        with patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "512"}):
            # Confirm normal host-ring streaming fails under a 512-byte memory limit.
            with SafetensorsStreamer() as streamer:
                with self.assertRaises(RunaiStreamerMemoryLimitException):
                    streamer.stream_files([p1], tensor_names={"engram.weight"})

            # Direct-into-dst with row slicing succeeds and writes straight into shared_w[4:10].
            with SafetensorsStreamer() as streamer:
                streamer.stream_files(
                    [p1],
                    device="cpu",
                    is_distributed=False,
                    tensor_slices={"engram.weight": (4, 10), "engram.scale": (4, 10)},
                    tensor_dsts={"engram.weight": dst_w, "engram.scale": dst_s},
                )
                loaded = dict(streamer.get_tensors())

        self.assertIs(loaded["engram.weight"], dst_w)
        self.assertIs(loaded["engram.scale"], dst_s)
        self.assertTrue(torch.equal(shared_w[4:10], weight[4:10]))
        self.assertTrue(torch.equal(shared_s[4:10], scale[4:10]))
        # Untouched rows remain zero.
        self.assertEqual(shared_w[:4].sum().item(), 0)
        self.assertEqual(shared_w[10:].sum().item(), 0)

    def test_tensor_dsts_empty_slice(self):
        weight = torch.arange(32, dtype=torch.uint8).reshape(4, 8)
        p1 = self._save_shard("empty_dst.safetensors", {"w": weight})
        dst = torch.empty((0, 8), dtype=torch.uint8)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1],
                tensor_slices={"w": (2, 2)},
                tensor_dsts={"w": dst},
            )
            loaded = dict(streamer.get_tensors())

        self.assertIs(loaded["w"], dst)
        self.assertEqual(loaded["w"].shape, (0, 8))

    def test_tensor_dsts_validation(self):
        weight = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        p1 = self._save_shard("val_dst.safetensors", {"w": weight})

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "cpu"):
                streamer.stream_files(
                    [p1], device="cuda:0", tensor_dsts={"w": torch.empty_like(weight)}
                )
            with self.assertRaisesRegex(ValueError, "is_distributed"):
                streamer.stream_files(
                    [p1], is_distributed=True, tensor_dsts={"w": torch.empty_like(weight)}
                )
            with self.assertRaisesRegex(ValueError, "contiguous"):
                streamer.stream_files(
                    [p1], tensor_dsts={"w": torch.empty(8, 4, dtype=torch.float32).t()}
                )
            with self.assertRaisesRegex(ValueError, "shape"):
                streamer.stream_files(
                    [p1], tensor_dsts={"w": torch.empty(2, 8, dtype=torch.float32)}
                )
            # Same byte size and dtype, wrong shape (transposed): rejected.
            with self.assertRaisesRegex(ValueError, "shape"):
                streamer.stream_files(
                    [p1], tensor_dsts={"w": torch.empty(8, 4, dtype=torch.float32)}
                )
            # Same byte size, different dtype: bytes would be reinterpreted, not converted.
            with self.assertRaisesRegex(ValueError, "dtype"):
                streamer.stream_files(
                    [p1], tensor_dsts={"w": torch.empty(4, 8, dtype=torch.int32)}
                )

    def test_tensor_dsts_rejects_duplicate_names_and_overlapping_buffers(self):
        w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        p1 = self._save_shard("dup1.safetensors", {"a": w, "skip": w.clone()})
        p2 = self._save_shard("dup2.safetensors", {"a": w.clone()})

        # Duplicate tensor name across files must be caught even with exclude_tensor_names.
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "more than one file"):
                streamer.stream_files(
                    [p1, p2],
                    exclude_tensor_names={"skip"},
                    tensor_dsts={"a": torch.empty_like(w)},
                )

        # Overlapping destination buffers for two different tensors must be rejected.
        p_overlap = self._save_shard("overlap.safetensors", {"a": w, "b": w.clone()})
        backing = torch.empty(6, 4, dtype=torch.float32)
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "overlap"):
                streamer.stream_files(
                    [p_overlap],
                    tensor_dsts={"a": backing[0:4], "b": backing[2:6]},
                )

    def test_stream_files_into_validation_failure_has_no_side_effects(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        good_dst = torch.empty(4, dtype=torch.uint8)
        bad_dst = torch.empty(2, dtype=torch.uint8)

        cases = [
            (
                "byte size",
                [
                    FileChunks(0, "s3://bucket/a.safetensors", [0], [4]),
                    FileChunks(1, "s3://bucket/b.safetensors", [0], [4]),
                ],
                [[good_dst], [bad_dst]],
            ),
            (
                "offset",
                [FileChunks(0, "s3://bucket/a.safetensors", [-1], [4])],
                [[good_dst]],
            ),
            (
                "appears twice",
                [
                    FileChunks(0, "s3://bucket/a.safetensors", [0], [4]),
                    FileChunks(0, "s3://bucket/b.safetensors", [0], [4]),
                ],
                [[good_dst], [torch.empty(4, dtype=torch.uint8)]],
            ),
        ]

        with FileStreamer() as fs:
            for pattern, reqs, dsts in cases:
                orig_paths = [r.path for r in reqs]
                with patch.object(fs, "handle_object_store") as mock_obj:
                    with self.assertRaisesRegex(ValueError, pattern):
                        fs.stream_files_into(reqs, dsts)
                    mock_obj.assert_not_called()
                self.assertEqual(fs._direct_dst_refs, [])
                self.assertEqual([r.path for r in reqs], orig_paths)

    def test_stream_files_into_retains_earlier_destinations_until_exit(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        p1 = os.path.join(self.test_dir, "raw1.bin")
        p2 = os.path.join(self.test_dir, "raw2.bin")
        with open(p1, "wb") as f:
            f.write(b"\x01\x02\x03\x04")
        with open(p2, "wb") as f:
            f.write(b"\x05\x06\x07\x08")

        dst1 = torch.zeros(4, dtype=torch.uint8)
        dst2 = torch.zeros(4, dtype=torch.uint8)

        with FileStreamer() as fs:
            fs.stream_files_into([FileChunks(0, p1, [0], [4])], [[dst1]])
            list(fs.get_chunks())
            fs.stream_files_into([FileChunks(1, p2, [0], [4])], [[dst2]])
            list(fs.get_chunks())
            # Both calls' destination buffers must stay retained until __exit__ (runai_end).
            self.assertEqual(len(fs._direct_dst_refs), 2)
            self.assertIs(fs._direct_dst_refs[0], dst1)
            self.assertIs(fs._direct_dst_refs[1], dst2)

        self.assertEqual(fs._direct_dst_refs, [])
        self.assertEqual(dst1.tolist(), [1, 2, 3, 4])
        self.assertEqual(dst2.tolist(), [5, 6, 7, 8])

    def test_distributed_streamer_stream_files_into_preserves_mode_on_failure(self):
        from runai_model_streamer.distributed_streamer.distributed_streamer import (
            DistributedStreamer,
        )
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        p1 = os.path.join(self.test_dir, "raw_dist.bin")
        with open(p1, "wb") as f:
            f.write(b"\x01\x02\x03\x04")
        dst = torch.zeros(4, dtype=torch.uint8)
        ring_info = (0, 2, 1024, "device")

        with DistributedStreamer() as ds:
            ds.is_distributed = True
            ds._ring_info = ring_info
            ds.file_streamer.outstanding = 1
            try:
                with self.assertRaisesRegex(ValueError, "still live"):
                    ds.stream_files_into([FileChunks(0, p1, [0], [4])], [[dst]])
                # Failed direct setup must leave the active distributed mode intact.
                self.assertTrue(ds.is_distributed)
                self.assertEqual(ds._ring_info, ring_info)
            finally:
                ds.file_streamer.outstanding = 0

            # Once idle, a successful direct call switches to plain delivery and clears ring_info.
            ds.stream_files_into([FileChunks(0, p1, [0], [4])], [[dst]])
            self.assertFalse(ds.is_distributed)
            self.assertIsNone(ds._ring_info)
            list(ds.get_chunks())

        self.assertEqual(dst.tolist(), [1, 2, 3, 4])

    def test_memory_limit_parameter_overrides_env_without_mutating_it(self):
        # Env limit is 16 bytes, smaller than BOTH the JSON header (>100 bytes)
        # and the 4 KiB tensor data. Explicit memory_limit=0 must override both
        # header reads and the tensor data read without mutating os.environ.
        big = torch.arange(1024, dtype=torch.float32)
        extra = torch.arange(8, dtype=torch.float32)
        p1 = self._save_shard(
            "mem_override.safetensors",
            {"model.layers.0.self_attn.q_proj.weight": big, "extra": extra},
        )

        with patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "16"}):
            # Without memory_limit override, even the header read fails under 16 bytes.
            with SafetensorsStreamer() as streamer:
                with self.assertRaises(RunaiStreamerMemoryLimitException):
                    streamer.stream_files([p1])

            with SafetensorsStreamer() as streamer:
                streamer.stream_files([p1], memory_limit=0)
                loaded = dict(streamer.get_tensors())
            self.assertEqual(os.environ[RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME], "16")

        self.assertTrue(torch.equal(loaded["model.layers.0.self_attn.q_proj.weight"], big))
        self.assertTrue(torch.equal(loaded["extra"], extra))

    def test_tensor_dsts_contiguous_singleton_with_non_unit_stride(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        # Contiguous singleton views like torch.empty(2, dtype=torch.float32)[::2]
        # have stride (2,), which reshape(-1) preserves and view(torch.uint8) rejects.
        a = torch.tensor([3.25], dtype=torch.float32)
        b = torch.tensor([-7.5], dtype=torch.float32)
        p1 = self._save_shard("singleton.safetensors", {"a": a, "b": b})

        backing = torch.full((2,), -1.0, dtype=torch.float32)
        dst_a = backing[::2]
        self.assertTrue(dst_a.is_contiguous())
        self.assertEqual(dst_a.stride(), (2,))
        orig_ptr_a = dst_a.data_ptr()

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1], tensor_dsts={"a": dst_a})
            loaded = dict(streamer.get_tensors())

        self.assertIs(loaded["a"], dst_a)
        self.assertEqual(loaded["a"].data_ptr(), orig_ptr_a)
        self.assertTrue(torch.equal(dst_a, a))
        self.assertEqual(backing[0].item(), 3.25)
        self.assertEqual(backing[1].item(), -1.0)

        # Also verify non-zero storage offset and FileStreamer.stream_files_into byte view.
        dst_b = backing[1::2]
        self.assertTrue(dst_b.is_contiguous())
        self.assertEqual(dst_b.stride(), (2,))
        orig_ptr_b = dst_b.data_ptr()

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1], tensor_dsts={"b": dst_b})
            loaded_b = dict(streamer.get_tensors())

        self.assertIs(loaded_b["b"], dst_b)
        self.assertEqual(loaded_b["b"].data_ptr(), orig_ptr_b)
        self.assertTrue(torch.equal(dst_b, b))
        self.assertEqual(backing.tolist(), [3.25, -7.5])

        raw_path = os.path.join(self.test_dir, "singleton_raw.bin")
        expected_raw = torch.tensor([42.5], dtype=torch.float32)
        with open(raw_path, "wb") as f:
            f.write(expected_raw.view(torch.uint8).numpy().tobytes())
        raw_backing = torch.zeros(2, dtype=torch.float32)
        raw_dst = raw_backing[::2]
        with FileStreamer() as fs:
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[raw_dst]])
            chunks = list(fs.get_chunks())
        self.assertEqual(len(chunks), 1)
        _, _, byte_view = chunks[0]
        self.assertEqual(byte_view.dtype, torch.uint8)
        self.assertEqual(byte_view.shape, (1, 4))
        self.assertEqual(byte_view.data_ptr(), raw_dst.data_ptr())
        self.assertEqual(raw_dst.item(), 42.5)
        self.assertEqual(raw_backing[1].item(), 0.0)

    def test_rejected_second_stream_files_preserves_active_load(self):
        keep = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        skip = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        other = torch.arange(4, dtype=torch.float32)
        p1 = self._save_shard("active1.safetensors", {"keep": keep, "skip": skip})
        p2 = self._save_shard("active2.safetensors", {"other": other})

        dst_keep = torch.zeros_like(keep)
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1],
                exclude_tensor_names={"skip"},
                tensor_dsts={"keep": dst_keep},
            )
            self.assertEqual(streamer.excluded_tensor_names, {"skip"})

            # Active load has not been consumed yet; a second call must fail
            # without clobbering metadata, _direct_dsts, or excluded_tensor_names.
            with self.assertRaisesRegex(ValueError, "still live"):
                streamer.stream_files([p2], device="cpu")

            self.assertEqual(streamer.excluded_tensor_names, {"skip"})
            self.assertIs(streamer._direct_dsts[(0, 0)], dst_keep)

            loaded = dict(streamer.get_tensors())
            self.assertEqual(set(loaded.keys()), {"keep"})
            self.assertIs(loaded["keep"], dst_keep)
            self.assertTrue(torch.equal(dst_keep, keep))

            # A post-header validation failure must also leave prior state intact.
            with self.assertRaisesRegex(ValueError, "tensor_slices keys not found"):
                streamer.stream_files([p2], tensor_slices={"missing": (0, 1)})
            self.assertEqual(streamer.excluded_tensor_names, {"skip"})
            self.assertIs(streamer._direct_dsts[(0, 0)], dst_keep)

            # Once the active load is consumed, a subsequent valid call resets state normally.
            streamer.stream_files([p2], device="cpu")
            self.assertEqual(streamer.excluded_tensor_names, set())
            self.assertEqual(streamer._direct_dsts, {})
            loaded2 = dict(streamer.get_tensors())
            self.assertTrue(torch.equal(loaded2["other"], other))

            # Active distributed load must also keep is_distributed and _ring_info intact.
            ring_info = (0, 2, 1024, "CUDA")
            streamer.file_streamer.is_distributed = True
            streamer.file_streamer._ring_info = ring_info
            streamer.file_streamer.file_streamer.outstanding = 1
            try:
                with self.assertRaisesRegex(ValueError, "still live"):
                    streamer.stream_files([p1], device="cpu")
                self.assertTrue(streamer.file_streamer.is_distributed)
                self.assertEqual(streamer.file_streamer._ring_info, ring_info)
            finally:
                streamer.file_streamer.file_streamer.outstanding = 0
                streamer.file_streamer.is_distributed = False
                streamer.file_streamer._ring_info = None

    def test_safetensors_streamer_exit_clears_direct_dsts_after_teardown(self):
        import gc
        import weakref

        w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        p1 = self._save_shard("exit_clear.safetensors", {"w": w})

        dst = torch.zeros_like(w)
        dst_ref = weakref.ref(dst)
        streamer = SafetensorsStreamer()
        with streamer:
            streamer.stream_files([p1], tensor_dsts={"w": dst})
            self.assertIn((0, 0), streamer._direct_dsts)
            yielded = []
            for name, tensor in streamer.get_tensors():
                # _direct_dsts stays populated throughout get_tensors()
                self.assertIn((0, 0), streamer._direct_dsts)
                yielded.append((name, tensor))
            self.assertEqual(len(yielded), 1)
            self.assertIs(yielded[0][1], dst)
            self.assertTrue(torch.equal(dst, w))

        # After __exit__ completes, _direct_dsts no longer retains caller tensors.
        self.assertEqual(streamer._direct_dsts, {})
        self.assertEqual(streamer.file_streamer.file_streamer._direct_dst_refs, [])
        del dst, yielded, tensor
        gc.collect()
        self.assertIsNone(dst_ref())

    def test_file_streamer_helper_tensors_stay_on_cpu_under_non_cpu_default_device(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        raw_path = os.path.join(self.test_dir, "zero_helper.bin")
        with open(raw_path, "wb") as f:
            f.write(b"\x01\x02\x03\x04")

        with torch.device("meta"):
            fs = FileStreamer()
            self.assertEqual(fs._zero_sentinel.device.type, "cpu")
            with fs:
                zero_dst = torch.empty(0, dtype=torch.uint8, device="cpu")
                fs.stream_files_into([FileChunks(0, raw_path, [0], [0])], [[zero_dst]])
                chunks = list(fs.get_chunks())

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][2].device.type, "cpu")
        self.assertEqual(chunks[0][2].numel(), 0)

    def test_file_streamer_stream_files_into_overlap_adjacent_and_zero_byte_ranges(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        raw1 = os.path.join(self.test_dir, "ov1.bin")
        raw2 = os.path.join(self.test_dir, "ov2.bin")
        with open(raw1, "wb") as f:
            f.write(bytes(range(16)))
        with open(raw2, "wb") as f:
            f.write(bytes(range(16, 32)))

        backing = torch.zeros(16, dtype=torch.uint8)
        with FileStreamer() as fs:
            # Overlapping ranges within one file must fail before side effects.
            with patch.object(fs, "handle_object_store") as mock_obj:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    fs.stream_files_into(
                        [FileChunks(0, raw1, [0, 4], [6, 6])],
                        [[backing[0:6], backing[4:10]]],
                    )
                mock_obj.assert_not_called()
            self.assertEqual(fs._direct_dst_refs, [])

            # Overlapping ranges across two files must also fail before side effects.
            with patch.object(fs, "handle_object_store") as mock_obj:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    fs.stream_files_into(
                        [
                            FileChunks(0, raw1, [0], [6]),
                            FileChunks(1, raw2, [0], [6]),
                        ],
                        [[backing[0:6]], [backing[5:11]]],
                    )
                mock_obj.assert_not_called()
            self.assertEqual(fs._direct_dst_refs, [])

            # Adjacent positive ranges + zero-byte ranges sharing addresses must succeed.
            backing.zero_()
            fs.stream_files_into(
                [
                    FileChunks(0, raw1, [0, 4, 8], [4, 0, 4]),
                    FileChunks(1, raw2, [0, 4], [0, 4]),
                ],
                [
                    [backing[0:4], backing[0:0], backing[4:8]],
                    [backing[0:0], backing[8:12]],
                ],
            )
            list(fs.get_chunks())

        self.assertEqual(backing[0:4].tolist(), [0, 1, 2, 3])
        self.assertEqual(backing[4:8].tolist(), [8, 9, 10, 11])
        self.assertEqual(backing[8:12].tolist(), [20, 21, 22, 23])

    def test_direct_dst_rejects_conj_and_neg_views_allows_complex64(self):
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks

        c = torch.complex(
            torch.tensor([1.5, -2.25], dtype=torch.float32),
            torch.tensor([3.0, 4.5], dtype=torch.float32),
        )
        f = torch.tensor([1.0, 2.0], dtype=torch.float32)
        p1 = self._save_shard("complex_and_float.safetensors", {"c": c, "f": f})

        # Ordinary contiguous complex64 works end-to-end.
        dst_c = torch.zeros(2, dtype=torch.complex64)
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1], tensor_dsts={"c": dst_c})
            loaded = dict(streamer.get_tensors())
        self.assertIs(loaded["c"], dst_c)
        self.assertTrue(torch.equal(dst_c, c))

        # Conjugate and negative views must be rejected with ValueError at both layers.
        conj_dst = torch.zeros(2, dtype=torch.complex64).conj()
        conj_singleton = torch.zeros(2, dtype=torch.complex64).conj()[::2]
        neg_dst = torch.zeros(2, dtype=torch.float32)._neg_view()
        self.assertTrue(conj_dst.is_contiguous() and conj_dst.is_conj())
        self.assertTrue(conj_singleton.is_contiguous() and conj_singleton.is_conj())
        self.assertTrue(neg_dst.is_contiguous() and neg_dst.is_neg())

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "conjugate or negative"):
                streamer.stream_files([p1], tensor_dsts={"c": conj_dst})
            with self.assertRaisesRegex(ValueError, "conjugate or negative"):
                streamer.stream_files([p1], tensor_dsts={"f": neg_dst})

        raw_path = os.path.join(self.test_dir, "complex_raw.bin")
        with open(raw_path, "wb") as fp:
            fp.write(c.view(torch.uint8).numpy().tobytes())

        with FileStreamer() as fs:
            for bad_dst, nbytes in [
                (conj_dst, conj_dst.nbytes),
                (conj_singleton, conj_singleton.nbytes),
                (neg_dst, neg_dst.nbytes),
            ]:
                with self.assertRaisesRegex(ValueError, "conjugate or negative"):
                    fs.stream_files_into([FileChunks(0, raw_path, [0], [nbytes])], [[bad_dst]])

            # Ordinary contiguous complex64 succeeds directly in FileStreamer too.
            dst_raw_c = torch.zeros(2, dtype=torch.complex64)
            fs.stream_files_into([FileChunks(0, raw_path, [0], [16])], [[dst_raw_c]])
            list(fs.get_chunks())
            self.assertTrue(torch.equal(dst_raw_c, c))

    def test_stream_files_into_reuse_guard_after_unknown_error_vs_storage_error_and_clean_drain(self):
        import runai_model_streamer.file_streamer.file_streamer as fs_mod
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks
        from runai_model_streamer.libstreamer.libstreamer import (
            FILE_ACCESS_ERROR_CODE,
            SUCCESS_ERROR_CODE,
            UNKNOWN_ERROR_CODE,
        )

        raw_path = os.path.join(self.test_dir, "reuse_guard.bin")
        with open(raw_path, "wb") as f:
            f.write(b"\x01\x02\x03\x04\x05\x06\x07\x08")

        dst = torch.zeros(4, dtype=torch.uint8)
        dst2 = torch.zeros(4, dtype=torch.uint8)

        # 1. Clean drain (early break) preserves reuse in the same context.
        with FileStreamer() as fs:
            fs.stream_files_into([FileChunks(0, raw_path, [0, 4], [4, 4])], [[dst, dst2]])
            gen = fs.get_chunks()
            next(gen)
            gen.close()
            self.assertEqual(fs.live_requests, {})
            self.assertEqual(fs.outstanding, 0)

            dst.zero_()
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            list(fs.get_chunks())
            self.assertEqual(dst.tolist(), [1, 2, 3, 4])

            # 2. Recoverable storage error preserves reuse in the same context.
            real_response = fs_mod.runai_response
            def fake_storage_error(streamer):
                res = real_response(streamer)
                if res is None:
                    return None
                _, sub_id, fi, ri, done = res
                return (FILE_ACCESS_ERROR_CODE, sub_id, fi, ri, done)

            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            with patch.object(fs_mod, "runai_response", side_effect=fake_storage_error):
                with self.assertRaises(ValueError):
                    list(fs.get_chunks())

            dst.zero_()
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            list(fs.get_chunks())
            self.assertEqual(dst.tolist(), [1, 2, 3, 4])

        # 3. UnknownError in get_chunks() blocks reuse until __exit__ returns.
        fs = FileStreamer()
        with fs:
            real_response = fs_mod.runai_response
            def fake_unknown_error(streamer):
                res = real_response(streamer)
                if res is None:
                    return None
                _, sub_id, fi, ri, done = res
                return (UNKNOWN_ERROR_CODE, sub_id, fi, ri, done)

            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            with patch.object(fs_mod, "runai_response", side_effect=fake_unknown_error):
                with self.assertRaises(ValueError):
                    list(fs.get_chunks())

            # Drain cleared live_requests/outstanding, yet destinations stay unavailable.
            self.assertEqual(fs.live_requests, {})
            self.assertEqual(fs.outstanding, 0)
            with self.assertRaisesRegex(ValueError, "UnknownError"):
                fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])

        # After __exit__ (runai_end), re-entering the streamer allows reuse again.
        with fs:
            dst.zero_()
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            list(fs.get_chunks())
            self.assertEqual(dst.tolist(), [1, 2, 3, 4])

        # 4. UnknownError observed during drain_live_submissions() also blocks reuse.
        with FileStreamer() as fs:
            real_response = fs_mod.runai_response
            call_count = 0
            def first_ok_then_unknown(streamer):
                nonlocal call_count
                res = real_response(streamer)
                if res is None:
                    return None
                call_count += 1
                _, sub_id, fi, ri, done = res
                code = SUCCESS_ERROR_CODE if call_count == 1 else UNKNOWN_ERROR_CODE
                return (code, sub_id, fi, ri, done)

            fs.stream_files_into([FileChunks(0, raw_path, [0, 4], [4, 4])], [[dst, dst2]])
            with patch.object(fs_mod, "runai_response", side_effect=first_ok_then_unknown):
                gen = fs.get_chunks()
                next(gen)
                gen.close()  # triggers drain_live_submissions() which sees UNKNOWN_ERROR_CODE

            self.assertEqual(fs.live_requests, {})
            self.assertEqual(fs.outstanding, 0)
            with self.assertRaisesRegex(ValueError, "UnknownError"):
                fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])

    def test_stream_files_into_submission_errors_preserve_value_error_and_unknown_guard(self):
        import runai_model_streamer.file_streamer.file_streamer as fs_mod
        import runai_model_streamer.libstreamer.libstreamer as lib_mod
        from runai_model_streamer.file_streamer.file_streamer import FileStreamer
        from runai_model_streamer.file_streamer.requests_iterator import FileChunks
        from runai_model_streamer.libstreamer.libstreamer import (
            FILE_ACCESS_ERROR_CODE,
            UNKNOWN_ERROR_CODE,
            runai_response_str,
        )

        raw_path = os.path.join(self.test_dir, "submit_err.bin")
        with open(raw_path, "wb") as f:
            f.write(b"\x01\x02\x03\x04")

        dst = torch.zeros(4, dtype=torch.uint8)

        # 1. Real runai_request returning FileAccessError must re-raise ValueError
        #    (not TypeError from bytes-in-str) and keep destination reusable.
        with FileStreamer() as fs:
            with patch.object(lib_mod.dll, "fn_runai_request", return_value=FILE_ACCESS_ERROR_CODE):
                with self.assertRaises(ValueError) as ctx:
                    fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            self.assertEqual(getattr(ctx.exception, "error_code", None), FILE_ACCESS_ERROR_CODE)
            self.assertFalse(fs._unknown_error)

            # Subsequent direct call in the same context still succeeds.
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            list(fs.get_chunks())
            self.assertEqual(dst.tolist(), [1, 2, 3, 4])

        # 2. Real runai_request returning UnknownError must re-raise ValueError
        #    and trip the reuse guard until __exit__ returns.
        fs = FileStreamer()
        with fs:
            with patch.object(lib_mod.dll, "fn_runai_request", return_value=UNKNOWN_ERROR_CODE):
                with self.assertRaises(ValueError) as ctx:
                    fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            self.assertEqual(getattr(ctx.exception, "error_code", None), UNKNOWN_ERROR_CODE)
            self.assertTrue(fs._unknown_error)
            with self.assertRaisesRegex(ValueError, "UnknownError"):
                fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])

        # After __exit__, reuse is allowed again.
        with fs:
            dst.zero_()
            fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            list(fs.get_chunks())
            self.assertEqual(dst.tolist(), [1, 2, 3, 4])

        # 3. Fallback when a mocked runai_request raises ValueError without error_code
        #    must decode runai_response_str bytes without raising TypeError.
        with FileStreamer() as fs:
            with patch.object(fs_mod, "runai_request", side_effect=ValueError("bad parameter")):
                with self.assertRaisesRegex(ValueError, "bad parameter"):
                    fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            self.assertFalse(fs._unknown_error)

            msg = f"Could not send runai_request to libstreamer due to: {runai_response_str(UNKNOWN_ERROR_CODE)}"
            with patch.object(fs_mod, "runai_request", side_effect=ValueError(msg)):
                with self.assertRaises(ValueError):
                    fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])
            self.assertTrue(fs._unknown_error)
            with self.assertRaisesRegex(ValueError, "UnknownError"):
                fs.stream_files_into([FileChunks(0, raw_path, [0], [4])], [[dst]])

    def test_slice_dim0_packed_1d_and_2d_f4(self):
        if not hasattr(torch, "float4_e2m1fn_x2"):
            self.skipTest("PyTorch build does not support float4_e2m1fn_x2")

        from runai_model_streamer.safetensors_streamer.safetensors_pytorch import (
            SafetensorMetadata,
        )

        meta_1d = SafetensorMetadata(
            "w1d",
            {"dtype": "F4", "shape": [8], "data_offsets": [100, 104]},
        )
        sliced, rel_offset, byte_size = meta_1d.slice_dim0(2, 6)
        self.assertEqual(sliced.shape, [4])
        self.assertEqual(sliced.get_storage_shape(), [2])
        self.assertEqual(rel_offset, 101)
        self.assertEqual(byte_size, 2)

        empty_sliced, empty_offset, empty_bytes = meta_1d.slice_dim0(2, 2)
        self.assertEqual(empty_sliced.shape, [0])
        self.assertEqual(empty_sliced.get_storage_shape(), [0])
        self.assertEqual(empty_offset, 101)
        self.assertEqual(empty_bytes, 0)

        for start, end in [(1, 3), (0, 3), (1, 4), (1, 5)]:
            with self.assertRaisesRegex(ValueError, "multiples of 2"):
                meta_1d.slice_dim0(start, end)

        meta_2d = SafetensorMetadata(
            "w2d",
            {"dtype": "F4", "shape": [4, 8], "data_offsets": [100, 116]},
        )
        sliced_2d, rel_offset_2d, byte_size_2d = meta_2d.slice_dim0(1, 3)
        self.assertEqual(sliced_2d.shape, [2, 8])
        self.assertEqual(sliced_2d.get_storage_shape(), [2, 4])
        self.assertEqual(rel_offset_2d, 104)
        self.assertEqual(byte_size_2d, 8)

        # End-to-end streaming of a packed 1-D F4 shard with aligned slice + tensor_dsts.
        import json
        import struct

        f4_path = os.path.join(self.test_dir, "packed_1d_f4.safetensors")
        raw_payload = bytes([0x12, 0x34, 0x56, 0x78])
        header = json.dumps(
            {"w": {"dtype": "F4", "shape": [8], "data_offsets": [0, 4]}}
        ).encode("utf-8")
        with open(f4_path, "wb") as fp:
            fp.write(struct.pack("<Q", len(header)))
            fp.write(header)
            fp.write(raw_payload)

        dst_f4 = torch.empty(2, dtype=torch.float4_e2m1fn_x2)
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [f4_path],
                tensor_slices={"w": (2, 6)},
                tensor_dsts={"w": dst_f4},
            )
            loaded = dict(streamer.get_tensors())
        self.assertIs(loaded["w"], dst_f4)
        self.assertEqual(dst_f4.view(torch.uint8).tolist(), [0x34, 0x56])


if __name__ == "__main__":
    unittest.main()
