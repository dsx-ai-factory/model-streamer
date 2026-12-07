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


if __name__ == "__main__":
    unittest.main()
