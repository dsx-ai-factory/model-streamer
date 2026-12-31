# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import unittest
import torch
import os
import struct
import json
import tempfile
import shutil
import humanize
from unittest.mock import patch
from safetensors import safe_open
from safetensors.torch import save_file
from runai_model_streamer.safetensors_streamer.safetensors_streamer import (
    SafetensorsStreamer,
    TensorsSelection,
)
from runai_model_streamer.file_streamer.requests_iterator import (
    RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME,
    RUNAI_STREAMER_RING_BUFFERS_ENV_VAR_NAME,
    RUNAI_STREAMER_MAX_PADS_PER_BUFFER_ENV_VAR_NAME,
    RunaiStreamerMemoryLimitException,
)
from runai_model_streamer.safetensors_streamer import safetensors_pytorch

# Constants for binary generation
HEADER_SIZE_FORMAT = "<Q"  # Little-endian unsigned long long (8 bytes)

class TestSafetensorsStreamer(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for generating corrupted files
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        # Cleanup after tests
        shutil.rmtree(self.test_dir)

    def create_corrupted_safetensors(self, filename, header_len_val, header_content, tensor_data=b""):
        """
        Helper to craft raw safetensors files byte-by-byte.
        
        Args:
            header_len_val: The integer value to put in the first 8 bytes.
            header_content: String or bytes to put in the header body.
            tensor_data: Bytes to append after the header.
        """
        filepath = os.path.join(self.test_dir, filename)
        
        # Ensure header content is bytes
        if isinstance(header_content, str):
            header_content = header_content.encode('utf-8')
            
        with open(filepath, "wb") as f:
            # 1. Write the 8-byte length
            f.write(struct.pack(HEADER_SIZE_FORMAT, header_len_val))
            
            # 2. Write the JSON (or garbage) header
            f.write(header_content)
            
            # 3. Write the tensor data
            f.write(tensor_data)
        
        return filepath

    def ring_records(self, logs):
        # " ring " and not "CPU ring": the line names the memory the slots are made of, so a device
        # ring says CUDA. Matching the host spelling would quietly stop finding the device one.
        return [r for r in logs.records if " ring" in r.getMessage()]

    def test_ring_info_carries_the_memory_the_slots_are_made_of(self):
        """The label is read from the ring, not assumed. A host ring must say so itself, or the line
        below is just a constant that happens to be right."""
        from runai_model_streamer.distributed_streamer import DistributedStreamer
        from runai_model_streamer.file_streamer import FileChunks

        file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")
        requests = [FileChunks.contiguous(0, file_path, 0, [os.path.getsize(file_path)])]

        with DistributedStreamer() as streamer:
            streamer.stream_files(requests, None, "cpu", False)
            for _chunk in streamer.get_chunks():
                pass
            rank, num_buffers, buffer_size, label = streamer.ring_info()
        self.assertEqual(label, "CPU")

    def test_the_ring_line_names_the_label_rather_than_a_literal(self):
        """It used to print the word "CPU" whatever the slots were, so a device ring reported itself
        as a host ring - and that line is the only thing a user sees about the ring. Fed a CUDA
        label, the line must say CUDA; a real device ring is covered on a GPU in
        test_device_routing."""
        from runai_model_streamer.distributed_streamer import DistributedStreamer

        with patch.object(DistributedStreamer, "ring_info",
                          return_value=(0, 2, 1 << 20, "CUDA")):
            with self.assertLogs("runai_model_streamer", level="INFO") as logs:
                with SafetensorsStreamer() as run_sf:
                    run_sf.total_size = 1 << 21
                    run_sf.files_to_tensors_metadata = {"a": []}
                    run_sf._log_ring()

        records = self.ring_records(logs)
        self.assertEqual(len(records), 1, [r.getMessage() for r in records])
        self.assertIn("CUDA ring", records[0].getMessage())
        self.assertNotIn("CPU ring", records[0].getMessage())

    def test_the_ring_is_reported_once_per_load_with_the_rank(self):
        """One INFO line per load, carrying the rank.

        Both halves matter. ONCE: stream_files runs three times per load - twice for the safetensors
        metadata - so reporting where the ring is BUILT gives three lines, two of them describing an
        8 byte read. WITH THE RANK: every rank builds its own ring, so without it a distributed load
        emits N indistinguishable copies, which is why the line lives at the session boundary rather
        than inside FilesRequestsIteratorWithBuffer.
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")

        with self.assertLogs("runai_model_streamer", level="INFO") as logs:
            with SafetensorsStreamer() as run_sf:
                run_sf.stream_file(file_path, None, "cpu")
                for _name, _tensor in run_sf.get_tensors():
                    pass

        records = self.ring_records(logs)
        self.assertEqual(len(records), 1, f"expected one ring line, got {[r.getMessage() for r in records]}")
        self.assertIn("Rank 0", records[0].getMessage())

        # ...and it describes the MODEL read, not one of the metadata reads: the payload it reports is
        # the file's tensor bytes. Asserting the size rather than the absence of a metadata-sized string
        # on purpose - `assertNotIn("8 Bytes", ...)` looks like it says that but is a substring of
        # "198 Bytes", so it fails on any fixture whose size happens to end in 8.
        with safe_open(file_path, framework="pt", device="cpu") as f:
            total = sum(f.get_tensor(name).nbytes for name in f.keys())
        self.assertIn(humanize.naturalsize(total, binary=True), records[0].getMessage())

        # the per-request line still exists for debugging - it is just below INFO now, so raising the
        # level brings back one line per stream_files (the two metadata reads plus the model read)
        with self.assertLogs("runai_model_streamer", level="DEBUG") as logs:
            with SafetensorsStreamer() as run_sf:
                run_sf.stream_file(file_path, None, "cpu")
                for _name, _tensor in run_sf.get_tensors():
                    pass
        self.assertGreater(len(self.ring_records(logs)), 1)

    def test_ring_info_is_none_before_streaming(self):
        # a rank whose share is empty never builds an iterator, and list_files-only use never does
        # either; the reporter must treat that as normal rather than raising
        from runai_model_streamer.distributed_streamer import DistributedStreamer

        with DistributedStreamer() as streamer:
            self.assertIsNone(streamer.ring_info())

    def test_ring_info_is_none_for_a_rank_whose_partition_is_empty(self):
        """A rank that read no model data must report no ring - not the metadata read's ring.

        The FileStreamer is shared with the safetensors metadata reads, so requests_iterator is ALWAYS
        set by the time the model read starts. A rank whose share of the partition is empty returns from
        _distributedStreamer.stream_files before calling it again, so reading the iterator on demand
        answers with the 8 byte metadata ring - which printed against the model's byte total looks
        exactly like a ring clamped to a single buffer, the failure this report exists to expose.
        """
        from unittest.mock import patch
        from runai_model_streamer.distributed_streamer import DistributedStreamer
        from runai_model_streamer.file_streamer import FileChunks

        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")
        requests = [FileChunks.contiguous(0, file_path, 0, [os.path.getsize(file_path)])]

        with DistributedStreamer() as streamer:
            # A real read first, standing in for the metadata reads: it leaves an iterator behind.
            streamer.stream_files(requests, None, "cpu", False)
            for _chunk in streamer.get_chunks():
                pass
            self.assertIsNotNone(streamer.ring_info())

            # Now the model read on the empty rank. Both patches reproduce distributed_streamer.py
            # exactly: is_distributed True (the fallback checks need a real process group otherwise),
            # and the empty-partition early return, which sets reading_from_storage False and
            # returns without touching the FileStreamer.
            def empty_partition(*_args, **_kwargs):
                streamer.distributed_streamer.reading_from_storage = False

            with patch.object(
                streamer, "set_is_distributed",
                side_effect=lambda *_a: setattr(streamer, "is_distributed", True),
            ), patch.object(
                streamer.distributed_streamer, "create_group"
            ), patch.object(
                streamer.distributed_streamer, "stream_files", side_effect=empty_partition
            ):
                streamer.stream_files(requests, None, "cpu", True)

            self.assertIsNone(streamer.ring_info())

    def test_valid_file(self):
        # Assuming test_files exists relative to the script location
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")

        our = {}
        with SafetensorsStreamer() as run_sf:
            run_sf.stream_file(file_path, None, "cpu")
            for name, tensor in run_sf.get_tensors():
                our[name] = tensor

        their = {}
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                their[name] = f.get_tensor(name)

        self.assertEqual(len(our), len(their))
        for name, our_tensor in our.items():
            self.assertTrue(our_tensor.is_contiguous())
            self.assertEqual(our_tensor.dtype, their[name].dtype)
            self.assertEqual(our_tensor.shape, their[name].shape)
            self.assertTrue(torch.all(our_tensor.eq(their[name])))

    # -------------------------------------------------------------------------
    # CORRUPTION TESTS
    # -------------------------------------------------------------------------

    def test_header_too_large(self):
        """Test the '18 Exabyte' crash scenario (MAX_HEADER_SIZE check)."""
        # Create a file claiming its header is 101 MB (just over the 100MB limit)
        huge_size = (100 * 1024 * 1024) + 1
        path = self.create_corrupted_safetensors("too_large.st", huge_size, b"{}")

        # 1. Validate our Streamer
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "exceeds limit"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        # Should raise an exception because the header length is suspiciously large 
        # or the file is smaller than claimed header.
        with self.assertRaises(Exception, msg="HF safetensors should raise on oversized header"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_invalid_json(self):
        """Test catching broken JSON syntax."""
        # A header that cuts off before closing brace
        bad_json = '{"test": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]' 
        path = self.create_corrupted_safetensors("bad_json.st", len(bad_json), bad_json)

        # 1. Validate our Streamer
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "not valid JSON"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        with self.assertRaises(Exception, msg="HF safetensors should raise on invalid JSON"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_payload_inconsistency_shape_mismatch(self):
        """
        Test logic where Shape * Dtype size != Offset Length.
        This prevents reading garbage data or segfaults.
        """
        # Tensor claims to be F32 (4 bytes) * 10 elements = 40 bytes.
        # But offsets only reserve 4 bytes [0, 4].
        header_dict = {
            "test_tensor": {
                "dtype": "F32",
                "shape": [10],
                "data_offsets": [0, 4] 
            }
        }
        json_str = json.dumps(header_dict)
        # Provide 4 bytes of dummy data
        path = self.create_corrupted_safetensors("mismatch.st", len(json_str), json_str, b"\x00"*4)

        # 1. Validate our Streamer
        with SafetensorsStreamer() as streamer:
            # Expect the payload consistency check to fire
            with self.assertRaisesRegex(ValueError, "Shape claims 40 bytes.*but offsets reserve 4"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        # HF safetensors validates that (end - start) matches the byte size of shape * dtype
        with self.assertRaises(Exception, msg="HF safetensors should raise on shape/offset mismatch"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_overlapping_tensors(self):
        """Test logic ensuring tensors do not overlap in memory."""
        # Tensor A: [0, 10]
        # Tensor B: [5, 15] (Starts inside A)
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [5, 15]}
        }
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors("overlap.st", len(json_str), json_str, b"\x00"*20)

        # 1. Validate our Streamer
        with SafetensorsStreamer() as streamer:
            # Note: Dictionary ordering in python < 3.7 might make A or B come first.
            # Our code sorts by offset, so A (start=0) comes before B (start=5).
            # The error should trigger when checking B.
            with self.assertRaisesRegex(ValueError, "overlaps with next tensor"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        # The safetensors spec strictly forbids overlapping tensors.
        with self.assertRaises(Exception, msg="HF safetensors should raise on overlapping tensors"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_unknown_dtype(self):
        """Test handling of unsupported data types."""
        header_dict = {
            "test_tensor": {
                "dtype": "ALIEN_TYPE_128",
                "shape": [1],
                "data_offsets": [0, 4]
            }
        }
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors("bad_dtype.st", len(json_str), json_str, b"\x00"*4)

        # 1. Validate our Streamer
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "Unsupported dtype.*ALIEN_TYPE_128"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        with self.assertRaises(Exception, msg="HF safetensors should raise on unknown dtype"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_truncated_file_header(self):
        """Test a file that ends inside the header."""
        # Claim header is 100 bytes, but file only has 10 bytes total
        path = self.create_corrupted_safetensors("truncated.st", 100, b"short")
        
        # 1. Validate our Streamer
        # Depending on implementation, this might raise JSON error or Truncated error.
        # But it MUST raise something.
        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        with self.assertRaises(Exception, msg="HF safetensors should raise on truncated header"):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_truncated_tensor_data(self):
        """File physically shorter than the header declares - caught eagerly at stream_file()
        time. Local filesystem only; object storage isn't checked (see issue #197)."""
        # Header claims 100 bytes of data (U8 x 100)
        header_dict = {
            "test_tensor": {
                "dtype": "U8",
                "shape": [100],
                "data_offsets": [0, 100]
            }
        }
        json_str = json.dumps(header_dict)

        # We only provide 10 bytes of actual data instead of 100
        truncated_data = b"\x00" * 10
        path = self.create_corrupted_safetensors("truncated_body.st", len(json_str), json_str, truncated_data)

        # 1. Validate our Streamer rejects this before any tensor is actually read.
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "truncated"):
                streamer.stream_file(path, None, "cpu")

        # 2. Validate HF safetensors library behavior
        # HF safetensors validates file size against header claims on open/mmap.
        with self.assertRaises(Exception, msg="HF safetensors should raise on truncated data"):
            with safe_open(path, framework="pt", device="cpu") as f:
                # If it doesn't fail on open, try to access data
                for k in f.keys():
                    f.get_tensor(k)

    def test_file_longer_than_header_declares_raises(self):
        """Local filesystem only (see issue #197 for object storage). Extra trailing bytes the
        header never accounted for - every declared tensor still reads fine, but the file no
        longer matches its own header."""
        header_dict = {
            "test_tensor": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
        }
        json_str = json.dumps(header_dict)
        # Header declares exactly 10 bytes of data; write 25 - 15 bytes of unexplained trailing
        # garbage past what the header says the file should contain.
        bloated_data = b"\x00" * 25
        path = self.create_corrupted_safetensors("bloated.st", len(json_str), json_str, bloated_data)

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "extra"):
                streamer.stream_file(path, None, "cpu")

    def test_gap_before_the_first_tensor_raises(self):
        """The pairwise gap/overlap check only compares CONSECUTIVE tensors - it can't catch the
        first one starting away from offset 0. Undetected, this is silent wrong data, not a
        crash: offset 5 with 10 physical bytes would just read past the true end and return
        garbage."""
        header_dict = {
            "test_tensor": {"dtype": "U8", "shape": [10], "data_offsets": [5, 15]},
        }
        json_str = json.dumps(header_dict)
        # 15 bytes total, matching the declared end - the length check alone would pass, so
        # only the offset check can catch this.
        data = b"\x00" * 15
        path = self.create_corrupted_safetensors("leading_gap.st", len(json_str), json_str, data)

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "start"):
                streamer.stream_file(path, None, "cpu")

    # _validate_physical_length is a pure comparison. _get_actual_file_size does the I/O -
    # local filesystem only, see issue #197 for object storage.

    def test_validate_physical_length_matches_succeeds(self):
        safetensors_pytorch._validate_physical_length("any/path", 100, 100)

    def test_validate_physical_length_too_short_raises(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            safetensors_pytorch._validate_physical_length("any/path", 100, 90)

    def test_validate_physical_length_too_long_raises(self):
        with self.assertRaisesRegex(ValueError, "extra"):
            safetensors_pytorch._validate_physical_length("any/path", 100, 110)

    def test_validate_physical_length_unknown_actual_bytes_skips(self):
        # actual_bytes=None means "couldn't be determined" (see _get_actual_file_size) - nothing
        # to compare against, so this must not raise.
        safetensors_pytorch._validate_physical_length("any/path", 100, None)

    def test_get_actual_file_size_local_path(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")
        size = safetensors_pytorch._get_actual_file_size(file_path)
        self.assertEqual(size, os.path.getsize(file_path))

    def test_get_actual_file_size_object_storage_is_not_checked(self):
        # See issue #197 - every object-storage scheme must return None, not attempt a listing call.
        self.assertIsNone(safetensors_pytorch._get_actual_file_size("s3://bucket/model.safetensors"))
        self.assertIsNone(safetensors_pytorch._get_actual_file_size("gs://bucket/model.safetensors"))
        self.assertIsNone(safetensors_pytorch._get_actual_file_size("az://container/model.safetensors"))

    def test_holes_between_tensors(self):
        """
        Test logic ensuring gaps/holes between tensors are not allowed.
        This verifies we throw exceptions for non-contiguous tensor storage.
        """
        # Tensor A: [0, 10] (10 bytes)
        # Gap: [10, 20] (10 bytes of unused data)
        # Tensor B: [20, 30] (10 bytes)
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]}
        }
        json_str = json.dumps(header_dict)
        
        # Total data needed: 30 bytes (up to end of B)
        # We fill it with zeros. The gap bytes (index 10-19) are just unused.
        tensor_data = b"\x00" * 30
        
        path = self.create_corrupted_safetensors("holes.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError):
                streamer.stream_file(path, None, "cpu")
 
        with self.assertRaises(Exception):
            with safe_open(path, framework="pt", device="cpu") as f:
                pass

    def test_unsorted_header_offsets_is_allowed(self):
        """
        Test that the order of keys in the JSON header does NOT have to match the 
        order of data in the file. The implementation should sort them by offset 
        internally before processing.
        """
        # Physically: "First" is at [0, 10], "Second" is at [10, 20].
        # In JSON: We put "Second" before "First" to verify sorting logic works.
        header_dict = {
            "Second": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "First":  {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
        }
        
        # Data: 20 bytes total. 
        # First 10 bytes = 1, Second 10 bytes = 2
        tensor_data = (b"\x01" * 10) + (b"\x02" * 10)
        
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors("unsorted.st", len(json_str), json_str, tensor_data)

        # 1. Validate our Streamer (Should Succeed)
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu")
            tensors = {}
            for name, tensor in streamer.get_tensors():
                tensors[name] = tensor
            
            self.assertIn("First", tensors)
            self.assertIn("Second", tensors)
            
            # Verify data content to ensure we read the correct offsets
            # "First" should be all 1s
            self.assertTrue(torch.all(tensors["First"].eq(1)))
            # "Second" should be all 2s
            self.assertTrue(torch.all(tensors["Second"].eq(2)))

        # 2. Validate HF safetensors library behavior (Should Succeed)
        with safe_open(path, framework="pt", device="cpu") as f:
            tensors = {}
            tFirst = f.get_tensor("First")
            tSecond = f.get_tensor("Second")
            
            self.assertTrue(torch.all(tFirst.eq(1)))
            self.assertTrue(torch.all(tSecond.eq(2)))

    # -------------------------------------------------------------------------
    # TENSOR_NAMES FILTER TESTS
    # -------------------------------------------------------------------------

    def test_tensor_names_none_preserves_default_behavior(self):
        """tensor_names=None must be byte-for-byte identical to today's default (no filter)."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")

        our = {}
        with SafetensorsStreamer() as run_sf:
            run_sf.stream_file(file_path, None, "cpu", tensor_names=None)
            for name, tensor in run_sf.get_tensors():
                our[name] = tensor.clone()

        with safe_open(file_path, framework="pt", device="cpu") as f:
            their_names = set(f.keys())

        self.assertEqual(set(our.keys()), their_names)

    def test_tensor_names_filters_to_requested_subset(self):
        """Request A and C, skipping B in the middle - proves gaps don't break offset math."""
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]},
        }
        json_str = json.dumps(header_dict)
        tensor_data = (b"\x01" * 10) + (b"\x02" * 10) + (b"\x03" * 10)  # A=1s, B=2s, C=3s
        path = self.create_corrupted_safetensors("subset.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", tensor_names={"A", "C"})
            tensors = {}
            for name, tensor in streamer.get_tensors():
                tensors[name] = tensor.clone()

        # B was never requested - it must not appear at all, not even with wrong/empty data.
        self.assertNotIn("B", tensors)
        self.assertEqual(set(tensors.keys()), {"A", "C"})

        # And the two we DID request must have their own, correct bytes - not each other's,
        # and not B's.
        self.assertTrue(torch.all(tensors["A"].eq(1)))
        self.assertTrue(torch.all(tensors["C"].eq(3)))

    def test_tensor_names_accepts_a_list(self):
        """A list must filter correctly, same as a set - Collection[str] allows it, and nothing
        about the filter loop should depend on which container type the caller used."""
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]},
        }
        json_str = json.dumps(header_dict)
        tensor_data = (b"\x01" * 10) + (b"\x02" * 10) + (b"\x03" * 10)
        path = self.create_corrupted_safetensors("list_input.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", tensor_names=["A", "C"])
            kept = {name for name, _ in streamer.get_tensors()}

        self.assertEqual(kept, {"A", "C"})

    def test_tensor_names_empty_set_raises(self):
        """An explicitly empty tensor_names must raise - None means 'no filter', set() means
        'load nothing', which is never useful and almost certainly a caller bug."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError):
                streamer.stream_file(file_path, None, "cpu", tensor_names=set())

    def test_tensor_names_str_raises(self):
        """A bare str satisfies Collection[str] structurally, so a caller who forgets the braces
        (tensor_names="A" instead of tensor_names={"A"}) must get a clear error, not silent
        substring matching against every tensor name."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "test_files", "test.safetensors")
        if not os.path.exists(file_path):
            self.skipTest(f"Original test file not found at {file_path}")

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "str"):
                streamer.stream_file(file_path, None, "cpu", tensor_names="A")

    def test_tensor_names_unknown_name_raises(self):
        """A name not present in the checkpoint must raise, naming the problem, not silently
        return fewer tensors than requested."""
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
        }
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors("unknown_name.st", len(json_str), json_str, b"\x01" * 10)

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError) as context:
                streamer.stream_file(path, None, "cpu", tensor_names={"A", "does_not_exist"})
            self.assertEqual(str(context.exception),
                             "Filtered tensor names not found in checkpoint: ['does_not_exist']")

    def test_tensor_names_unknown_names_are_listed_sorted(self):
        """Every missing name is reported, sorted, and names that were found are left out."""
        path1 = self._make_single_tensor_file("found1.st", "A")
        path2 = self._make_single_tensor_file("found2.st", "B")

        class _FixedHashName(str):
            """A str whose hash is pinned, so set iteration order does not depend on the hash seed."""

            def __new__(cls, value, pinned_hash):
                obj = super().__new__(cls, value)
                obj._pinned_hash = pinned_hash
                return obj

            def __hash__(self):
                return self._pinned_hash

        # "y" hashes to slot 0 and "x" to slot 1, so the set yields them as y, x: only sorting
        # puts them in the order the message expects.
        names = {_FixedHashName("y", 0), _FixedHashName("x", 1), "A", "B"}
        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError) as context:
                streamer.stream_files([path1, path2], None, "cpu", tensor_names=names)
            self.assertEqual(str(context.exception),
                             "Filtered tensor names not found in checkpoint: ['x', 'y']")

    def _make_single_tensor_file(self, filename, tensor_name):
        header_dict = {tensor_name: {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]}}
        json_str = json.dumps(header_dict)
        return self.create_corrupted_safetensors(filename, len(json_str), json_str, b"\x01" * 10)

    def test_duplicate_tensor_name_across_files_raises_when_filtered(self):
        # Only requesting a specific list of names carries the expectation of getting exactly
        # one tensor per name - a name appearing in two files makes that ambiguous.
        path1 = self._make_single_tensor_file("dup1.st", "A")
        path2 = self._make_single_tensor_file("dup2.st", "A")

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError) as context:
                streamer.stream_files([path1, path2], None, "cpu", tensor_names={"A"})
            self.assertEqual(str(context.exception),
                             "Filtered tensor names matched tensors that appear in more than one file: ['A']")

    def test_duplicate_tensor_names_list_only_the_colliding_names(self):
        """Only names found in more than one file are reported, sorted."""
        header = {
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]},
        }
        json_str = json.dumps(header)
        path1 = self.create_corrupted_safetensors("dup_many1.st", len(json_str), json_str, b"\x01" * 30)
        path2 = self._make_single_tensor_file("dup_many2.st", "B")
        path3 = self._make_single_tensor_file("dup_many3.st", "A")

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(ValueError) as context:
                streamer.stream_files([path1, path2, path3], None, "cpu", tensor_names={"A", "B", "C"})
            self.assertEqual(str(context.exception),
                             "Filtered tensor names matched tensors that appear in more than one file: ['A', 'B']")

    def test_duplicate_tensor_name_across_files_allowed_when_not_filtered(self):
        # No filter means "load the whole model as a whole" - no per-name expectation to violate.
        path1 = self._make_single_tensor_file("dup1.st", "A")
        path2 = self._make_single_tensor_file("dup2.st", "A")

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([path1, path2], None, "cpu")
            names = [name for name, _ in streamer.get_tensors()]
        self.assertEqual(names, ["A", "A"])

    def test_distinct_names_across_files_with_filter_load_fine(self):
        path1 = self._make_single_tensor_file("distinct1.st", "A")
        path2 = self._make_single_tensor_file("distinct2.st", "B")

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([path1, path2], None, "cpu", tensor_names={"A", "B"})
            names = {name for name, _ in streamer.get_tensors()}
        self.assertEqual(names, {"A", "B"})

    def test_tensor_names_does_not_bypass_header_validation_for_excluded_tensor(self):
        """A corrupted tensor elsewhere in the header must still fail the load, even when
        tensor_names never asks for it - one corruption undermines trust in the whole offset
        table, not just the tensor it touches."""
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [15, 25]},
        }
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors("filtered_overlap.st", len(json_str), json_str, b"\x00" * 25)

        with SafetensorsStreamer() as streamer:
            # Only A is requested - B and C (the overlapping pair) are excluded - but the load
            # must still fail, because the header as a whole is corrupted.
            with self.assertRaisesRegex(ValueError, "overlaps with next tensor"):
                streamer.stream_file(path, None, "cpu", tensor_names={"A"})

    def test_tensor_names_excluding_a_truncated_tensor_no_longer_avoids_its_error(self):
        """Local filesystem only (see issue #197 for object storage). Truncation is caught
        eagerly, for the whole file, before tensor_names filtering ever runs - excluding the
        truncated tensor no longer avoids the error, on purpose."""
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [100], "data_offsets": [10, 110]},
        }
        json_str = json.dumps(header_dict)
        # A's 10 bytes are all present; B claims 100 bytes but only 10 more are on disk.
        tensor_data = (b"\x01" * 10) + (b"\x00" * 10)
        path = self.create_corrupted_safetensors("filtered_truncated.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "truncated"):
                streamer.stream_file(path, None, "cpu", tensor_names={"A"})

    # -------------------------------------------------------------------------
    # EXCLUDE_TENSOR_NAMES FILTER TESTS
    # -------------------------------------------------------------------------

    def test_exclude_tensor_names_none_loads_every_tensor(self):
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
        }
        json_str = json.dumps(header_dict)
        path = self.create_corrupted_safetensors(
            "exclude_none.st", len(json_str), json_str, (b"\x01" * 10) + (b"\x02" * 10)
        )

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", exclude_tensor_names=None)
            tensors = {name: tensor.clone() for name, tensor in streamer.get_tensors()}
        self.assertEqual(set(tensors.keys()), {"A", "B"})
        self.assertTrue(torch.all(tensors["A"].eq(1)))
        self.assertTrue(torch.all(tensors["B"].eq(2)))

    def test_exclude_tensor_names_skips_middle_tensor(self):
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]},
        }
        json_str = json.dumps(header_dict)
        tensor_data = (b"\x01" * 10) + (b"\x02" * 10) + (b"\x03" * 10)
        path = self.create_corrupted_safetensors("exclude_mid.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", exclude_tensor_names={"B"})
            tensors = {name: tensor.clone() for name, tensor in streamer.get_tensors()}

        self.assertEqual(set(tensors.keys()), {"A", "C"})
        self.assertTrue(torch.all(tensors["A"].eq(1)))
        self.assertTrue(torch.all(tensors["C"].eq(3)))

    def test_exclude_tensor_names_unknown_name_raises(self):
        p1 = self._make_single_tensor_file("ex_unk1.st", "A")
        p2 = self._make_single_tensor_file("ex_unk2.st", "B")

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "does_not_exist"):
                streamer.stream_file(p1, None, "cpu", exclude_tensor_names={"A", "does_not_exist"})
            with self.assertRaisesRegex(ValueError, "does_not_exist"):
                streamer.stream_files([p1, p2], None, "cpu", exclude_tensor_names={"A", "does_not_exist"})

    def test_exclude_tensor_names_accepts_a_list(self):
        header_dict = {
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [20, 30]},
        }
        json_str = json.dumps(header_dict)
        tensor_data = (b"\x01" * 10) + (b"\x02" * 10) + (b"\x03" * 10)
        path = self.create_corrupted_safetensors("exclude_list.st", len(json_str), json_str, tensor_data)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", exclude_tensor_names=["B"])
            kept = {name for name, _ in streamer.get_tensors()}

        self.assertEqual(kept, {"A", "C"})

    def test_exclude_tensor_names_across_files_and_all_excluded(self):
        p1 = os.path.join(self.test_dir, "ex1.safetensors")
        p2 = os.path.join(self.test_dir, "ex2.safetensors")
        t_a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        t_b = torch.arange(16, dtype=torch.int32).reshape(4, 4)
        t_c = torch.arange(20, dtype=torch.uint8).reshape(5, 4)
        save_file({"a": t_a, "b": t_b}, p1)
        save_file({"c": t_c}, p2)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1, p2], None, "cpu", exclude_tensor_names={"b", "c"})
            loaded = dict(streamer.get_tensors())
        self.assertEqual(set(loaded.keys()), {"a"})
        self.assertTrue(torch.equal(loaded["a"], t_a))

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1, p2], None, "cpu", exclude_tensor_names={"a", "b", "c"})
            self.assertEqual(list(streamer.get_tensors()), [])

    def test_exclude_tensor_names_validation(self):
        path = self._make_single_tensor_file("exclude_val.st", "A")

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "str"):
                streamer.stream_file(path, None, "cpu", exclude_tensor_names="A")
            for empty in (set(), []):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    streamer.stream_file(path, None, "cpu", exclude_tensor_names=empty)
            with self.assertRaisesRegex(ValueError, "both"):
                streamer.stream_file(path, None, "cpu", tensor_names={"A"}, exclude_tensor_names={"A"})
            with self.assertRaisesRegex(ValueError, "both"):
                streamer.stream_file(path, None, "cpu", tensor_names={"A"}, exclude_tensor_names=set())

    def test_duplicate_excluded_tensor_name_across_files_raises(self):
        path1 = self._make_single_tensor_file("ex_dup_err1.st", "A")
        path2 = self._make_single_tensor_file("ex_dup_err2.st", "A")

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "A"):
                streamer.stream_files([path1, path2], None, "cpu", exclude_tensor_names={"A"})

    def test_exclude_tensor_names_allows_duplicate_kept_names_across_files(self):
        p1 = os.path.join(self.test_dir, "ex_kept_dup1.safetensors")
        p2 = os.path.join(self.test_dir, "ex_kept_dup2.safetensors")
        save_file({"A": torch.ones(4), "B": torch.zeros(4)}, p1)
        save_file({"A": torch.ones(4), "C": torch.zeros(4)}, p2)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1, p2], None, "cpu", exclude_tensor_names={"B"})
            names = [name for name, _ in streamer.get_tensors()]
        self.assertEqual(sorted(names), ["A", "A", "C"])

    def test_exclude_tensor_names_does_not_bypass_header_validation(self):
        overlap_header = json.dumps({
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [10], "data_offsets": [10, 20]},
            "C": {"dtype": "U8", "shape": [10], "data_offsets": [15, 25]},
        })
        overlap_path = self.create_corrupted_safetensors(
            "exclude_overlap.st", len(overlap_header), overlap_header, b"\x00" * 25
        )
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "overlaps with next tensor"):
                streamer.stream_file(overlap_path, None, "cpu", exclude_tensor_names={"B", "C"})

        trunc_header = json.dumps({
            "A": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "B": {"dtype": "U8", "shape": [100], "data_offsets": [10, 110]},
        })
        trunc_path = self.create_corrupted_safetensors(
            "exclude_trunc.st", len(trunc_header), trunc_header, (b"\x01" * 10) + (b"\x00" * 10)
        )
        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "truncated"):
                streamer.stream_file(trunc_path, None, "cpu", exclude_tensor_names={"B"})

    @patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "4096"})
    def test_exclude_tensor_names_lowers_memory_limit_floor(self):
        big = torch.arange(4096, dtype=torch.float32).reshape(64, 64)  # 16384 bytes > 4096
        small = torch.arange(64, dtype=torch.float32).reshape(8, 8)    # 256 bytes < 4096
        path = os.path.join(self.test_dir, "exclude_limit.safetensors")
        save_file({"big": big, "small": small}, path)

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(RunaiStreamerMemoryLimitException):
                streamer.stream_file(path, None, "cpu")

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", exclude_tensor_names={"big"})
            loaded = dict(streamer.get_tensors())
        self.assertEqual(set(loaded.keys()), {"small"})
        self.assertTrue(torch.equal(loaded["small"], small))

    # -------------------------------------------------------------------------
    # TENSOR_SLICES TESTS
    # -------------------------------------------------------------------------

    def test_tensor_slices_reads_exact_dim0_rows_and_preserves_unsliced_tensors(self):
        table = torch.arange(80, dtype=torch.int32).reshape(10, 8)
        small = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        other = torch.arange(12, dtype=torch.uint8).reshape(3, 4)
        p1 = os.path.join(self.test_dir, "sliced1.safetensors")
        p2 = os.path.join(self.test_dir, "sliced2.safetensors")
        save_file({"table": table, "small": small}, p1)
        save_file({"other": other}, p2)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(p1, None, "cpu", tensor_slices={"table": (3, 7)})
            loaded = dict(streamer.get_tensors())
        self.assertEqual(loaded["table"].shape, (4, 8))
        self.assertTrue(torch.equal(loaded["table"], table[3:7]))
        self.assertTrue(torch.equal(loaded["small"], small))

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1, p2], None, "cpu", tensor_slices={"table": (0, 2), "other": (1, 3)})
            loaded_multi = dict(streamer.get_tensors())
        self.assertTrue(torch.equal(loaded_multi["table"], table[0:2]))
        self.assertTrue(torch.equal(loaded_multi["small"], small))
        self.assertTrue(torch.equal(loaded_multi["other"], other[1:3]))

        # None leaves every tensor unsliced.
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(p1, None, "cpu", tensor_slices=None)
            loaded_full = dict(streamer.get_tensors())
        self.assertTrue(torch.equal(loaded_full["table"], table))
        self.assertTrue(torch.equal(loaded_full["small"], small))

    def test_tensor_slices_empty_slice_and_zero_row_tensor(self):
        table = torch.arange(80, dtype=torch.int32).reshape(10, 8)
        empty = torch.empty((0, 8), dtype=torch.float32)
        p1 = os.path.join(self.test_dir, "empty_slice.safetensors")
        save_file({"table": table, "empty": empty}, p1)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1],
                None,
                "cpu",
                tensor_names={"table", "empty"},
                tensor_slices={"table": (5, 5), "empty": (0, 0)},
            )
            loaded = dict(streamer.get_tensors())

        self.assertEqual(loaded["table"].shape, (0, 8))
        self.assertEqual(loaded["table"].dtype, torch.int32)
        self.assertEqual(loaded["empty"].shape, (0, 8))
        self.assertEqual(loaded["empty"].dtype, torch.float32)

    def test_tensor_slices_with_filters_and_unmatched_or_duplicate_keys(self):
        table = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        other = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        keep = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        p1 = os.path.join(self.test_dir, "slice_filter.safetensors")
        p2 = os.path.join(self.test_dir, "slice_filter_dup.safetensors")
        save_file({"table": table, "other": other, "keep": keep}, p1)
        save_file({"table": table, "keep": keep}, p2)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1], None, "cpu", tensor_names={"table"}, tensor_slices={"table": (2, 6)}
            )
            loaded = dict(streamer.get_tensors())
        self.assertEqual(set(loaded.keys()), {"table"})
        self.assertTrue(torch.equal(loaded["table"], table[2:6]))

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [p1], None, "cpu", exclude_tensor_names={"other"}, tensor_slices={"table": (1, 5)}
            )
            loaded = dict(streamer.get_tensors())
        self.assertEqual(set(loaded.keys()), {"table", "keep"})
        self.assertTrue(torch.equal(loaded["table"], table[1:5]))
        self.assertTrue(torch.equal(loaded["keep"], keep))

        # Duplicate unsliced names across files remain allowed when tensor_slices names a unique tensor.
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([p1, p2], None, "cpu", tensor_slices={"other": (1, 3)})
            loaded_pairs = list(streamer.get_tensors())
        self.assertEqual(sorted(name for name, _ in loaded_pairs), ["keep", "keep", "other", "table", "table"])
        other_tensor = next(t for name, t in loaded_pairs if name == "other")
        self.assertTrue(torch.equal(other_tensor, other[1:3]))

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "missing_key"):
                streamer.stream_file(p1, None, "cpu", tensor_slices={"missing_key": (0, 1)})
            with self.assertRaisesRegex(ValueError, "other"):
                streamer.stream_file(
                    p1, None, "cpu", tensor_names={"table"}, tensor_slices={"other": (0, 2)}
                )
            with self.assertRaisesRegex(ValueError, "table"):
                streamer.stream_file(
                    p1, None, "cpu", exclude_tensor_names={"table"}, tensor_slices={"table": (0, 2)}
                )
            with self.assertRaisesRegex(ValueError, "table"):
                streamer.stream_files([p1, p2], None, "cpu", tensor_slices={"table": (0, 2)})

    def test_tensor_slices_validation(self):
        table = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        scalar = torch.tensor(3.0, dtype=torch.float32)
        p1 = os.path.join(self.test_dir, "bad_slice.safetensors")
        save_file({"table": table, "scalar": scalar}, p1)

        with SafetensorsStreamer() as streamer:
            with self.assertRaisesRegex(ValueError, "non-empty"):
                streamer.stream_file(p1, None, "cpu", tensor_slices={})
            for bad_slices in (
                {"table": (2, 5)},
                {"table": (3, 1)},
                {"table": (-1, 2)},
                {"scalar": (0, 1)},
                {"table": (False, 2)},
                {"table": (0, 1.5)},
                {"table": (0, 1, 2)},
                {123: (0, 1)},
                [("table", (0, 1))],
            ):
                with self.assertRaises(ValueError):
                    streamer.stream_file(p1, None, "cpu", tensor_slices=bad_slices)

    def test_tensors_selection_normalization_and_queries(self):
        empty = TensorsSelection()
        self.assertTrue(empty.is_unfiltered)
        self.assertIsNone(empty.active_filter)
        self.assertTrue(empty.should_load("any"))
        self.assertIsNone(empty.get_row_range("any"))

        sel = TensorsSelection(include=["a", "b"], slices={"a": [1, 4]})
        self.assertFalse(sel.is_unfiltered)
        self.assertEqual(sel.active_filter, frozenset({"a", "b"}))
        self.assertTrue(sel.should_load("a"))
        self.assertFalse(sel.should_load("c"))
        self.assertEqual(sel.get_row_range("a"), (1, 4))
        self.assertIsNone(sel.get_row_range("b"))
        with self.assertRaises(TypeError):
            sel.slices["b"] = (0, 1)

        ex_sel = TensorsSelection(exclude=["c"], slices={"a": (0, 2)})
        self.assertEqual(ex_sel.active_filter, frozenset({"c"}))
        self.assertTrue(ex_sel.should_load("a"))
        self.assertFalse(ex_sel.should_load("c"))
        self.assertEqual(ex_sel.get_row_range("a"), (0, 2))

    @patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "4096"})
    def test_tensor_slices_lowers_memory_limit_floor(self):
        big = torch.arange(4096, dtype=torch.float32).reshape(64, 64)  # 16384 bytes > 4096
        small = torch.arange(64, dtype=torch.float32).reshape(8, 8)    # 256 bytes < 4096
        path = os.path.join(self.test_dir, "slice_limit.safetensors")
        save_file({"big": big, "small": small}, path)

        with SafetensorsStreamer() as streamer:
            with self.assertRaises(RunaiStreamerMemoryLimitException):
                streamer.stream_file(path, None, "cpu")

        # 8 rows of big = 2048 bytes < 4096.
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path, None, "cpu", tensor_slices={"big": (16, 24)})
            loaded = dict(streamer.get_tensors())
        self.assertTrue(torch.equal(loaded["big"], big[16:24]))
        self.assertTrue(torch.equal(loaded["small"], small))

    def test_tensor_slices_packed_1d_and_2d_f4(self):
        if not hasattr(torch, "float4_e2m1fn_x2"):
            self.skipTest("PyTorch build does not support float4_e2m1fn_x2")

        meta_1d = safetensors_pytorch.SafetensorMetadata(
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

        meta_2d = safetensors_pytorch.SafetensorMetadata(
            "w2d",
            {"dtype": "F4", "shape": [4, 8], "data_offsets": [100, 116]},
        )
        sliced_2d, rel_offset_2d, byte_size_2d = meta_2d.slice_dim0(1, 3)
        self.assertEqual(sliced_2d.shape, [2, 8])
        self.assertEqual(sliced_2d.get_storage_shape(), [2, 4])
        self.assertEqual(rel_offset_2d, 104)
        self.assertEqual(byte_size_2d, 8)

        f4_path = os.path.join(self.test_dir, "packed_1d_f4.safetensors")
        header = json.dumps(
            {"w": {"dtype": "F4", "shape": [8], "data_offsets": [0, 4]}}
        ).encode("utf-8")
        with open(f4_path, "wb") as fp:
            fp.write(struct.pack("<Q", len(header)))
            fp.write(header)
            fp.write(bytes([0x12, 0x34, 0x56, 0x78]))

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(f4_path, None, "cpu", tensor_slices={"w": (2, 6)})
            loaded = dict(streamer.get_tensors())
        self.assertEqual(loaded["w"].dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(loaded["w"].view(torch.uint8).tolist(), [0x34, 0x56])

class TestOwnedTensorsEndToEnd(unittest.TestCase):
    """Keeping every tensor of a real file, through the whole stack, while the ring recycles.

    Nothing here copies what it keeps, so a buffer taken back by the pool shows up as wrong values
    rather than as a passing test."""

    TENSORS = 8
    ELEMENTS = 256                      # 1 KiB each, so one tensor fills one buffer below

    # Two buffers of one tensor each against eight tensors, so the ring recycles four times. The pad
    # budget has to go or a slot is 512 KiB whatever the limit says, and a reused slot would write
    # each tensor at a fresh offset inside it, overwriting nothing.
    TIGHT_RING = {
        RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: str(2 * 1024),
        RUNAI_STREAMER_RING_BUFFERS_ENV_VAR_NAME: "2",
        RUNAI_STREAMER_MAX_PADS_PER_BUFFER_ENV_VAR_NAME: "0",
    }

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def write_model(self):
        """A file whose every tensor holds different, position-sensitive values."""
        expected = {
            f"w{i}": torch.arange(self.ELEMENTS, dtype=torch.float32) + i * 10000
            for i in range(self.TENSORS)
        }
        path = os.path.join(self.test_dir, "model.safetensors")
        save_file(expected, path)
        return path, expected

    @patch.dict(os.environ, TIGHT_RING)
    def test_every_tensor_is_still_correct_after_the_stream_ends(self):
        path, expected = self.write_model()

        kept = {}
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([path])
            for name, tensor in streamer.get_tensors():
                kept[name] = tensor          # no clone: this is what owned promises

        self.assertEqual(sorted(kept), sorted(expected))
        for name, tensor in kept.items():
            self.assertTrue(torch.equal(tensor, expected[name]), f"{name} holds the wrong values")

    @patch.dict(os.environ, TIGHT_RING)
    def test_without_owning_the_same_memory_serves_several_tensors(self):
        """The negative control, asserted on storage rather than on bytes.

        Under owned=False the ring reuses its two buffers for all eight tensors, so the addresses
        must collide. Checking the VALUES instead would depend on when each overwrite landed."""
        path, _ = self.write_model()

        kept = []
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([path], owned=False)
            for _name, tensor in streamer.get_tensors():
                kept.append(tensor)

        self.assertEqual(len(kept), self.TENSORS)
        self.assertLess(len({t.data_ptr() for t in kept}), self.TENSORS,
                        "every tensor had its own memory, so the ring did not recycle")


class TestDistributedPathOrder(unittest.TestCase):
    """Every rank turns the path list's ORDER into FileChunks ids and the ranks exchange tensors by
    that id, so two ranks enumerating a directory differently would put different files behind one
    id. Callers reach the streamer from glob, which does not sort."""

    SHUFFLED = ["/m/model-00003.safetensors",
                "/m/model-00001.safetensors",
                "/m/model-00002.safetensors"]

    def paths_as_seen(self, **stream_kwargs):
        """The path list stream_files actually works from, captured before anything reads a file."""
        seen = []

        def capture(_streamer, paths, _credentials, discover_ranks, memory_limit=None, *, device):
            seen.extend(paths)
            raise RuntimeError("stop here - the order is all this test needs")

        with patch.object(safetensors_pytorch, "prepare_request", side_effect=capture):
            with SafetensorsStreamer() as streamer:
                with self.assertRaises(RuntimeError):
                    streamer.stream_files(list(self.SHUFFLED), **stream_kwargs)
        return seen

    def test_distributed_streaming_sorts_the_paths(self):
        self.assertEqual(self.paths_as_seen(is_distributed=True), sorted(self.SHUFFLED))

    def test_a_single_process_keeps_the_order_it_was_given(self):
        # No rank has to agree with anything here, so the caller's order is left alone.
        self.assertEqual(self.paths_as_seen(is_distributed=False), self.SHUFFLED)


if __name__ == "__main__":
    unittest.main()
