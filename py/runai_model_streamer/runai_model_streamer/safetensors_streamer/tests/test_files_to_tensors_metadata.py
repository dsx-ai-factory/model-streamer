# SPDX-FileCopyrightText: Copyright (c) 2026 Samruddhi Chitnis
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import struct
import tempfile
import unittest

from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from runai_model_streamer.safetensors_streamer.safetensors_pytorch import SafetensorMetadata


def write_safetensors(path, header_entries, data_size):
    header = json.dumps(dict(header_entries)).encode("utf-8")
    header += b" " * (-len(header) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(bytes(range(data_size)))


class TestFilesToTensorsMetadata(unittest.TestCase):
    """Pins files_to_tensors_metadata and total_size, which vLLM, SGLang and lmdeploy read after
    stream_files to size their progress bars."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.file_a = os.path.join(self.temp_dir, "a.safetensors")
        self.file_b = os.path.join(self.temp_dir, "b.safetensors")
        # 24 + 8 + 5 = 37 bytes
        write_safetensors(
            self.file_a,
            [
                ("w0", {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}),
                ("w1", {"dtype": "F16", "shape": [4], "data_offsets": [24, 32]}),
                ("w2", {"dtype": "I8", "shape": [5], "data_offsets": [32, 37]}),
            ],
            37,
        )
        # 8 + 40 = 48 bytes. The header lists w3 first, but w4 comes first in the file.
        write_safetensors(
            self.file_b,
            [
                ("w3", {"dtype": "F32", "shape": [10], "data_offsets": [8, 48]}),
                ("w4", {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}),
            ],
            48,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def names(self, streamer):
        return {i: [m.name for m in metas] for i, metas in streamer.files_to_tensors_metadata.items()}

    def test_empty_before_stream_files(self):
        with SafetensorsStreamer() as streamer:
            self.assertEqual(streamer.files_to_tensors_metadata, {})
            self.assertEqual(streamer.total_size, 0)

    def test_keys_are_file_indexes_and_values_have_one_entry_per_tensor(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b])
            metadata = streamer.files_to_tensors_metadata

            self.assertIsInstance(metadata, dict)
            self.assertEqual(list(metadata.keys()), [0, 1])
            for metas in metadata.values():
                self.assertIsInstance(metas, list)
                for m in metas:
                    self.assertIsInstance(m, SafetensorMetadata)
            # Each list is in file offset order, not header order.
            self.assertEqual(self.names(streamer), {0: ["w0", "w1", "w2"], 1: ["w4", "w3"]})

            # The total vLLM and SGLang compute, filled before any tensor is yielded.
            expected_count = sum(len(m) for m in metadata.values())
            self.assertEqual(expected_count, 5)
            self.assertEqual(len(list(streamer.get_tensors())), expected_count)

    def test_tensor_names_keeps_only_requested_tensors_and_every_file_key(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b], tensor_names={"w1", "w3"})
            self.assertEqual(self.names(streamer), {0: ["w1"], 1: ["w3"]})
            self.assertEqual(streamer.total_size, 8 + 40)
            self.assertEqual(len(list(streamer.get_tensors())), 2)

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b], tensor_names={"w0"})
            # A file with no requested tensor keeps its key, with an empty list.
            self.assertEqual(self.names(streamer), {0: ["w0"], 1: []})
            self.assertEqual(streamer.total_size, 24)
            self.assertEqual(len(list(streamer.get_tensors())), 1)

    def test_exclude_tensor_names_omits_excluded_tensors_and_keeps_every_file_key(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b], exclude_tensor_names={"w1", "w3", "w4"})
            # A file whose tensors are all excluded keeps its key, with an empty list.
            self.assertEqual(self.names(streamer), {0: ["w0", "w2"], 1: []})
            self.assertEqual(streamer.total_size, 24 + 5)
            self.assertEqual(len(list(streamer.get_tensors())), 2)

    def test_tensor_slices_updates_metadata_shape_and_total_size(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(
                [self.file_a, self.file_b],
                tensor_slices={"w0": (1, 2), "w3": (2, 7)},
            )
            self.assertEqual(self.names(streamer), {0: ["w0", "w1", "w2"], 1: ["w4", "w3"]})
            self.assertEqual(streamer.files_to_tensors_metadata[0][0].shape, [1, 3])
            self.assertEqual(streamer.files_to_tensors_metadata[1][1].shape, [5])
            # w0 sliced (12B) + w1 (8B) + w2 (5B) + w4 (8B) + w3 sliced (20B)
            self.assertEqual(streamer.total_size, 12 + 8 + 5 + 8 + 20)
            loaded = dict(streamer.get_tensors())
            self.assertEqual(list(loaded["w0"].shape), [1, 3])
            self.assertEqual(list(loaded["w3"].shape), [5])

    def test_total_size_is_the_sum_of_tensor_bytes(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b])
            self.assertEqual(streamer.total_size, 24 + 8 + 5 + 8 + 40)
            self.assertEqual(
                streamer.total_size,
                sum(m.get_bytesize() for metas in streamer.files_to_tensors_metadata.values() for m in metas),
            )
            list(streamer.get_tensors())

    def test_keys_follow_the_given_order_and_sorted_order_when_distributed(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_b, self.file_a])
            self.assertEqual(self.names(streamer), {0: ["w4", "w3"], 1: ["w0", "w1", "w2"]})
            list(streamer.get_tensors())

        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_b, self.file_a], is_distributed=True)
            self.assertEqual(self.names(streamer), {0: ["w0", "w1", "w2"], 1: ["w4", "w3"]})
            list(streamer.get_tensors())

    def test_each_stream_files_call_replaces_the_previous_values(self):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([self.file_a, self.file_b])
            list(streamer.get_tensors())
            streamer.stream_files([self.file_b])
            self.assertEqual(self.names(streamer), {0: ["w4", "w3"]})
            self.assertEqual(streamer.total_size, 48)
            list(streamer.get_tensors())


if __name__ == "__main__":
    unittest.main()
