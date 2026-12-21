# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import torch

from runai_model_streamer.safetensors_streamer import safetensors_pytorch as sp
from runai_model_streamer.safetensors_streamer.safetensors_pytorch import SafetensorMetadata

HAS_F4 = "F4" in sp.safetensors_to_torch_dtype


class TestSafetensorMetadataCaching(unittest.TestCase):
    def test_storage_shape_caches_tuple_and_get_storage_shape_returns_independent_list(self):
        meta = SafetensorMetadata("w", {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, 128]})

        first = meta.storage_shape()
        second = meta.storage_shape()
        self.assertIsInstance(first, tuple)
        self.assertEqual(first, (4, 8))
        self.assertIs(first, second)

        as_list = meta.get_storage_shape()
        self.assertEqual(as_list, [4, 8])
        as_list.append(99)
        self.assertEqual(meta.storage_shape(), (4, 8))
        self.assertEqual(meta.get_storage_shape(), [4, 8])

    @unittest.skipUnless(HAS_F4, "this torch has no float4_e2m1fn_x2")
    def test_packed_dtype_storage_shape_is_cached(self):
        meta = SafetensorMetadata("w_fp4", {"dtype": "F4", "shape": [3, 8], "data_offsets": [0, 12]})

        first = meta.storage_shape()
        second = meta.storage_shape()
        self.assertEqual(first, (3, 4))
        self.assertIs(first, second)
        self.assertEqual(meta.get_storage_shape(), [3, 4])
        self.assertEqual(meta.get_item_count(), 12)

    def test_scalar_and_zero_element_shapes_are_cached(self):
        scalar = SafetensorMetadata("s", {"dtype": "F32", "shape": [], "data_offsets": [0, 4]})
        self.assertEqual(scalar.storage_shape(), ())
        self.assertIs(scalar.storage_shape(), scalar.storage_shape())
        self.assertEqual(scalar.get_item_count(), 1)

        empty = SafetensorMetadata("e", {"dtype": "BF16", "shape": [0, 16], "data_offsets": [0, 0]})
        self.assertEqual(empty.storage_shape(), (0, 16))
        self.assertIs(empty.storage_shape(), empty.storage_shape())
        self.assertEqual(empty.get_item_count(), 0)

    def test_item_count_and_element_size_are_cached(self):
        meta = SafetensorMetadata("w", {"dtype": "BF16", "shape": [2, 3, 4], "data_offsets": [0, 48]})
        self.assertEqual(meta.get_item_count(), 24)
        self.assertEqual(meta.get_element_size(), 2)

        with patch.object(sp, "element_size_of", side_effect=AssertionError("should use cached value")), \
                patch.object(meta, "storage_shape", side_effect=AssertionError("should use cached value")):
            self.assertEqual(meta.get_item_count(), 24)
            self.assertEqual(meta.get_element_size(), 2)

    def test_create_torch_tensor_uses_cached_storage_shape(self):
        meta = SafetensorMetadata("w", {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]})
        buf = torch.zeros(24, dtype=torch.uint8)
        tensor = sp.create_torch_tensor(buf, meta)
        self.assertEqual(tuple(tensor.shape), (2, 3))
        self.assertEqual(tensor.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
