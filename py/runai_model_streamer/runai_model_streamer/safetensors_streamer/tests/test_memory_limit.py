# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A memory_limit passed to stream_files applies to the whole load, header reads included, so it
overrides a RUNAI_STREAMER_MEMORY_LIMIT smaller than the safetensors header."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from runai_model_streamer.file_streamer.requests_iterator import (
    RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME,
    RunaiStreamerMemoryLimitException,
)

# Smaller than the header of the file below, so a read sized by the variable alone is refused.
TINY_LIMIT = {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "16"}


class MemoryLimitCoversTheWholeLoad(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.tensors = {f"layer.{i}.weight": torch.full((4, 4), float(i)) for i in range(3)}
        self.path = os.path.join(self.temp_dir, "model.safetensors")
        save_file(self.tensors, self.path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def load(self, **kwargs):
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(self.path, None, "cpu", **kwargs)
            return {name: tensor.clone() for name, tensor in streamer.get_tensors()}

    @patch.dict(os.environ, TINY_LIMIT)
    def test_the_variable_alone_cannot_fit_the_header(self):
        with self.assertRaises(RunaiStreamerMemoryLimitException):
            self.load()

    @patch.dict(os.environ, TINY_LIMIT)
    def test_an_explicit_limit_overrides_it_for_every_read(self):
        loaded = self.load(memory_limit=1 << 20)
        self.assertEqual(loaded.keys(), self.tensors.keys())
        for name, tensor in self.tensors.items():
            self.assertTrue(torch.equal(loaded[name], tensor), name)

    @patch.dict(os.environ, TINY_LIMIT)
    def test_an_explicit_limit_below_the_header_is_raised_to_fit_it(self):
        loaded = self.load(memory_limit=1)
        self.assertEqual(loaded.keys(), self.tensors.keys())


if __name__ == "__main__":
    unittest.main()
