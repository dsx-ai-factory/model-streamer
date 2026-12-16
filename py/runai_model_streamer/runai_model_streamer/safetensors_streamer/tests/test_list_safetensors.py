# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest
from unittest.mock import patch

from runai_model_streamer.safetensors_streamer import safetensors_streamer
from runai_model_streamer.safetensors_streamer.safetensors_streamer import list_safetensors

NAMES = ["z", "00002", "00003", "00001", "00010", "a"]


class TestListSafetensors(unittest.TestCase):

    def _create(self, directory, names):
        for name in names:
            with open(os.path.join(directory, f"{name}.safetensors"), "wb"):
                pass

    def test_sorted_regardless_of_creation_order(self):
        with tempfile.TemporaryDirectory() as directory:
            self._create(directory, NAMES)
            expected = [os.path.join(directory, f"{name}.safetensors") for name in sorted(NAMES)]
            self.assertEqual(list_safetensors(directory), expected)

    def test_directory_name_with_brackets(self):
        with tempfile.TemporaryDirectory() as parent:
            directory = os.path.join(parent, "llama-[7b]")
            os.mkdir(directory)
            self._create(directory, ["b", "a"])
            expected = [os.path.join(directory, "a.safetensors"), os.path.join(directory, "b.safetensors")]
            self.assertEqual(list_safetensors(directory), expected)

    def test_wildcard_directory_still_expands(self):
        with tempfile.TemporaryDirectory() as parent:
            for name in ["b", "a"]:
                os.mkdir(os.path.join(parent, name))
                self._create(os.path.join(parent, name), ["model"])
            expected = [os.path.join(parent, name, "model.safetensors") for name in ["a", "b"]]
            self.assertEqual(list_safetensors(os.path.join(parent, "*")), expected)

    def test_object_storage_results_are_sorted(self):
        listed = [f"s3://bucket/model/{name}.safetensors" for name in NAMES]
        with patch.object(safetensors_streamer, "s3_glob", return_value=list(listed)):
            self.assertEqual(list_safetensors("s3://bucket/model"), sorted(listed))
        with patch.object(safetensors_streamer, "gcs_glob", return_value=list(listed)):
            self.assertEqual(list_safetensors("gs://bucket/model"), sorted(listed))
        with patch.object(safetensors_streamer, "azure_glob", return_value=list(listed)):
            self.assertEqual(list_safetensors("az://bucket/model"), sorted(listed))


if __name__ == "__main__":
    unittest.main()
