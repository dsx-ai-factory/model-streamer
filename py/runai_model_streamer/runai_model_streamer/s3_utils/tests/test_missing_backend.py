# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from runai_model_streamer.s3_utils import s3_utils


class TestMissingBackendMessage(unittest.TestCase):
    def test_message_names_the_extra(self):
        cases = [
            (lambda: s3_utils.s3_glob("s3://b/p"), "s3"),
            (lambda: s3_utils.s3_pull_files("s3://b/p", "/tmp/x"), "s3"),
            (lambda: s3_utils.gcs_glob("gs://b/p"), "gcs"),
            (lambda: s3_utils.gcs_pull_files("gs://b/p", "/tmp/x"), "gcs"),
            (lambda: s3_utils.azure_glob("az://b/p"), "azure"),
            (lambda: s3_utils.azure_pull_files("az://b/p", "/tmp/x"), "azure"),
        ]
        for call, extra in cases:
            with self.subTest(extra=extra), patch("importlib.util.find_spec", return_value=None):
                with self.assertRaises(ImportError) as ctx:
                    call()
                self.assertIn(f"pip install 'runai-model-streamer[{extra}]'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
