# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from runai_model_streamer.s3_utils import s3_utils


class TestPathPrefixes(unittest.TestCase):
    def check(self, func, cases):
        for path, expected in cases:
            with self.subTest(path=path):
                self.assertIs(func(path), expected)

    def test_is_s3_path(self):
        self.check(s3_utils.is_s3_path, [
            ("s3://bucket/model.safetensors", True),
            ("s3://", True),
            ("S3://bucket/model.safetensors", False),
            ("s3:/bucket", False),
            ("gs://bucket/model.safetensors", False),
            ("az://container/model.safetensors", False),
            ("/local/s3://not-a-prefix", False),
            ("", False),
        ])

    def test_is_gs_path(self):
        self.check(s3_utils.is_gs_path, [
            ("gs://bucket/model.safetensors", True),
            ("gs://", True),
            ("GS://bucket/model.safetensors", False),
            ("gcs://bucket", False),
            ("s3://bucket/model.safetensors", False),
            ("", False),
        ])

    def test_is_azure_path(self):
        self.check(s3_utils.is_azure_path, [
            ("az://container/model.safetensors", True),
            ("az://", True),
            ("AZ://container/model.safetensors", False),
            ("azure://container", False),
            ("s3://bucket/model.safetensors", False),
            ("", False),
        ])


class TestFilters(unittest.TestCase):
    PATHS = ["model-1.safetensors", "dir/model-2.safetensors", "config.json", "README.md"]

    def test_filter_allow(self):
        cases = [
            (["*.safetensors"], ["model-1.safetensors", "dir/model-2.safetensors"]),
            (["*.json", "*.md"], ["config.json", "README.md"]),
            (["dir/*"], ["dir/model-2.safetensors"]),
            (["model-?.safetensors"], ["model-1.safetensors"]),
            (["*.SAFETENSORS"], []),
            (["*.bin"], []),
            ([], []),
        ]
        for patterns, expected in cases:
            with self.subTest(patterns=patterns):
                self.assertEqual(s3_utils.filter_allow(self.PATHS, patterns), expected)

    def test_filter_ignore(self):
        cases = [
            (["*.safetensors"], ["config.json", "README.md"]),
            (["*.json", "*.md"], ["model-1.safetensors", "dir/model-2.safetensors"]),
            (["*.bin"], self.PATHS),
            ([], self.PATHS),
        ]
        for patterns, expected in cases:
            with self.subTest(patterns=patterns):
                self.assertEqual(s3_utils.filter_ignore(self.PATHS, patterns), expected)

    def test_filters_keep_input_order_and_accept_no_paths(self):
        paths = ["b.json", "a.json", "c.json"]
        self.assertEqual(s3_utils.filter_allow(paths, ["*.json"]), paths)
        self.assertEqual(s3_utils.filter_allow([], ["*"]), [])
        self.assertEqual(s3_utils.filter_ignore([], ["*"]), [])


class TestRemovePrefix(unittest.TestCase):
    def test_removeprefix(self):
        cases = [
            ("s3://bucket/key", "s3://", "bucket/key"),
            ("s3://bucket/key", "gs://", "s3://bucket/key"),
            ("s3://", "s3://", ""),
            ("bucket/key", "", "bucket/key"),
            ("", "s3://", ""),
            ("S3://bucket", "s3://", "S3://bucket"),
            ("s3://s3://key", "s3://", "s3://key"),
        ]
        for s, prefix, expected in cases:
            with self.subTest(s=s, prefix=prefix):
                self.assertEqual(s3_utils.removeprefix(s, prefix), expected)


class TestMissingBackends(unittest.TestCase):
    def test_get_module_returns_none_for_a_missing_package(self):
        self.assertIsNone(s3_utils.get_module("no_such_package_xyz", "no_such_package_xyz.files"))

    def test_glob_raises_import_error_when_the_backend_is_missing(self):
        for helper, getter, args in [
            (s3_utils.s3_glob, "get_s3_files_module", ("s3://bucket/",)),
            (s3_utils.gcs_glob, "get_gcs_files_module", ("gs://bucket/",)),
            (s3_utils.azure_glob, "get_azure_files_module", ("az://container/",)),
        ]:
            with self.subTest(helper=helper.__name__), patch.object(s3_utils, getter, return_value=None):
                with self.assertRaises(ImportError):
                    helper(*args)


if __name__ == "__main__":
    unittest.main()
