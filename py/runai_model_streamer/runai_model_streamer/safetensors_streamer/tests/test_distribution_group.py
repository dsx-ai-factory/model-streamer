# SPDX-FileCopyrightText: Copyright (c) 2026 G-Research
# SPDX-License-Identifier: Apache-2.0

"""distribution_group reaches the distributed streamer from both stream methods, through the mock
shim too, and only on the read of the model: the header reads run on every rank alone."""

import inspect
import os
import unittest
from unittest.mock import patch

from runai_model_streamer.distributed_streamer.distributed_streamer import DistributedStreamer
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from runai_model_streamer.safetensors_streamer.streamer_mock import StreamerPatcher

FILE_DIR = "test_files"
FILE_NAME = "test.safetensors"
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FILE = os.path.join(LOCAL_DIR, FILE_DIR, FILE_NAME)
GROUP = object()


class TheGroupReachesTheDistributedStreamer(unittest.TestCase):
    def test_both_stream_methods_take_it(self):
        """What a caller tests for before passing one."""
        for method in (SafetensorsStreamer.stream_file, SafetensorsStreamer.stream_files,
                       StreamerPatcher.MockSafetensorsStreamer.stream_file,
                       StreamerPatcher.MockSafetensorsStreamer.stream_files):
            with self.subTest(method=method.__qualname__):
                self.assertIn("distribution_group", inspect.signature(method).parameters)

    def groups_passed(self, open_streamer, stream):
        """The distribution_group of every DistributedStreamer.stream_files call. The real streamer
        runs without it, since there is no process group here to distribute over."""
        passed = []
        real = DistributedStreamer.stream_files

        def record(streamer, *args, distribution_group=None, **kwargs):
            passed.append(distribution_group)
            return real(streamer, *args, **kwargs)

        with patch.object(DistributedStreamer, "stream_files", record):
            with open_streamer() as streamer:
                stream(streamer)
                names = [name for name, _ in streamer.get_tensors()]
        self.assertTrue(names, "the file was not read")
        return passed

    def assert_only_the_model_read_has_it(self, passed):
        self.assertIs(passed[-1], GROUP)
        self.assertEqual(passed[:-1], [None] * (len(passed) - 1))

    def test_stream_files_passes_it_to_the_model_read(self):
        self.assert_only_the_model_read_has_it(self.groups_passed(
            SafetensorsStreamer,
            lambda streamer: streamer.stream_files([LOCAL_FILE], distribution_group=GROUP)))

    def test_stream_file_passes_it_to_the_model_read(self):
        self.assert_only_the_model_read_has_it(self.groups_passed(
            SafetensorsStreamer,
            lambda streamer: streamer.stream_file(LOCAL_FILE, distribution_group=GROUP)))

    def test_the_mock_shim_passes_it_on(self):
        fake_path = f"s3://my-fake-bucket/{FILE_DIR}/{FILE_NAME}"
        patcher = StreamerPatcher(local_bucket_path=LOCAL_DIR)
        for stream in (
            lambda shim: shim.stream_file(fake_path, None, "cpu", distribution_group=GROUP),
            lambda shim: shim.stream_files([fake_path], None, "cpu", distribution_group=GROUP),
        ):
            self.assert_only_the_model_read_has_it(
                self.groups_passed(patcher.create_mock_streamer, stream))


if __name__ == "__main__":
    unittest.main()
