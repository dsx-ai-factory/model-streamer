# SPDX-FileCopyrightText: Copyright (c) 2026 G-Research
# SPDX-License-Identifier: Apache-2.0

"""The group is bound when the streamer is opened, including through the path-rewriting shim."""

import os
import unittest
from unittest.mock import MagicMock, patch

from runai_model_streamer.distributed_streamer.collectives import Collectives
from runai_model_streamer.distributed_streamer.distributed_streamer import DistributedStreamer
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from runai_model_streamer.safetensors_streamer.streamer_mock import StreamerPatcher

FILE_DIR = "test_files"
FILE_NAME = "test.safetensors"
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FILE = os.path.join(LOCAL_DIR, FILE_DIR, FILE_NAME)


class ConstructorBoundGroup(unittest.TestCase):
    def test_ownership_must_be_explicit_and_possible(self):
        shim = StreamerPatcher(local_bucket_path=LOCAL_DIR).create_mock_streamer
        for factory in (SafetensorsStreamer, DistributedStreamer, shim):
            with self.subTest(factory=factory):
                for flag in (True, False):
                    with self.assertRaisesRegex(ValueError, "requires a distribution_group"):
                        factory(own_communicator=flag)
                with self.assertRaisesRegex(TypeError, "bool"):
                    factory(own_communicator="False")
                group = MagicMock(spec=Collectives)
                group.ranks.return_value = [0]
                group.rank.return_value = 0
                with self.assertRaisesRegex(TypeError, "ProcessGroup"):
                    factory(distribution_group=group, own_communicator=True)

    def test_safetensors_and_shim_keep_the_group_across_reads(self):
        patcher = StreamerPatcher(local_bucket_path=LOCAL_DIR)
        remote_file = f"s3://my-fake-bucket/{FILE_DIR}/{FILE_NAME}"
        for factory, path in ((SafetensorsStreamer, LOCAL_FILE), (patcher.create_mock_streamer, remote_file)):
            group = MagicMock(spec=Collectives)
            group.ranks.return_value = [0]
            group.rank.return_value = 0
            with self.subTest(factory=factory), patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1"}):
                with factory(distribution_group=group, own_communicator=False) as streamer:
                    for read, paths in ((streamer.stream_file, path), (streamer.stream_files, [path])):
                        with self.assertRaisesRegex(TypeError, "distribution_group"):
                            read(paths, distribution_group=object())
                        group.ranks.reset_mock()
                        read(paths, is_distributed=True)
                        self.assertTrue(list(streamer.get_tensors()))
                        group.ranks.assert_called_once_with()  # model read, never the header reads
                group.barrier.assert_not_called()  # A singleton reads locally.

    def test_lower_level_read_cannot_replace_the_group_either(self):
        with DistributedStreamer() as streamer:
            with self.assertRaisesRegex(TypeError, "distribution_group"):
                streamer.stream_files([], None, "cpu", True, distribution_group=object())


if __name__ == "__main__":
    unittest.main()
