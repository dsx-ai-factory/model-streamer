# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Dustin Luong
# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import concurrent.futures
import tempfile
import threading
import unittest
from unittest.mock import patch, MagicMock
import runai_model_streamer_gcs.files.files as files


class TestFiles(unittest.TestCase):
    def test_filter_allow(self):
        res = files._filter_allow(
            ["test_file1.txt1", "test_file2.txt2", "test_file3.txt3"],
            patterns=["*.txt2"]
        )
        self.assertEqual(res, ["test_file2.txt2"])

    def test_filter_allow_full_path(self):
        res = files._filter_allow(
            ["test_file1.txt1", "dir/test_file2.txt2", "test_file3.txt3"],
            patterns=["*.txt2"]
        )
        self.assertEqual(res, ["dir/test_file2.txt2"])

    def test_filter_ignore(self):
        res = files._filter_ignore(
            ["test_file1.txt1", "test_file2.txt2", "test_file3.txt3"],
            patterns=["*.txt2"]
        )
        self.assertEqual(res, ["test_file1.txt1", "test_file3.txt3"])

    def test_removeprefix(self):
        res = files.removeprefix("test_prefix_string", "test_prefix_")
        self.assertEqual(res, "string")

    def test_removeprefix_no(self):
        res = files.removeprefix("test_prefix_string", "test_suffix_")
        self.assertEqual(res, "test_prefix_string")


class TestSafeDestinationPath(unittest.TestCase):
    def setUp(self):
        self.dst = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dst, ignore_errors=True)

    def test_allows_valid_nested_path(self):
        result = files._safe_destination_path(
            self.dst, "models/llama/", "models/llama/subdir/config.json")
        self.assertEqual(
            result, os.path.realpath(os.path.join(self.dst, "subdir/config.json")))

    def test_allows_valid_top_level_path(self):
        result = files._safe_destination_path(
            self.dst, "models/llama/", "models/llama/config.json")
        self.assertEqual(
            result, os.path.realpath(os.path.join(self.dst, "config.json")))

    def test_rejects_traversal_object_name(self):
        with self.assertRaises(ValueError):
            files._safe_destination_path(
                self.dst, "models/llama/",
                "models/llama/../../../../etc/cron.d/malicious")

    def test_rejects_traversal_object_name_not_matching_base_dir(self):
        with self.assertRaises(ValueError):
            files._safe_destination_path(
                self.dst, "models/llama/", "../../etc/passwd")

    def test_rejects_sibling_prefix_collision(self):
        # base_dir "models/llama" (no trailing slash) is a plain string prefix
        # of "models/llama_backup/...", but it's a different, unrelated key.
        with self.assertRaises(ValueError):
            files._safe_destination_path(
                self.dst, "models/llama", "models/llama_backup/weights.bin")

    def test_rejects_object_name_unrelated_to_base_dir(self):
        with self.assertRaises(ValueError):
            files._safe_destination_path(
                self.dst, "models/llama/", "other/path/secret.txt")

    def test_allows_top_level_key_when_base_dir_is_empty(self):
        # base_dir is "" when pulling from the root of a bucket (no prefix).
        result = files._safe_destination_path(self.dst, "", "config.json")
        self.assertEqual(result, os.path.realpath(os.path.join(self.dst, "config.json")))

    def test_allows_leading_slash_object_key_when_base_dir_is_empty(self):
        # A key with a literal leading "/" is unusual but valid; os.path.join
        # would otherwise treat it as absolute and discard dst entirely.
        result = files._safe_destination_path(self.dst, "", "/config.json")
        self.assertEqual(result, os.path.realpath(os.path.join(self.dst, "config.json")))

    def test_allows_double_slash_at_prefix_boundary(self):
        # A doubled "/" right where base_dir ends leaves a leading "/" on the
        # remainder after the prefix is stripped off.
        result = files._safe_destination_path(
            self.dst, "models/llama/", "models/llama//config.json")
        self.assertEqual(result, os.path.realpath(os.path.join(self.dst, "config.json")))


class TestPullFilesTraversalRegression(unittest.TestCase):
    """Exercises the real pull_files() loop end-to-end, with only the SDK
    boundary (_create_client/list_files/download_to_filename) mocked, so
    this keeps failing if a future change stops wiring
    _safe_destination_path into the download loop.

    Not run against a real backend: fake-gcs-server itself builds its local
    storage path from the raw object key without sanitizing it, so a blob
    named with ".." segments gets written outside its own data directory
    at upload time -- before pull_files() is ever involved -- making a
    real-emulator reproduction indistinguishable from the emulator's own
    (unrelated) bug.
    """
    def setUp(self):
        self.dst = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dst, ignore_errors=True)

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_pull_files_rejects_traversal_key_and_writes_nothing(
            self, mock_list_files, mock_create_client):
        mock_gcs = MagicMock()
        mock_create_client.return_value = mock_gcs
        malicious_key = "models/llama/" + ("../" * 12) + "tmp/pwned"
        mock_list_files.return_value = ("bucket", "models/llama/", [malicious_key])

        with self.assertRaises(ValueError):
            files.pull_files("gs://bucket/models/llama/", self.dst)

        mock_gcs.bucket.return_value.blob.return_value.download_to_filename.assert_not_called()
        self.assertEqual(os.listdir(self.dst), [])

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_pull_files_downloads_valid_nested_key(
            self, mock_list_files, mock_create_client):
        mock_gcs = MagicMock()
        mock_create_client.return_value = mock_gcs
        mock_list_files.return_value = (
            "bucket", "models/llama/", ["models/llama/subdir/config.json"])

        def fake_download_to_filename(destination_file):
            with open(destination_file, "wb") as f:
                f.write(b"content")
        mock_gcs.bucket.return_value.blob.return_value.download_to_filename.side_effect = (
            fake_download_to_filename)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertTrue(os.path.exists(os.path.join(self.dst, "subdir", "config.json")))
        mock_gcs.get_bucket.assert_not_called()

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_pull_files_creates_bucket_handle_once_without_get_bucket(
            self, mock_list_files, mock_create_client):
        mock_gcs = MagicMock()
        mock_create_client.return_value = mock_gcs
        mock_list_files.return_value = (
            "bucket", "models/llama/",
            ["models/llama/config.json", "models/llama/tokenizer.json"])

        def fake_download_to_filename(destination_file):
            with open(destination_file, "wb") as f:
                f.write(b"content")
        mock_gcs.bucket.return_value.blob.return_value.download_to_filename.side_effect = (
            fake_download_to_filename)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        mock_gcs.bucket.assert_called_once_with("bucket")
        self.assertEqual(mock_gcs.bucket.return_value.blob.call_count, 2)
        mock_gcs.get_bucket.assert_not_called()

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_pull_files_downloads_deeply_nested_key(
            self, mock_list_files, mock_create_client):
        mock_gcs = MagicMock()
        mock_create_client.return_value = mock_gcs
        mock_list_files.return_value = (
            "bucket", "models/llama/", ["models/llama/a/b/c/deep.safetensors"])

        def fake_download_to_filename(destination_file):
            with open(destination_file, "wb") as f:
                f.write(b"content")
        mock_gcs.bucket.return_value.blob.return_value.download_to_filename.side_effect = (
            fake_download_to_filename)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertTrue(os.path.exists(os.path.join(self.dst, "a", "b", "c", "deep.safetensors")))


class TestListFilesBucketHandle(unittest.TestCase):
    def test_list_files_does_not_call_get_bucket(self):
        mock_gcs = MagicMock()
        blob = MagicMock()
        blob.name = "models/llama/config.json"
        mock_gcs.bucket.return_value.list_blobs.return_value = [blob]

        bucket_name, prefix, paths = files.list_files(
            mock_gcs, "gs://bucket/models/llama/", recursive=True)

        self.assertEqual(
            (bucket_name, prefix, paths),
            ("bucket", "models/llama/", ["models/llama/config.json"]))
        mock_gcs.bucket.assert_called_once_with("bucket")
        mock_gcs.get_bucket.assert_not_called()



class TestPullFilesConcurrency(unittest.TestCase):
    def setUp(self):
        self.dst = tempfile.mkdtemp()
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.downloaded = []
        # Set once two downloads overlap; each download waits for it (bounded),
        # so the overlap doesn't depend on how long a fake download takes.
        self.overlapped = threading.Event()

    def tearDown(self):
        shutil.rmtree(self.dst, ignore_errors=True)

    def _fake_bucket(self, mock_create_client, fail_key=None, hold=None):
        mock_gcs = MagicMock()
        mock_create_client.return_value = mock_gcs

        def make_blob(key):
            def download_to_filename(destination_file):
                if key == fail_key:
                    raise RuntimeError(f"download failed: {key}")
                with self.lock:
                    self.in_flight += 1
                    self.peak = max(self.peak, self.in_flight)
                    if self.in_flight >= 2:
                        self.overlapped.set()
                try:
                    self.overlapped.wait(timeout=0.5)
                    if hold is not None and not hold.wait(timeout=10):
                        raise AssertionError("held download was never released")
                    with open(destination_file, "wb") as f:
                        f.write(key.encode())
                    with self.lock:
                        self.downloaded.append(key)
                finally:
                    with self.lock:
                        self.in_flight -= 1
            blob = MagicMock()
            blob.download_to_filename.side_effect = download_to_filename
            return blob
        mock_gcs.bucket.return_value.blob.side_effect = make_blob
        return mock_gcs

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_downloads_concurrently_within_bound(self, mock_list_files, mock_create_client):
        keys = [f"models/llama/model-{i:05d}.safetensors" for i in range(20)]
        keys += ["models/llama/config.json", "models/llama/tok/tokenizer.json"]
        mock_list_files.return_value = ("bucket", "models/llama/", keys)
        self._fake_bucket(mock_create_client)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertGreater(self.peak, 1)
        self.assertLessEqual(self.peak, files._MAX_CONCURRENT_DOWNLOADS)
        self.assertEqual(sorted(self.downloaded), sorted(keys))
        written = sorted(
            os.path.relpath(os.path.join(root, name), self.dst)
            for root, _, names in os.walk(self.dst) for name in names)
        self.assertEqual(written, sorted(k[len("models/llama/"):] for k in keys))
        for key in keys:
            with open(os.path.join(self.dst, key[len("models/llama/"):]), "rb") as f:
                self.assertEqual(f.read(), key.encode())

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_single_file_uses_one_worker(self, mock_list_files, mock_create_client):
        mock_list_files.return_value = ("bucket", "models/llama/", ["models/llama/config.json"])
        self._fake_bucket(mock_create_client)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertEqual(self.peak, 1)
        self.assertEqual(self.downloaded, ["models/llama/config.json"])

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_failed_download_raises_and_cancels_queued(self, mock_list_files, mock_create_client):
        keys = [f"models/llama/model-{i:05d}.safetensors" for i in range(20)]
        mock_list_files.return_value = ("bucket", "models/llama/", keys)
        # Running downloads are held until pull_files has cancelled every
        # future, so the queued ones can't start before they are cancelled.
        hold = threading.Event()
        self._fake_bucket(mock_create_client, fail_key=keys[3], hold=hold)
        cancelled = []
        original_cancel = concurrent.futures.Future.cancel

        def cancel(future):
            result = original_cancel(future)
            cancelled.append(future)
            if len(cancelled) == len(keys):
                hold.set()
            return result

        with patch.object(concurrent.futures.Future, "cancel", autospec=True, side_effect=cancel):
            with self.assertRaisesRegex(RuntimeError, "model-00003"):
                files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertTrue(hold.is_set())
        self.assertNotIn(keys[3], self.downloaded)
        self.assertLessEqual(len(self.downloaded), files._MAX_CONCURRENT_DOWNLOADS)

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_interrupt_cancels_queued(self, mock_list_files, mock_create_client):
        keys = [f"models/llama/model-{i:05d}.safetensors" for i in range(20)]
        mock_list_files.return_value = ("bucket", "models/llama/", keys)
        hold = threading.Event()
        self._fake_bucket(mock_create_client, hold=hold)
        cancelled = []
        original_cancel = concurrent.futures.Future.cancel

        def cancel(future):
            result = original_cancel(future)
            cancelled.append(future)
            if len(cancelled) == len(keys):
                hold.set()
            return result

        def interrupted(futures):
            # Ctrl-C reaches the waiting thread before any download finishes.
            raise KeyboardInterrupt
            yield  # pragma: no cover

        with patch.object(concurrent.futures.Future, "cancel", autospec=True, side_effect=cancel), \
                patch.object(files.concurrent.futures, "as_completed", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertTrue(hold.is_set())
        self.assertLessEqual(len(self.downloaded), files._MAX_CONCURRENT_DOWNLOADS)

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_keys_with_same_destination_download_once(self, mock_list_files, mock_create_client):
        keys = ["models/llama/config.json", "models/llama//config.json",
                "models/llama/model.safetensors"]
        mock_list_files.return_value = ("bucket", "models/llama/", keys)
        self._fake_bucket(mock_create_client)

        files.pull_files("gs://bucket/models/llama/", self.dst)

        self.assertEqual(sorted(self.downloaded),
                         ["models/llama//config.json", "models/llama/model.safetensors"])
        with open(os.path.join(self.dst, "config.json"), "rb") as f:
            self.assertEqual(f.read(), b"models/llama//config.json")

    @patch("runai_model_streamer_gcs.files.files._create_client")
    @patch("runai_model_streamer_gcs.files.files.list_files")
    def test_traversal_key_rejected_before_any_download(self, mock_list_files, mock_create_client):
        keys = ["models/llama/config.json", "models/llama/model.safetensors",
                "models/llama/" + ("../" * 12) + "tmp/pwned"]
        mock_list_files.return_value = ("bucket", "models/llama/", keys)
        mock_gcs = self._fake_bucket(mock_create_client)

        with self.assertRaises(ValueError):
            files.pull_files("gs://bucket/models/llama/", self.dst)

        mock_gcs.bucket.return_value.blob.assert_not_called()
        self.assertEqual(self.downloaded, [])
        self.assertEqual(os.listdir(self.dst), [])


if __name__ == "__main__":
    unittest.main()
