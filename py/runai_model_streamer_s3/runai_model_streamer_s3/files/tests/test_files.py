# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Upbound Inc.
# SPDX-License-Identifier: Apache-2.0

import io
import os
import queue
import shutil
import signal
import tempfile
import threading
import unittest
from concurrent.futures import Future
from unittest.mock import patch, MagicMock

import boto3
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from boto3.exceptions import RetriesExceededError
from s3transfer.exceptions import RetriesExceededError as S3TransferRetriesExceededError

import runai_model_streamer_s3.files.files as files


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


def _env_without_unsigned():
    env = os.environ.copy()
    env.pop(files.RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR, None)
    return env


class TestBuildClientConfig(unittest.TestCase):
    def test_unsigned_enabled_when_one(self):
        with patch.dict(os.environ, {files.RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "1"}):
            config = files._build_client_config()
        self.assertIsNotNone(config)
        self.assertEqual(config.signature_version, UNSIGNED)

    def test_unsigned_disabled_when_zero(self):
        with patch.dict(os.environ, {files.RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "0"}):
            config = files._build_client_config()
        sig = config.signature_version if config else None
        self.assertNotEqual(sig, UNSIGNED)

    def test_max_pool_connections_set_when_given(self):
        config = files._build_client_config(max_pool_connections=32)
        self.assertEqual(config.max_pool_connections, 32)

    def test_unsigned_disabled_when_absent(self):
        with patch.dict(os.environ, _env_without_unsigned(), clear=True):
            config = files._build_client_config()
        sig = config.signature_version if config else None
        self.assertNotEqual(sig, UNSIGNED)


class TestBuildS3Client(unittest.TestCase):
    @patch("runai_model_streamer_s3.files.files._build_client_config")
    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_endpoint_and_config_forwarded_for_both_session_paths(
            self, mock_get_credentials, mock_boto3, mock_config):
        for has_session in (False, True):
            for credentials, endpoint in (
                    (files.S3Credentials(endpoint="https://s3.example.com"), "https://s3.example.com"),
                    (files.S3Credentials(endpoint="http://10.1.254.10:9000"), "http://10.1.254.10:9000"),
                    (files.S3Credentials(endpoint="HTTP://localhost:9000"), "HTTP://localhost:9000"),
                    # boto3 requires a scheme; the native client defaults to HTTPS when none is given
                    (files.S3Credentials(endpoint="localhost:9000"), "https://localhost:9000"),
                    (files.S3Credentials(endpoint="10.1.254.10"), "https://10.1.254.10"),
                    # an empty endpoint counts as unset, like in the native client
                    (files.S3Credentials(endpoint=""), None),
                    (files.S3Credentials(), None), (None, None)):
                with self.subTest(has_session=has_session, credentials=credentials):
                    mock_session = MagicMock() if has_session else None
                    mock_get_credentials.return_value = (mock_session, credentials)
                    mock_boto3.reset_mock()
                    mock_get_credentials.reset_mock()
                    result = files._build_s3_client(credentials)
                    client = mock_session.client if has_session else mock_boto3.client
                    mock_get_credentials.assert_called_once_with(credentials)
                    client.assert_called_once_with(
                        "s3", config=mock_config.return_value, endpoint_url=endpoint)
                    self.assertIs(result, client.return_value)
                    if has_session:
                        mock_boto3.client.assert_not_called()

    @patch("runai_model_streamer_s3.files.files._build_client_config")
    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_explicit_credentials_forwarded_without_session(
            self, mock_get_credentials, mock_boto3, mock_config):
        keys = {"aws_access_key_id": "key", "aws_secret_access_key": "secret"}
        # like the native client: key, secret and token only when both key and secret are set
        for credentials, expected in (
                (files.S3Credentials(access_key_id="key", secret_access_key="secret"), keys),
                (files.S3Credentials(access_key_id="key", secret_access_key="secret", session_token="token"),
                 {**keys, "aws_session_token": "token"}),
                (files.S3Credentials(access_key_id="key", secret_access_key="secret", region_name="us-west-2"),
                 {**keys, "region_name": "us-west-2"}),
                (files.S3Credentials(region_name="us-west-2"), {"region_name": "us-west-2"}),
                (files.S3Credentials(access_key_id="key"), {}),
                (files.S3Credentials(secret_access_key="secret"), {}),
                (files.S3Credentials(access_key_id="key", session_token="token"), {}),
                (files.S3Credentials(), {}),
                (None, {})):
            with self.subTest(expected=expected):
                mock_get_credentials.return_value = (None, credentials)
                mock_boto3.reset_mock()
                files._build_s3_client(credentials)
                mock_boto3.client.assert_called_once_with(
                    "s3", config=mock_config.return_value, endpoint_url=None, **expected)

    @patch("runai_model_streamer_s3.files.files._build_client_config")
    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_explicit_credentials_not_forwarded_with_session(
            self, mock_get_credentials, mock_boto3, mock_config):
        # the session already carries the credentials and region
        credentials = files.S3Credentials(access_key_id="key", secret_access_key="secret",
                                          session_token="token", region_name="us-west-2")
        mock_session = MagicMock()
        mock_get_credentials.return_value = (mock_session, credentials)
        files._build_s3_client(credentials)
        mock_session.client.assert_called_once_with(
            "s3", config=mock_config.return_value, endpoint_url=None)
        mock_boto3.client.assert_not_called()

    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_credentials_used_when_unsigned_disabled(self, mock_get_credentials, mock_boto3):
        mock_session = MagicMock()
        mock_get_credentials.return_value = (mock_session, MagicMock())
        with patch.dict(os.environ, {files.RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "0"}):
            files._build_s3_client(None)
        mock_get_credentials.assert_called_once()
        mock_session.client.assert_called_once()
        mock_boto3.client.assert_not_called()

    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_credentials_used_when_unsigned_absent(self, mock_get_credentials, mock_boto3):
        mock_session = MagicMock()
        mock_get_credentials.return_value = (mock_session, MagicMock())
        with patch.dict(os.environ, _env_without_unsigned(), clear=True):
            files._build_s3_client(None)
        mock_get_credentials.assert_called_once()
        mock_session.client.assert_called_once()
        mock_boto3.client.assert_not_called()

    @patch("runai_model_streamer_s3.files.files.boto3")
    @patch("runai_model_streamer_s3.files.files.get_credentials")
    def test_credentials_not_used_when_unsigned_enabled(self, mock_get_credentials, mock_boto3):
        mock_get_credentials.return_value = (None, MagicMock())
        with patch.dict(os.environ, {files.RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "1"}):
            files._build_s3_client(None)
        mock_get_credentials.assert_called_once()
        mock_boto3.client.assert_called_once()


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


# A clean AWS environment, so building a real client never reads the developer's profile or config.
_NO_AWS_CONFIG = {"AWS_CONFIG_FILE": os.devnull, "AWS_SHARED_CREDENTIALS_FILE": os.devnull}

# How long a held download waits before the test gives up on it. pull_files must raise well before this.
GUARD_SECONDS = 30


class StubS3:
    """A real boto3 client whose API calls are served from a dict, so the real transfer manager runs against it.

    A key in `missing` fails with 404. A GetObject of `hold_key` blocks until `release` is set, and a missing
    key's HeadObject first waits until that GetObject has started.
    """
    def __init__(self, objects, missing=(), get_barrier=None, hold_key=None):
        self.objects, self.missing, self.get_barrier, self.hold_key = objects, set(missing), get_barrier, hold_key
        self.release, self.hold_started = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.calls, self.gets_in_flight, self.peak_gets = [], 0, 0
        with patch.dict(os.environ, _NO_AWS_CONFIG, clear=True):
            self.client = boto3.client("s3", region_name="us-east-1",
                                       aws_access_key_id="key", aws_secret_access_key="secret")
        self.client._make_api_call = self._make_api_call

    def _make_api_call(self, operation, params):
        key = params["Key"]
        with self.lock:
            self.calls.append((operation, key))
        if key in self.missing:
            if self.hold_key is not None:
                self.hold_started.wait(GUARD_SECONDS)
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, operation)
        data = self.objects[key]
        if operation == "HeadObject":
            return {"ContentLength": len(data), "ETag": '"etag"'}
        with self.lock:
            self.gets_in_flight += 1
            self.peak_gets = max(self.peak_gets, self.gets_in_flight)
        try:
            if self.get_barrier is not None:
                self.get_barrier.wait()
            if key == self.hold_key:
                self.hold_started.set()
                self.release.wait(GUARD_SECONDS)
            first, _, last = params.get("Range", "bytes=0-")[len("bytes="):].partition("-")
            data = data[int(first):int(last) + 1 if last else None]
            return {"Body": StreamingBody(io.BytesIO(data), len(data)), "ContentLength": len(data), "ETag": '"etag"'}
        finally:
            with self.lock:
                self.gets_in_flight -= 1


HOLD, SIGINT = "hold", "sigint"


class FakeManager:
    """Stands in for the transfer manager.

    `outcomes` maps a key to an exception it fails with at once, to HOLD to leave it unfinished, or to SIGINT to
    send Ctrl-C to the main thread and leave it unfinished. Other keys get `default`, or finish at once.
    With `slots`, a download() call that the manager would block, because `slots` downloads are unfinished,
    fails the test. When GUARD_SECONDS pass, every unfinished download fails, so a stuck pull_files cannot hang.
    """
    def __init__(self, outcomes=(), default=None, slots=None):
        self.outcomes, self.default, self.slots = dict(outcomes), default, slots
        self.submitted, self.held, self.peak = [], [], 0
        self.exit_exception, self.guard_expired = None, threading.Event()
        self.lock = threading.Lock()
        self._guard = threading.Timer(GUARD_SECONDS, self._expire)
        self._guard.daemon = True

    def __enter__(self):
        self._guard.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exit_exception = exc
        self._guard.cancel()
        return False

    def download(self, bucket, key, fileobj, extra_args=None, subscribers=None):
        future, outcome = Future(), self.outcomes.get(key, self.default)
        with self.lock:
            if self.slots is not None and len(self.held) >= self.slots:
                raise AssertionError(f"download() would block with {len(self.held)} downloads unfinished")
            self.submitted.append(key)
            if outcome in (HOLD, SIGINT):
                self.held.append((future, subscribers))
                self.peak = max(self.peak, len(self.held))
        if outcome == SIGINT:
            threading.Thread(target=signal.pthread_kill, args=(threading.main_thread().ident, signal.SIGINT)).start()
        elif outcome != HOLD:
            self._finish(future, subscribers, outcome)
        return future

    def fail_oldest(self, error):
        with self.lock:
            future, subscribers = self.held.pop(0)
        self._finish(future, subscribers, error)

    def _expire(self):
        self.guard_expired.set()
        with self.lock:
            held, self.held = self.held, []
        for future, subscribers in held:
            self._finish(future, subscribers, AssertionError("pull_files waited for a held download"))

    @staticmethod
    def _finish(future, subscribers, error=None):
        if error is None:
            future.set_result(None)
        else:
            future.set_exception(error)
        for subscriber in subscribers:
            subscriber.on_done(future=future)


def _env_without_concurrency():
    env = os.environ.copy()
    env.pop(files.RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR, None)
    env.pop(files.RUNAI_STREAMER_CONCURRENCY_ENV_VAR, None)
    return env


def _forbidden():
    return ClientError({"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadObject")


class TestPullFiles(unittest.TestCase):
    BASE = "models/llama/"

    def setUp(self):
        self.dst = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dst, ignore_errors=True)
        # The CRT transfer manager bypasses StubS3 and would reach AWS on hosts where boto3 picks it.
        # boto3 before 1.33 has no CRT path and ignores the setting.
        create = files.create_transfer_manager

        def create_classic(client, config, *args, **kwargs):
            config.preferred_transfer_client = "classic"
            return create(client, config, *args, **kwargs)
        classic = patch("runai_model_streamer_s3.files.files.create_transfer_manager", create_classic)
        classic.start()
        self.addCleanup(classic.stop)

    def _pull(self, client, keys, env=None):
        with patch("runai_model_streamer_s3.files.files._build_s3_client", return_value=client) as build_client, \
             patch("runai_model_streamer_s3.files.files.list_files", return_value=("bucket", self.BASE, keys)), \
             patch.dict(os.environ, {**_env_without_concurrency(), **(env or {})}, clear=True):
            files.pull_files("s3://bucket/" + self.BASE, self.dst)
        return build_client

    def _pull_with(self, manager, keys, env=None):
        with patch("runai_model_streamer_s3.files.files.create_transfer_manager", return_value=manager) as create:
            build_client = self._pull(MagicMock(), keys, env)
        return create, build_client

    def _keys(self, count):
        return [f"{self.BASE}model-{i}.safetensors" for i in range(count)]

    def test_no_objects_downloads_nothing(self):
        stub = StubS3({})
        self._pull(stub.client, [])

        self.assertEqual(stub.calls, [])
        self.assertEqual(os.listdir(self.dst), [])

    def test_downloads_every_file_with_its_content(self):
        objects = {f"{self.BASE}{'a/b/' if i % 2 else ''}model-{i}.safetensors": f"content-{i}".encode() * 1000
                   for i in range(20)}
        # One object above the multipart threshold, so it is fetched as ranged parts.
        objects[f"{self.BASE}big.safetensors"] = bytes(range(256)) * (TransferConfig().multipart_threshold // 128)
        self._pull(StubS3(objects).client, list(objects))

        for key, content in objects.items():
            with open(os.path.join(self.dst, key[len(self.BASE):]), "rb") as f:
                self.assertEqual(f.read(), content)

    def test_downloads_run_in_parallel_on_the_shared_threads(self):
        threads = files._BOTO3_TRANSFER_THREADS
        objects = {key: b"x" for key in self._keys(threads * 2)}
        # Every GetObject waits until `threads` of them are in flight, so a serial loop times out here.
        stub = StubS3(objects, get_barrier=threading.Barrier(threads, timeout=GUARD_SECONDS))
        self._pull(stub.client, list(objects))

        self.assertEqual(stub.peak_gets, threads)
        self.assertEqual(len(os.listdir(self.dst)), len(objects))

    def test_failure_raises_only_after_in_flight_requests_return(self):
        held, missing = self._keys(2)
        stub = StubS3({held: b"x"}, missing=[missing], hold_key=held)
        threading.Timer(0.2, stub.release.set).start()

        with self.assertRaises(ClientError) as raised:
            self._pull(stub.client, [held, missing])

        self.assertTrue(stub.release.is_set(), "pull_files raised while a GetObject was still running")
        self.assertEqual(raised.exception.response["Error"]["Code"], "404")
        self.assertFalse(os.path.exists(os.path.join(self.dst, "model-1.safetensors")))

    def test_first_failure_or_ctrl_c_raises_without_waiting_for_held_downloads(self):
        keys = self._keys(50)
        error = _forbidden()
        cases = [("first key fails", keys[0], error, ClientError), ("last key fails", keys[-1], error, ClientError)]
        if hasattr(signal, "pthread_kill") and threading.current_thread() is threading.main_thread():
            cases.append(("Ctrl-C", keys[-1], SIGINT, KeyboardInterrupt))
        for name, key, outcome, expected in cases:
            with self.subTest(name):
                manager = FakeManager({key: outcome}, default=HOLD)

                with self.assertRaises(expected) as raised:
                    self._pull_with(manager, keys)

                self.assertIs(manager.exit_exception, raised.exception, "the manager must see it to cancel the rest")
                self.assertFalse(manager.guard_expired.is_set())
                if expected is ClientError:
                    self.assertIs(raised.exception, error)
                if key == keys[0]:
                    self.assertLess(len(manager.submitted), len(keys), "it raised only after submitting every key")

    def test_failure_while_waiting_for_a_slot_raises_without_blocking_the_manager(self):
        # The CRT manager's download() blocks at 128 unfinished downloads. Every download here stays unfinished
        # until pull_files waits for one, and then one fails.
        manager, error = FakeManager(default=HOLD, slots=128), _forbidden()

        class FailsWhenWaited(queue.Queue):
            def get(self, block=True, timeout=None):
                if block and self.empty():
                    manager.fail_oldest(error)
                return super().get(block, timeout)

        with patch("runai_model_streamer_s3.files.files.queue.Queue", FailsWhenWaited):
            with self.assertRaises(ClientError) as raised:
                self._pull_with(manager, self._keys(300))

        self.assertIs(raised.exception, error)
        self.assertEqual(manager.peak, 128)

    def test_exhausted_retries_raise_the_boto3_error(self):
        keys, cause = self._keys(3), ConnectionError("reset")

        with self.assertRaises(RetriesExceededError) as raised:
            self._pull_with(FakeManager({keys[0]: S3TransferRetriesExceededError(cause)}), keys)

        self.assertIs(raised.exception.last_exception, cause)

    def test_unsafe_keys_download_nothing(self):
        # Mock-only: S3-compatible servers commonly reject ".." in keys at PutObject time.
        for name, bad_keys, message in (
                ("traversal", [self.BASE + ("../" * 12) + "tmp/pwned"], "outside destination"),
                ("same file", [f"{self.BASE}a//config.json", f"{self.BASE}a/config.json"], "both map to")):
            with self.subTest(name):
                with patch("runai_model_streamer_s3.files.files.create_transfer_manager") as create:
                    with self.assertRaisesRegex(ValueError, message):
                        self._pull(MagicMock(), self._keys(3) + bad_keys)

                create.assert_not_called()
                self.assertEqual(os.listdir(self.dst), [])

    def test_transfer_threads_and_connection_pool(self):
        submission = TransferConfig().max_submission_concurrency
        for env, threads in (({}, 10),
                             ({files.RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR: "4"}, 10),
                             ({files.RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR: "64"}, 64)):
            with self.subTest(env=env):
                create, build_client = self._pull_with(FakeManager(), self._keys(1), env)

                self.assertEqual(create.call_args.args[1].max_concurrency, threads)
                self.assertEqual(build_client.call_args.kwargs["max_pool_connections"], threads + submission)


class TestDownloadConcurrency(unittest.TestCase):
    OBJ = files.RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR
    LEGACY = files.RUNAI_STREAMER_CONCURRENCY_ENV_VAR

    def _resolve(self, env):
        with patch.dict(os.environ, {**_env_without_concurrency(), **env}, clear=True):
            return files._download_concurrency()

    def test_resolves_like_the_native_object_storage_concurrency(self):
        for env, expected in (
                ({}, files.DEFAULT_DOWNLOAD_CONCURRENCY),
                ({self.OBJ: "3"}, 3),
                ({self.LEGACY: "5"}, 5),
                ({self.OBJ: "3", self.LEGACY: "5"}, 3),
                ({self.OBJ: "1"}, 1),
                ({self.OBJ: " 8"}, 8),
                ({self.OBJ: "\t\n\v\f\r 8"}, 8),
                ({self.OBJ: "+8"}, 8),
                ({self.LEGACY: " +8"}, 8),
                ({self.OBJ: "008"}, 8),
                ({self.OBJ: str(2**64 - 1)}, files.MAX_DOWNLOAD_CONCURRENCY)):
            with self.subTest(env=env):
                self.assertEqual(self._resolve(env), expected)

    def test_caps_at_the_native_limit(self):
        with self.assertLogs(files._logger, level="WARNING") as logs:
            self.assertEqual(self._resolve({self.OBJ: "5000"}), files.MAX_DOWNLOAD_CONCURRENCY)
        self.assertIn(f"Value 5000 from {self.OBJ} is above the limit of 1024 and is capped to it", logs.output[0])

    def test_rejects_anything_but_a_positive_decimal_integer(self):
        for env, message in (
                ({self.OBJ: "-2"}, f"{self.OBJ}=-2 is negative, and must be a count"),
                ({self.LEGACY: " -1"}, f"{self.LEGACY}= -1 is negative, and must be a count"),
                ({self.OBJ: "abc"}, "Failed parsing string 'abc' as an integer"),
                ({self.OBJ: "8x"}, "Failed parsing string '8x' as an integer"),
                ({self.OBJ: "-0"}, f"{self.OBJ}=-0 is negative, and must be a count"),
                ({self.OBJ: "8 "}, "Failed parsing string '8 ' as an integer"),
                ({self.OBJ: "+ 8"}, "Failed parsing string '+ 8' as an integer"),
                ({self.OBJ: "++8"}, "Failed parsing string '++8' as an integer"),
                ({self.OBJ: "+-8"}, "Failed parsing string '+-8' as an integer"),
                ({self.OBJ: "+"}, "Failed parsing string '+' as an integer"),
                ({self.OBJ: " "}, "Failed parsing string ' ' as an integer"),
                ({self.OBJ: "\u00a08"}, "Failed parsing string '\u00a08' as an integer"),
                ({self.OBJ: "\u0668"}, "Failed parsing string '\u0668' as an integer"),
                ({self.OBJ: str(2**64)}, f"Failed parsing string '{2**64}' as an integer"),
                ({self.OBJ: "1_000"}, "Failed parsing string '1_000' as an integer"),
                ({self.OBJ: "0x10"}, "Failed parsing string '0x10' as an integer"),
                ({self.OBJ: ""}, "Failed parsing string '' as an integer"),
                ({self.OBJ: "0"}, "object storage concurrency must be a positive number"),
                ({self.LEGACY: "00"}, "object storage concurrency must be a positive number")):
            with self.subTest(env=env):
                with self.assertRaises(ValueError) as raised:
                    self._resolve(env)
                self.assertEqual(str(raised.exception), message)


if __name__ == "__main__":
    unittest.main()
