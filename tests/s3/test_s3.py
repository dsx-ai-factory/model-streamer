# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import os
import time
import boto3
from unittest.mock import patch

from botocore.exceptions import NoCredentialsError, ClientError, EndpointConnectionError
from safetensors.torch import safe_open

from tests.cases.interface import ObjectStoreBackend
from tests.cases.testcases import compatibility_test_cases, list_files_test_cases
from tests.safetensors.generator import create_random_safetensors
from tests.safetensors.comparison import tensor_maps_are_equal
from runai_model_streamer.safetensors_streamer.safetensors_streamer import (
    SafetensorsStreamer,
    list_safetensors,
    pull_files,
)
RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR = "RUNAI_STREAMER_S3_UNSIGNED"


def _pid_alive(pid):
    # Signal 0: existence check only, POSIX guarantees no signal is actually sent.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SeaweedFSServer(ObjectStoreBackend):
    def __init__(self):
        self.url = os.getenv("AWS_ENDPOINT_URL")
        self.key = os.getenv("AWS_ACCESS_KEY_ID")
        self.password = os.getenv("AWS_SECRET_ACCESS_KEY")

    def wait_for_startup(self, timeout=30):
        print("Waiting for SeaweedFS server to be up and running.")
        start_time = time.time()
        weed_pid = os.getenv("WEED_PID")
        weed_pid = int(weed_pid) if weed_pid else None
        s3_client = boto3.client(
            "s3",
            endpoint_url=self.url,
            aws_access_key_id=self.key,
            aws_secret_access_key=self.password
        )
        while time.time() - start_time < timeout:
            if weed_pid is not None and not _pid_alive(weed_pid):
                raise RuntimeError(
                    f"weed process (pid {weed_pid}) exited before the S3 endpoint became ready."
                )
            try:
                s3_client.list_buckets()
                print("SeaweedFS server is up and running.")
                return
            except (ClientError, NoCredentialsError, EndpointConnectionError):
                time.sleep(0.5)
        raise TimeoutError(f"SeaweedFS server failed to start within {timeout} seconds.")

    def upload_file(self, bucket, directory, file):
        s3_client = boto3.client(
            's3',
            endpoint_url=self.url,
            aws_access_key_id=self.key,
            aws_secret_access_key=self.password
        )
        s3_client.upload_file(file, bucket, os.path.join(directory, os.path.basename(file)))

TestS3ompatibility = compatibility_test_cases(
    backend_class = SeaweedFSServer,
    scheme = "s3",
    bucket_name = os.getenv("AWS_BUCKET")
)

TestS3ListFiles = list_files_test_cases(
    backend_class = SeaweedFSServer,
    scheme = "s3",
    bucket_name = os.getenv("AWS_BUCKET")
)


class TestS3UnsignedPublicBucket(unittest.TestCase):
    PUBLIC_BUCKET = "public-test-bucket"

    @classmethod
    def setUpClass(cls):
        cls.server = SeaweedFSServer()
        cls.server.wait_for_startup()
        cls.temp_dir = tempfile.mkdtemp()

        s3_admin = boto3.client(
            "s3",
            endpoint_url=cls.server.url,
            aws_access_key_id=cls.server.key,
            aws_secret_access_key=cls.server.password,
        )
        try:
            s3_admin.create_bucket(Bucket=cls.PUBLIC_BUCKET)
        except ClientError as e:
            if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
                raise

        s3_admin.put_bucket_policy(
            Bucket=cls.PUBLIC_BUCKET,
            Policy=json.dumps({
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": "*",
                    "Action": ["s3:GetObject", "s3:ListBucket"],
                    "Resource": [
                        f"arn:aws:s3:::{cls.PUBLIC_BUCKET}",
                        f"arn:aws:s3:::{cls.PUBLIC_BUCKET}/*"
                    ]
                }]
            })
        )

        cls.file_path = create_random_safetensors(cls.temp_dir)
        cls.server.upload_file(cls.PUBLIC_BUCKET, "", cls.file_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir)

    def test_list_safetensors_unsigned(self):
        with patch.dict(os.environ, {RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "1"}):
            result = list_safetensors(f"s3://{self.PUBLIC_BUCKET}/")
        self.assertIn(f"s3://{self.PUBLIC_BUCKET}/model.safetensors", result)

    def test_pull_files_unsigned(self):
        pull_dir = tempfile.mkdtemp()
        try:
            with patch.dict(os.environ, {RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "1"}):
                pull_files(f"s3://{self.PUBLIC_BUCKET}/", pull_dir, allow_pattern=["*.safetensors"])
            self.assertIn("model.safetensors", os.listdir(pull_dir))
        finally:
            shutil.rmtree(pull_dir)

    def test_stream_file_unsigned(self):
        our = {}
        with patch.dict(os.environ, {RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR: "1"}):
            with SafetensorsStreamer() as streamer:
                streamer.stream_file(f"s3://{self.PUBLIC_BUCKET}/model.safetensors", None, "cpu")
                for name, tensor in streamer.get_tensors():
                    our[name] = tensor

        their = {}
        with safe_open(self.file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                their[name] = f.get_tensor(name)

        equal, message = tensor_maps_are_equal(our, their)
        if not equal:
            self.fail(f"Tensor mismatch: {message}")


class TestS3SpecificEndpointUrl(unittest.TestCase):
    """
    AWS_ENDPOINT_URL_S3 (issue #83): the S3-only endpoint override takes precedence over the global
    AWS_ENDPOINT_URL, which in the AWS SDKs applies to every service (e.g. STS for IRSA credentials).
    """
    DIRECTORY = "endpoint-url-s3"
    # Nothing listens here: S3 reads sent to it fail, so a test only passes if they go to AWS_ENDPOINT_URL_S3
    UNREACHABLE_ENDPOINT = "http://127.0.0.2:1"

    @classmethod
    def setUpClass(cls):
        cls.server = SeaweedFSServer()
        cls.server.wait_for_startup()
        cls.bucket = os.getenv("AWS_BUCKET")
        cls.temp_dir = tempfile.mkdtemp()
        cls.file_path = create_random_safetensors(cls.temp_dir)
        cls.server.upload_file(cls.bucket, cls.DIRECTORY, cls.file_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir)

    def _stream_and_compare(self):
        our = {}
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(f"s3://{self.bucket}/{self.DIRECTORY}/model.safetensors", None, "cpu")
            for name, tensor in streamer.get_tensors():
                our[name] = tensor

        their = {}
        with safe_open(self.file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                their[name] = f.get_tensor(name)

        equal, message = tensor_maps_are_equal(our, their)
        if not equal:
            self.fail(f"Tensor mismatch: {message}")

    def test_s3_specific_endpoint_takes_precedence_over_global(self):
        # The exact scenario of the issue: both variables set, S3 must use AWS_ENDPOINT_URL_S3 and leave
        # AWS_ENDPOINT_URL to the other services
        with patch.dict(os.environ, {
            "AWS_ENDPOINT_URL_S3": self.server.url,
            "AWS_ENDPOINT_URL": self.UNREACHABLE_ENDPOINT,
        }):
            self._stream_and_compare()

    def test_s3_specific_endpoint_only(self):
        # Issue #46: AWS_ENDPOINT_URL unset so that STS keeps its own endpoint, AWS_ENDPOINT_URL_S3 alone
        # must still route S3 reads to the custom endpoint
        with patch.dict(os.environ, {"AWS_ENDPOINT_URL_S3": self.server.url}):
            os.environ.pop("AWS_ENDPOINT_URL", None)  # restored by patch.dict
            self._stream_and_compare()


def _stream_to_file_in_subprocess(url, out_path, zero_copy):
    """Stream url to a safetensors file at out_path, in a fresh process with RUNAI_STREAMER_S3_ZERO_COPY set
    explicitly. A fresh process, not an env change in this one, because S3Client is pooled process-wide
    (common/client_mgr) by credentials/endpoint only, and reads RUNAI_STREAMER_S3_ZERO_COPY once at
    construction - flipping the variable within one process is not guaranteed to reach a freshly built client."""
    script = (
        "import sys\n"
        "from safetensors.torch import save_file\n"
        "from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer\n"
        "with SafetensorsStreamer() as streamer:\n"
        "    streamer.stream_file(%r, None, 'cpu')\n"
        "    save_file(dict(streamer.get_tensors()), %r)\n"
    ) % (url, out_path)
    env = dict(os.environ, RUNAI_STREAMER_S3_ZERO_COPY="1" if zero_copy else "0")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, "zero_copy=%s subprocess failed:\n%s" % (zero_copy, result.stderr)


class TestS3ZeroCopy(unittest.TestCase):
    """RUNAI_STREAMER_S3_ZERO_COPY (#352) only changes how bytes reach the destination buffer (recv_buffer,
    straight from the AWS CRT, vs the response-stream copy), never which bytes. Stream the same object once
    with it off and once with it on, each in its own process (see _stream_to_file_in_subprocess), and compare
    both to the source and to each other."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.server = SeaweedFSServer()
        self.server.wait_for_startup()

    def test_zero_copy_and_the_legacy_copy_path_agree_on_the_same_object(self):
        source_path = create_random_safetensors(self.temp_dir)
        self.server.upload_file(os.getenv("AWS_BUCKET"), "zero-copy", source_path)
        url = f"s3://{os.getenv('AWS_BUCKET')}/zero-copy/model.safetensors"

        copy_path = os.path.join(self.temp_dir, "copy.safetensors")
        zero_copy_path = os.path.join(self.temp_dir, "zero_copy.safetensors")
        _stream_to_file_in_subprocess(url, copy_path, zero_copy=False)
        _stream_to_file_in_subprocess(url, zero_copy_path, zero_copy=True)

        def _load(path):
            tensors = {}
            with safe_open(path, framework="pt", device="cpu") as f:
                for name in f.keys():
                    tensors[name] = f.get_tensor(name)
            return tensors

        source = _load(source_path)
        copy = _load(copy_path)
        zero_copy = _load(zero_copy_path)

        for label, got in (("copy", copy), ("zero_copy", zero_copy)):
            equal, message = tensor_maps_are_equal(got, source)
            if not equal:
                self.fail(f"{label}: {message}")


if __name__ == "__main__":
    unittest.main()
