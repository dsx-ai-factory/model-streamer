# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-License-Identifier: Apache-2.0

import datetime
import http.server
import json
import shutil
import ssl
import subprocess
import tempfile
import threading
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


class CredentialEndpoint:
    """
    HTTPS endpoint that answers every request with the given S3 keys as temporary credentials and
    records the Authorization header it was sent. Its certificate is signed by a CA made for this
    endpoint, written to `ca_file`.
    """
    def __init__(self, directory, access_key, secret_key):
        self.ca_file = os.path.join(directory, "ca.pem")
        self.tokens = []

        def openssl(*args):
            subprocess.run(["openssl", *args], cwd=directory, check=True, capture_output=True)

        openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                "-keyout", "ca.key", "-out", "ca.pem", "-subj", "/CN=credential-endpoint-ca")
        openssl("req", "-newkey", "rsa:2048", "-nodes",
                "-keyout", "server.key", "-out", "server.csr", "-subj", "/CN=localhost")
        with open(os.path.join(directory, "san.cnf"), "w") as f:
            f.write("subjectAltName=DNS:localhost")
        openssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
                "-CAcreateserial", "-days", "1", "-extfile", "san.cnf", "-out", "server.pem")

        tokens = self.tokens

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                tokens.append(self.headers.get("Authorization"))
                expiration = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
                body = json.dumps({
                    "AccessKeyId": access_key,
                    "SecretAccessKey": secret_key,
                    "Token": "",
                    "Expiration": expiration.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(os.path.join(directory, "server.pem"), os.path.join(directory, "server.key"))
        self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
        self.url = f"https://localhost:{self._server.server_address[1]}/credentials"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


class TestS3CredentialEndpoint(unittest.TestCase):
    """
    Credentials from AWS_CONTAINER_CREDENTIALS_FULL_URI (issue #407): the request to an https
    credential endpoint trusts the CA file, so an endpoint signed by a CA that is only in that file
    resolves credentials for the read.
    """
    DIRECTORY = "credential-endpoint"
    TOKEN = "service-account-token"

    @classmethod
    def setUpClass(cls):
        cls.server = SeaweedFSServer()
        cls.server.wait_for_startup()
        cls.bucket = os.getenv("AWS_BUCKET")
        cls.temp_dir = tempfile.mkdtemp()
        cls.file_path = create_random_safetensors(cls.temp_dir)
        cls.server.upload_file(cls.bucket, cls.DIRECTORY, cls.file_path)

        cls.endpoint = CredentialEndpoint(cls.temp_dir, cls.server.key, cls.server.password)
        cls.token_file = os.path.join(cls.temp_dir, "token")
        with open(cls.token_file, "w") as f:
            f.write(cls.TOKEN)

    @classmethod
    def tearDownClass(cls):
        cls.endpoint.stop()
        shutil.rmtree(cls.temp_dir)

    def _stream(self):
        tensors = {}
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(f"s3://{self.bucket}/{self.DIRECTORY}/model.safetensors", None, "cpu")
            for name, tensor in streamer.get_tensors():
                tensors[name] = tensor
        return tensors

    def _endpoint_environment(self, **extra):
        # The static keys of the test environment come first in the credential chain, so they are
        # removed: the endpoint is then the only source of credentials
        environment = patch.dict(os.environ, {
            "AWS_CONTAINER_CREDENTIALS_FULL_URI": self.endpoint.url,
            "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE": self.token_file,
            **extra,
        })
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_CA_BUNDLE"):
            if name not in extra:
                os.environ.pop(name, None)  # restored by patch.dict

    def test_read_with_credentials_from_endpoint_behind_ca_file(self):
        self._endpoint_environment(AWS_CA_BUNDLE=self.endpoint.ca_file)
        self.endpoint.tokens.clear()

        our = self._stream()

        their = {}
        with safe_open(self.file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                their[name] = f.get_tensor(name)
        equal, message = tensor_maps_are_equal(our, their)
        if not equal:
            self.fail(f"Tensor mismatch: {message}")
        self.assertIn(self.TOKEN, self.endpoint.tokens)

    def test_read_fails_without_ca_file(self):
        # Shows that the read above depends on the CA file: nothing else in the environment
        # provides credentials or trusts the endpoint
        self._endpoint_environment()
        self.endpoint.tokens.clear()

        with self.assertRaises(Exception):
            self._stream()
        self.assertEqual(self.endpoint.tokens, [])


if __name__ == "__main__":
    unittest.main()
