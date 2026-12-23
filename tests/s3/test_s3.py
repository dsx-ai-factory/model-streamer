# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-License-Identifier: Apache-2.0

import datetime
import http.server
import json
import shutil
import ssl
import subprocess
import sys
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
    An https credential endpoint, as set with AWS_CONTAINER_CREDENTIALS_FULL_URI. It answers with the
    given keys and records the Authorization header of every request. Its certificate is signed by a
    CA created for it, in `ca_file`, which no system certificate file contains.
    """
    def __init__(self, directory, access_key, secret_key):
        def openssl(*args):
            subprocess.run(["openssl", *args], cwd=directory, check=True, capture_output=True)

        openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=test-ca",
                "-keyout", "ca.key", "-out", "ca.pem")
        openssl("req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost",
                "-keyout", "endpoint.key", "-out", "endpoint.csr")
        with open(os.path.join(directory, "endpoint.ext"), "w") as f:
            f.write("subjectAltName=DNS:localhost")
        openssl("x509", "-req", "-in", "endpoint.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
                "-days", "1", "-extfile", "endpoint.ext", "-out", "endpoint.pem")

        self.ca_file = os.path.join(directory, "ca.pem")
        self.tokens = []
        tokens = self.tokens

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                tokens.append(self.headers.get("Authorization"))
                expiration = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)
                body = json.dumps({
                    "AccessKeyId": access_key,
                    "SecretAccessKey": secret_key,
                    # SeaweedFS refuses a session token it did not issue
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
        context.load_cert_chain(os.path.join(directory, "endpoint.pem"), os.path.join(directory, "endpoint.key"))
        self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
        self.url = f"https://localhost:{self._server.server_address[1]}/credentials"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


class TestS3CredentialEndpointCaFile(unittest.TestCase):
    """
    The CA file (AWS_CA_BUNDLE, or ca_bundle of the profile) is trusted by the credential requests too,
    not only by the S3 requests (issue #407): credentials come from an https credential endpoint whose
    CA is only in that file.

    Every read runs in a new process, so that no credentials of an earlier read are left.
    """
    DIRECTORY = "credential-endpoint"
    TOKEN = "credential-endpoint-token"

    READ_FAILED = 2

    # Exits with 0 when the tensors read from S3 equal those of the local file, and with READ_FAILED
    # when the read itself fails
    READER = """
import sys
from safetensors.torch import safe_open
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from tests.safetensors.comparison import tensor_maps_are_equal

uri, path, read_failed = sys.argv[1:]
our = {}
try:
    with SafetensorsStreamer() as streamer:
        streamer.stream_file(uri, None, "cpu")
        for name, tensor in streamer.get_tensors():
            our[name] = tensor.clone()
except Exception as e:
    print(e, file=sys.stderr)
    sys.exit(int(read_failed))
their = {}
with safe_open(path, framework="pt", device="cpu") as f:
    for name in f.keys():
        their[name] = f.get_tensor(name)
equal, message = tensor_maps_are_equal(our, their)
sys.exit(0 if equal else message)
"""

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

    def _read(self, **extra):
        # Without the AWS settings of the caller, such as static keys, a profile, a web identity or an
        # ECS credential URI, which all come before the endpoint in the credential chain, the endpoint
        # is the only source of credentials
        kept = ("AWS_ENDPOINT_URL", "AWS_EC2_METADATA_DISABLED", "AWS_REGION", "AWS_DEFAULT_REGION")
        environment = {
            name: value for name, value in os.environ.items()
            if not name.startswith("AWS_") or name in kept
        }
        environment.update({
            "AWS_CONTAINER_CREDENTIALS_FULL_URI": self.endpoint.url,
            "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE": self.token_file,
            "AWS_CONFIG_FILE": os.path.join(self.temp_dir, "no-config"),
            "AWS_SHARED_CREDENTIALS_FILE": os.path.join(self.temp_dir, "no-credentials"),
            "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
            **extra,
        })
        self.endpoint.tokens.clear()
        # Not in the directory of the tests, where the safetensors package of the tests would hide
        # the installed one
        return subprocess.run(
            [sys.executable, "-c", self.READER,
             f"s3://{self.bucket}/{self.DIRECTORY}/model.safetensors", self.file_path, str(self.READ_FAILED)],
            cwd=self.temp_dir, env=environment, capture_output=True, text=True, timeout=300)

    def test_read_with_ca_file_in_environment(self):
        result = self._read(AWS_CA_BUNDLE=self.endpoint.ca_file)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.TOKEN, self.endpoint.tokens)

    def test_read_with_ca_file_in_profile(self):
        config_file = os.path.join(self.temp_dir, "config")
        with open(config_file, "w") as f:
            f.write(f"[default]\nca_bundle = {self.endpoint.ca_file}\n")
        result = self._read(AWS_CONFIG_FILE=config_file)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.TOKEN, self.endpoint.tokens)

    def test_read_fails_without_ca_file(self):
        # Nothing but the CA file makes the reads above work
        result = self._read()
        self.assertEqual(result.returncode, self.READ_FAILED, result.stderr)
        self.assertEqual(self.endpoint.tokens, [])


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
    env = dict(os.environ, RUNAI_STREAMER_S3_ZERO_COPY="1" if zero_copy else "0",
               RUNAI_STREAMER_LOG_LEVEL="INFO", RUNAI_STREAMER_LOG_TO_STDERR="1",
               PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
    # Not in the directory of the tests, where the safetensors package of the tests would hide the installed one.
    result = subprocess.run([sys.executable, "-c", script], cwd=os.path.dirname(out_path),
                             env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, "zero_copy=%s subprocess failed:\n%s" % (zero_copy, result.stderr)
    return result.stderr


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

        disabled_log = "S3 zero-copy downloads disabled (RUNAI_STREAMER_S3_ZERO_COPY=0)"
        copy_path = os.path.join(self.temp_dir, "copy.safetensors")
        zero_copy_path = os.path.join(self.temp_dir, "zero_copy.safetensors")
        copy_stderr = _stream_to_file_in_subprocess(url, copy_path, zero_copy=False)
        zero_copy_stderr = _stream_to_file_in_subprocess(url, zero_copy_path, zero_copy=True)
        self.assertIn(disabled_log, copy_stderr, "legacy-copy subprocess did not log taking that path")
        self.assertNotIn(disabled_log, zero_copy_stderr, "zero-copy subprocess unexpectedly took the legacy path")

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


class TestS3ProcessExit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = SeaweedFSServer()
        cls.server.wait_for_startup()
        cls.temp_dir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.temp_dir, ignore_errors=True)
        cls.file_path = os.path.join(cls.temp_dir, "exit.bin")
        with open(cls.file_path, "wb") as source:
            source.write(b"x" * (8 * 1024 * 1024))
        cls.server.upload_file(os.getenv("AWS_BUCKET"), "process-exit", cls.file_path)
        cls.url = f"s3://{os.getenv('AWS_BUCKET')}/process-exit/exit.bin"

    def _exit_without_ending_streamers(self, mode):
        script = """
import ctypes
import sys
from runai_model_streamer.libstreamer.libstreamer import runai_start, runai_end, runai_request, runai_response

url, mode = sys.argv[1:]
libc = ctypes.CDLL(None)
libc.malloc.argtypes = [ctypes.c_size_t]
libc.malloc.restype = ctypes.c_void_p
size = 8 * 1024 * 1024
handles = [runai_start() for _ in range(2 if mode == "mixed" else 1)]
for handle in handles:
    # Native allocations stay valid through interpreter finalization and native exit cleanup.
    destination = libc.malloc(size)
    assert destination
    runai_request(handle, [url], [1], [0], [size], [destination])
    response = runai_response(handle, timeout_ms=10000)
    assert response is not None and response[0] == 0, response
    assert ctypes.string_at(destination, size) == b"x" * size
    if mode == "pending":
        for _ in range(8):
            destination = libc.malloc(size)
            assert destination
            runai_request(handle, [url], [1], [0], [size], [destination])
if mode == "mixed":
    runai_end(handles[0])
"""
        environment = dict(os.environ,
                           AWS_EC2_METADATA_DISABLED="true",
                           PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
        result = subprocess.run([sys.executable, "-c", script, self.url, mode],
                                cwd=self.temp_dir, env=environment,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exit_after_completed_read(self):
        self._exit_without_ending_streamers("complete")

    def test_exit_with_unconsumed_reads(self):
        self._exit_without_ending_streamers("pending")

    def test_exit_with_one_streamer_ended(self):
        self._exit_without_ending_streamers("mixed")
