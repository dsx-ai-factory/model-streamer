# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Microsoft Corporation
# SPDX-License-Identifier: Apache-2.0
"""The calibration helpers that need no Linux, GPU or storage."""
import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import calibration  # noqa: E402
from calibration import azure, disk, memory  # noqa: E402


class CalibrationTest(unittest.TestCase):
    def test_slabs_cover_the_region_once(self):
        for size, parts in ((10 << 20, 3), (64 << 20, 8), (2 << 20, 32), (5 << 20, 1)):
            pieces = memory.slabs(size, parts)
            self.assertEqual(pieces[0][0], 0)
            self.assertEqual(sum(n for _, n in pieces), size)
            for (off, n), (nxt, _) in zip(pieces, pieces[1:]):
                self.assertEqual(off + n, nxt)

    def test_copy_moves_the_bytes(self):
        src, dst = memory.Region(4 << 20), memory.Region(4 << 20)
        src.view[:4] = b"abcd"
        src.view[-4:] = b"wxyz"
        memory.memcpy(dst, src, 2)
        self.assertEqual((bytes(dst.view[:4]), bytes(dst.view[-4:])), (b"abcd", b"wxyz"))

    def test_meter_keeps_every_run_and_the_median_is_the_ceiling(self):
        meter = calibration.Meter(repeats=3)
        with contextlib.redirect_stdout(io.StringIO()):
            meter.record("h2d_pinned", [4.0, 6.0, 5.0])
            meter.rate("host_memcpy_1t", lambda: None, 1 << 30)
        self.assertEqual(meter.raw["h2d_pinned"], [4.0, 6.0, 5.0])
        self.assertEqual(calibration.median_of(meter.raw["h2d_pinned"]), 5.0)
        self.assertEqual(len(meter.raw["host_memcpy_1t"]), 3)
        self.assertIsNone(calibration.median_of([]))

    def test_before_runs_ahead_of_every_timed_repeat(self):
        meter, order = calibration.Meter(repeats=2), []
        with contextlib.redirect_stdout(io.StringIO()):
            meter.rate("disk_buffered_read_cold", lambda: order.append("read"), 1 << 30,
                       before=lambda: order.append("evict"))
        self.assertEqual(order, ["evict", "read"] * 2)

    def test_a_disk_rate_is_the_bytes_over_the_time_fio_counted(self):
        report = {"error": 0, "read": {"io_bytes": 16 << 30, "runtime": 250}}
        self.assertEqual(disk.read_rate(report), 64.0)
        for bad in ({"error": 5, "read": {"io_bytes": 1, "runtime": 1}},
                    {"error": 0, "read": {"io_bytes": 0, "runtime": 0}}):
            with self.assertRaises(RuntimeError):
                disk.read_rate(bad)

    def test_jobs_read_parts_of_existing_files_that_are_their_own(self):
        block = disk.BLOCK
        blocks = lambda parts: [(path, offset // block, size // block) for path, offset, size in parts]
        # one job per file, largest first, and no more of a file than the job's share of the total
        self.assertEqual(blocks(disk.regions({"a": 40 * block, "b": 90 * block, "c": 60 * block}, 2, 16 * block)),
                         [("b", 0, 8), ("c", 0, 8)])
        # fewer files than jobs: a file is shared, and no two jobs read the same bytes
        self.assertEqual(blocks(disk.regions({"a": 100 * block}, 4, 64 * block)),
                         [("a", 0, 16), ("a", 16, 16), ("a", 32, 16), ("a", 48, 16)])
        # a small file is left out when using it would shrink what every job reads
        self.assertEqual(blocks(disk.regions({"a": 100 * block, "b": block, "c": block // 2}, 3, 63 * block)),
                         [("a", 0, 21), ("a", 21, 21), ("a", 42, 21)])
        # files that cannot give every job its share: the jobs read less, and then there are fewer of them
        self.assertEqual(blocks(disk.regions({"a": 20 * block, "b": 20 * block}, 8, 64 * block)),
                         [("b", 0, 5), ("a", 0, 5), ("b", 5, 5), ("a", 5, 5), ("b", 10, 5), ("a", 10, 5),
                          ("b", 15, 5), ("a", 15, 5)])
        self.assertEqual(blocks(disk.regions({"a": 3 * block + 5}, 8, 64 * block)),
                         [("a", 0, 1), ("a", 1, 1), ("a", 2, 1)])
        with self.assertRaises(RuntimeError):
            disk.regions({"a": block - 1}, 8, 64 * block)

    def test_a_directory_with_safetensors_files_is_read_and_never_written(self):
        meter, runs = calibration.Meter(repeats=1), []

        def fio(sections, *options):
            runs.append((sections, options))
            return {"error": 0, "read": {"io_bytes": 1 << 30, "runtime": 1000}}

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model:a.safetensors")
            with open(path, "wb") as f:
                f.truncate(4 * disk.BLOCK)
            os.chmod(d, 0o555)
            try:
                with mock.patch.object(disk, "fio", fio), mock.patch.object(disk, "version", return_value="fio"), \
                        mock.patch.object(disk, "evict", return_value=0), \
                        mock.patch.object(disk, "async_engine", return_value="io_uring"), \
                        mock.patch.object(disk.os, "O_DIRECT", 0, create=True), \
                        contextlib.redirect_stdout(io.StringIO()):
                    how = disk.measure(meter, d, 2, disk.BLOCK)
                self.assertEqual(os.listdir(d), ["model:a.safetensors"])
            finally:
                os.chmod(d, 0o755)
        self.assertEqual(set(meter.raw), {"disk_direct_read_parallel", "disk_direct_read_single",
                                          "disk_buffered_read_cold"})
        # a model whose files are all smaller than one read: nothing is measured, and nothing is written
        small = calibration.Meter(repeats=1)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "tiny.safetensors"), "wb") as f:
                f.truncate(disk.BLOCK - 1)
            with mock.patch.object(disk, "fio", side_effect=AssertionError("fio must not run")), \
                    mock.patch.object(disk, "version", return_value="fio"), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(disk.measure(small, d, 2, disk.BLOCK), {"files": "none"})
            self.assertEqual(os.listdir(d), ["tiny.safetensors"])
        self.assertEqual(small.raw, {})
        self.assertIn("smaller than one 16 MiB read", small.notes[0])
        # a directory that cannot be listed is an error: it is not taken for one without a model, and written
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(disk.os, "listdir", side_effect=OSError(121, "Remote I/O error")), \
                    mock.patch.object(disk, "fio", side_effect=AssertionError("fio must not run")):
                with self.assertRaises(OSError):
                    disk.measure(calibration.Meter(repeats=1), d, 2, disk.BLOCK)
            self.assertEqual(os.listdir(d), [])
        for sections, options in runs:
            self.assertIn("rw=read", options)
            self.assertIn("allow_file_create=0", options)
        sections, options = runs[0]  # the parallel direct read: two jobs, each a part of the one file
        self.assertIn("direct=1", options)
        self.assertIn("ioengine=psync", options)
        self.assertIn("ioengine=io_uring", runs[1][1])  # the same jobs again, with several reads in flight
        self.assertIn(f"iodepth={disk.DEPTH}", runs[1][1])
        self.assertEqual(len(runs), 5)  # two ways for each parallel ceiling, one for the single read
        self.assertEqual(how["files"], "model files")
        self.assertEqual({k: how["disk_direct_read_parallel"][k] for k in ("ioengine", "iodepth", "jobs")},
                         {"ioengine": "psync", "iodepth": 1, "jobs": 2})  # a tie keeps the first way
        self.assertEqual(how["disk_direct_read_single"]["jobs"], 1)
        self.assertEqual([own for _, own in sections],
                         [[f"filename={path.replace(':', chr(92) + ':')}", f"offset={offset}", f"size={disk.BLOCK}"]
                          for offset in (0, disk.BLOCK)])

    def test_the_budget_is_what_is_left_of_the_cgroup_limit(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, n) for n in ("max", "current", "stat")]
            for path, text in zip(paths, ("8000\n", "6000\n", "anon 1000\nfile 4500\nshmem 500\n")):
                with open(path, "w") as f:
                    f.write(text)
            self.assertEqual(memory.cgroup_left(*paths, "file", "shmem"), 6000)  # the cache is given back, tmpfs is not
            with open(paths[0], "w") as f:
                f.write("max\n")
            self.assertIsNone(memory.cgroup_left(*paths, "file", "shmem"))
        self.assertIsNone(memory.cgroup_left("/no/limit", "/no/usage", "/no/stat", "file", "shmem"))

    def test_azure_uri_and_calibration_sweep(self):
        self.assertEqual(azure.parse_azure_uri("az://models/qwen/v1/"), ("models", "qwen/v1"))
        self.assertEqual(azure.parse_azure_uri("az://models"), ("models", ""))
        for bad in ("s3://bucket/key", "az:///no-container", "/local/path"):
            with self.assertRaises(ValueError):
                azure.parse_azure_uri(bad)

        list_out = (
            "INFO: Authenticating to source using Azure AD\n"
            "config.json; Content Length: 256\n"
            "part-0.safetensors; Content Length: 2097152\n"
            "part-1.safetensors; Content Length: 4194304\n"
            "subdir/; Content Length: 0\n"
        )
        self.assertEqual(
            azure._parse_list_output(list_out, "models", "qwen"),
            [
                ("az://models/qwen/config.json", 256),
                ("az://models/qwen/part-0.safetensors", 2 << 20),
                ("az://models/qwen/part-1.safetensors", 4 << 20),
            ],
        )

        objs = [
            ("az://models/qwen/part-0.safetensors", 2 << 20),
            ("az://models/qwen/part-1.safetensors", 4 << 20),
        ]
        calls = []

        def fake_read(target_objs, concurrency, part_mib):
            calls.append(([u for u, _ in target_objs], concurrency, part_mib))
            return sum(n for _, n in target_objs)

        meter = calibration.Meter(repeats=1)
        args = argparse.Namespace(
            azure_uri="az://models/qwen",
            azure_max_gib=None,
            azure_concurrency="2,4",
            azure_part_mib="8,16",
        )
        with mock.patch.object(azure, "azure_objects", return_value=objs), \
                mock.patch.object(azure, "azure_read", side_effect=fake_read), \
                mock.patch.object(azure, "_azcopy_version", return_value="azcopy version 10.34.4"), \
                mock.patch.dict(os.environ, {"AZURE_STORAGE_ACCOUNT_NAME": "myaccount"}, clear=True), \
                contextlib.redirect_stdout(io.StringIO()):
            params, best = azure.measure(meter, args)

        self.assertEqual(params["endpoint"], "https://myaccount.blob.core.windows.net")
        self.assertEqual(params["tool"], "azcopy version 10.34.4")
        self.assertEqual(best["objects"], 2)
        self.assertIn("azure_first_run", meter.raw)
        self.assertIn("azure_get_single", meter.raw)
        self.assertIn("azure_get_parallel", meter.raw)
        self.assertTrue(all(u.endswith(".safetensors") for us, _, _ in calls for u in us))
        # Verify every configured (concurrency, part_mib) pair reaches azure_read
        seen_pairs = {(c, p) for _, c, p in calls}
        for pair in ((2, 8), (2, 16), (4, 8), (4, 16)):
            self.assertIn(pair, seen_pairs)

    def test_azure_preflight_auth_and_azcopy_cmd(self):
        # Fail-fast preflight catches bad URI, missing account env, and missing azcopy
        # BEFORE disk/host/gpu stages run.
        base_args = dict(
            path=None, out="unused.json", repeats=1, size_gib=1, files=1, mem_gib=1,
            threads=1, skip="disk,host,gpu", s3_uri=None, azure_uri="s3://wrong/scheme",
            azure_max_gib=None, azure_concurrency="4", azure_part_mib="8",
        )
        with mock.patch.object(calibration.sys, "platform", "linux"):
            with self.assertRaises(SystemExit) as stop:
                calibration.run(argparse.Namespace(**base_args))
            self.assertIn("invalid Azure Blob URI", str(stop.exception))

            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(SystemExit) as stop:
                    calibration.run(argparse.Namespace(**dict(base_args, azure_uri="az://models/qwen")))
                self.assertIn("AZURE_STORAGE_ACCOUNT_NAME", str(stop.exception))

            with mock.patch.dict(os.environ, {"AZURE_STORAGE_ACCOUNT_NAME": "myaccount"}, clear=True), \
                    mock.patch.object(calibration.shutil, "which", return_value=None):
                with self.assertRaises(SystemExit) as stop:
                    calibration.run(argparse.Namespace(**dict(base_args, azure_uri="az://models/qwen")))
                self.assertIn("azcopy", str(stop.exception))

        # Azurite connection string mints an http-compatible Account SAS and strips creds from endpoint
        azurite_conn = (
            "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
            "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
            "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
        )
        with mock.patch.dict(os.environ, {"AZURE_STORAGE_CONNECTION_STRING": azurite_conn}, clear=True):
            self.assertEqual(azure.azure_endpoint(), "http://127.0.0.1:10000/devstoreaccount1")
            url = azure._blob_url("az://models/qwen/a.safetensors")
            self.assertTrue(url.startswith("http://127.0.0.1:10000/devstoreaccount1/models/qwen/a.safetensors?"))
            self.assertIn("sig=", url)
            self.assertIn("spr=https%2Chttp", url)

        # azure_read passes --from-to BlobLocal, --check-md5 NoCheck, --block-size-mb, and AZCOPY_CONCURRENCY_VALUE
        launched = []

        class _FakeProc:
            returncode = 0
            stderr = io.BytesIO(b"")

            def communicate(self):
                return b"", b""

            def poll(self):
                return 0

        def fake_popen(cmd, env=None, **kwargs):
            launched.append((cmd, env))
            return _FakeProc()

        with mock.patch.dict(os.environ, {"AZURE_STORAGE_ACCOUNT_NAME": "myaccount", "AZURE_STORAGE_SAS_TOKEN": "?sv=2022&sig=abc"}, clear=True), \
                mock.patch.object(azure.subprocess, "Popen", side_effect=fake_popen):
            total = azure.azure_read([("az://models/qwen/a.safetensors", 1024)], concurrency=16, part_mib=32)
        self.assertEqual(total, 1024)
        cmd, env = launched[0]
        self.assertEqual(cmd[:2], ["azcopy", "copy"])
        self.assertEqual(cmd[3], "/dev/null")
        self.assertIn("--from-to", cmd)
        self.assertEqual(cmd[cmd.index("--from-to") + 1], "BlobLocal")
        self.assertEqual(cmd[cmd.index("--block-size-mb") + 1], "32")
        self.assertEqual(env["AZCOPY_CONCURRENCY_VALUE"], "16")

        # Listing commands pass --location Blob (required for Azurite IP URLs) and
        # azure_has_object surfaces non-zero failures with redacted SAS instead of returning False.
        with mock.patch.dict(os.environ, {"AZURE_STORAGE_ACCOUNT_NAME": "myaccount", "AZURE_STORAGE_SAS_TOKEN": "sv=2022&sig=secret"}, clear=True):
            with mock.patch.object(azure.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as run_ok:
                self.assertFalse(azure.azure_has_object("az://models/qwen", "config.json"))
            list_cmd = run_ok.call_args[0][0]
            self.assertEqual(list_cmd[:2], ["azcopy", "list"])
            self.assertEqual(list_cmd[list_cmd.index("--location") + 1], "Blob")

            with mock.patch.object(azure.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="403 ?sig=secret")):
                with self.assertRaises(RuntimeError) as err:
                    azure.azure_has_object("az://models/qwen", "config.json")
            self.assertNotIn("secret", str(err.exception))

        # Explicit AZCOPY_AUTO_LOGIN_TYPE still maps AZURE_* credential aliases via setdefault
        # without clobbering explicit AZCOPY_* overrides.
        with tempfile.TemporaryDirectory() as td:
            spn_env = {"AZCOPY_AUTO_LOGIN_TYPE": "SPN", "AZURE_CLIENT_ID": "cid",
                       "AZURE_CLIENT_SECRET": "csec", "AZURE_TENANT_ID": "tid",
                       "AZCOPY_SPA_APPLICATION_ID": "explicit-app"}
            with mock.patch.dict(os.environ, spn_env, clear=True):
                out_env = azure._azcopy_env(td, has_sas=False)
            self.assertEqual(out_env["AZCOPY_SPA_APPLICATION_ID"], "explicit-app")
            self.assertEqual(out_env["AZCOPY_SPA_CLIENT_SECRET"], "csec")
            self.assertEqual(out_env["AZCOPY_TENANT_ID"], "tid")

            msi_env = {"AZCOPY_AUTO_LOGIN_TYPE": "MSI", "AZURE_CLIENT_ID": "uami-id"}
            with mock.patch.dict(os.environ, msi_env, clear=True):
                out_env = azure._azcopy_env(td, has_sas=False)
            self.assertEqual(out_env["AZCOPY_MSI_CLIENT_ID"], "uami-id")


if __name__ == "__main__":
    unittest.main()
