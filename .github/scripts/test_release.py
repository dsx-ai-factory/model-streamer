# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise release asset packaging, verification, and tag validation locally."""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

VERSION = "0.17.2"
BUNDLE_SCRIPT = Path(__file__).with_name("release_bundle.py").resolve()
SOURCES_SCRIPT = Path(__file__).with_name("release_sources.py").resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_bundle  # noqa: E402  (needs the scripts directory on the path)
import release_sources  # noqa: E402


def sources_archive(directory, version, omit=(), source=b"fixture source\n", empty_directories=()):
    """Write a minimal corresponding-source archive; omit names (or whole directories) to break it.
    source is the content of the source file, empty_directories are directory entries without files."""
    root = f"runai-model-streamer-sources-{version}"
    files = {"SOURCES.txt": b"fixture listing\n", "libaio-0.3.113/libaio.tar.gz": source,
             "build-materials/docs/native-library-rebuilding.md": b"fixture guide\n"}
    files = {name: data for name, data in files.items()
             if not any(name == gone or name.startswith(gone + "/") for gone in omit)}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{root}.tar.gz"
    directories = ({root} | {f"{root}/{parent}" for name in files
                             for parent in map(str, Path(name).parents) if parent != "."}
                   | {f"{root}/{name}" for name in empty_directories})
    with tarfile.open(path, "w:gz") as archive:
        for name in sorted(directories):
            info = tarfile.TarInfo(name)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            archive.addfile(info)
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size, info.mode = len(data), 0o644
            archive.addfile(info, io.BytesIO(data))
    return path


class ReleaseBundleTests(unittest.TestCase):
    def setUp(self):
        """Create wheel, ELF library, header, license, and notice fixtures for both architectures."""
        self.root = Path(tempfile.mkdtemp(prefix="release-bundle-test-"))
        self.bundle = self.root / "release-bundle"
        self.paths = []
        for package in ("runai_model_streamer", "runai_model_streamer_s3",
                        "runai_model_streamer_gcs", "runai_model_streamer_azure"):
            directory = self.root / "packages" / package / "dist"
            directory.mkdir(parents=True)
            platforms = ["manylinux_2_28_x86_64", "manylinux_2_28_aarch64"]
            if package == "runai_model_streamer":
                platforms.extend(["win_amd64", "win_arm64"])
            for platform in platforms:
                path = directory / f"{package}-{VERSION}-py3-none-{platform}.whl"
                path.write_bytes(b"fixture wheel content")
                self.paths.append(path)
        self.notices = self.root / "cpp" / "NOTICE"
        self.notices.parent.mkdir()
        self.notices.write_text("fixture third-party notices\n")
        self.offer = self.root / "SOURCE_OFFER.txt"
        self.offer.write_text("fixture source offer\n")
        self.cpp = self.root / "cpp-artifacts"
        self.libraries = []
        for arch, machine in (("x86_64", 62), ("aarch64", 183)):
            for component, library in (("streamer", "libstreamer.so"), ("s3", "libstreamers3.so"),
                                       ("gcs", "libstreamergcs.so"), ("azure", "libstreamerazure.so")):
                directory = self.cpp / f"ci-cpp-{component}-{arch}"
                (directory / "include" / "streamer").mkdir(parents=True)
                (directory / "lib").mkdir()
                (directory / "LICENSE").write_text("fixture license\n")
                for header in ("streamer.h", "device.h", "response_code.h", "submission_id.h"):
                    (directory / "include" / "streamer" / header).write_text(f"// {header}\n")
                # Only the ELF header is needed for packaging validation; not executable code.
                elf = bytearray(64)
                elf[:6] = b"\x7fELF\x02\x01"
                struct.pack_into("<HH", elf, 16, 3, machine)
                path = directory / "lib" / library
                path.write_bytes(elf + f"{component}-{arch}".encode())
                self.libraries.append(path)
        self.sources = self.root / "source-archive"
        self.source_path = sources_archive(self.sources, VERSION)

    def collect(self, bundle="release-bundle", version=VERSION, extra_args=()):
        """Run bundle creation with the fixture inputs and return the captured process result."""
        return subprocess.run([sys.executable, str(BUNDLE_SCRIPT), "create", "--version", version,
                               "--bundle", bundle, *extra_args],
                              cwd=self.root, capture_output=True, text=True)

    def verify(self, bundle="release-bundle", version=VERSION, extra_args=()):
        """Run bundle verification and return the captured process result."""
        return subprocess.run([sys.executable, str(BUNDLE_SCRIPT), "verify", "--version", version,
                               "--bundle", bundle, *extra_args],
                              cwd=self.root, capture_output=True, text=True)

    def collect_ok(self):
        """Create the default release bundle and assert that packaging succeeds."""
        result = self.collect()
        self.assertEqual(result.returncode, 0, result.stderr)

    def archive_path(self, arch="x86_64"):
        return self.bundle / "cpp" / f"runai-model-streamer-cpp-sdk-{VERSION}-linux-{arch}.tar.gz"

    def test_complete_bundle_and_checksums(self):
        self.collect_ok()
        self.assertEqual(len(list((self.bundle / "wheels").glob("*.whl"))), 10)
        self.assertEqual(len(list((self.bundle / "cpp").glob("*.tar.gz"))), 2)
        self.assertEqual(len(list((self.bundle / "sources").glob("*.tar.gz"))), 1)
        self.assertEqual(len((self.bundle / "SHA256SUMS").read_text().splitlines()), 13)
        verified = self.verify()
        self.assertEqual(verified.returncode, 0, verified.stderr)
        for path in self.paths:
            self.assertEqual(path.read_bytes(),
                             (self.bundle / "wheels" / path.name).read_bytes())
        self.assertEqual(self.source_path.read_bytes(),
                         (self.bundle / "sources" / self.source_path.name).read_bytes())

    def test_archive_layout_contents_and_metadata(self):
        """Check SDK archive paths, file contents, and normalized metadata for both architectures."""
        self.collect_ok()
        for arch in ("x86_64", "aarch64"):
            root = f"runai-model-streamer-cpp-sdk-{VERSION}-linux-{arch}"
            expected = {}
            for directory in self.cpp.glob(f"ci-cpp-*-{arch}"):
                expected.update({f"{root}/{path.relative_to(directory).as_posix()}": path.read_bytes()
                                 for path in directory.rglob("*") if path.is_file()})
            expected[f"{root}/THIRD_PARTY_NOTICES.txt"] = self.notices.read_bytes()
            expected[f"{root}/SOURCE_OFFER.txt"] = self.offer.read_bytes()
            with tarfile.open(self.archive_path(arch)) as archive:
                self.assertEqual({member.name: archive.extractfile(member).read()
                                  for member in archive.getmembers() if member.isfile()}, expected)
                for member in archive.getmembers():
                    self.assertTrue(member.isdir() or member.isfile())
                    self.assertEqual((member.uid, member.gid, member.mtime), (0, 0, 0))
                    self.assertEqual((member.uname, member.gname), ("", ""))
                    self.assertEqual(member.mode, 0o755 if member.isdir() else 0o644)

    def test_development_bundle_matches_release_layout(self):
        """Check PR and release asset parity, successful PR verification, and tampering detection."""
        self.collect_ok()
        version = "0.0.0+dev.gabc1234"
        for path in self.paths:
            path.rename(path.with_name(path.name.replace(VERSION, version)))
        sources_archive(self.sources, version)
        options = {"bundle": "pr-bundle", "version": version,
                   "extra_args": ("--allow-development-version",)}
        result = self.collect(**options)
        self.assertEqual(result.returncode, 0, result.stderr)
        pr_bundle = self.root / "pr-bundle"
        release_files = {path.relative_to(self.bundle).as_posix(): path
                         for path in self.bundle.rglob("*") if path.is_file()}
        pr_files = {path.relative_to(pr_bundle).as_posix().replace(version, VERSION): path
                    for path in pr_bundle.rglob("*") if path.is_file()}
        self.assertEqual(release_files.keys(), pr_files.keys())
        for name, release_path in release_files.items():
            if name.startswith("wheels/"):
                self.assertEqual(release_path.read_bytes(), pr_files[name].read_bytes())
            elif name.startswith(("cpp/", "sources/")):
                with tarfile.open(release_path) as archive:
                    release_members = {member.name: archive.extractfile(member).read()
                                       for member in archive.getmembers() if member.isfile()}
                with tarfile.open(pr_files[name]) as archive:
                    pr_members = {member.name.replace(version, VERSION): archive.extractfile(member).read()
                                  for member in archive.getmembers() if member.isfile()}
                self.assertEqual(release_members, pr_members)
        result = self.verify(**options)
        self.assertEqual(result.returncode, 0, result.stderr)
        next((pr_bundle / "wheels").glob("*.whl")).write_bytes(b"changed")
        result = self.verify(**options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stderr)

    def test_development_version_requires_opt_in(self):
        """Reject development versions during creation and verification unless explicitly allowed."""
        for operation in (self.collect, self.verify):
            with self.subTest(operation=operation.__name__):
                result = operation(version="0.0.0+dev.gabc1234")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("form X.Y.Z", result.stderr)

    def test_invalid_development_versions_rejected(self):
        """Reject malformed development versions even when development versions are enabled."""
        for version in ("0.0.0+dev.gabc123", "0.0.0+dev.gabc12345", "0.0.0+dev.gxyz1234", "0.0.0+dev.abc1234",
                        "0.17.2+dev.gabc1234", "0.0.0+dev.gabc1234/../../output", "0.0.0+dev.gabc1234\n"):
            for operation in (self.collect, self.verify):
                with self.subTest(version=version, operation=operation.__name__):
                    result = operation(version=version, extra_args=("--allow-development-version",))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("form X.Y.Z", result.stderr)

    def test_checksum_manifest_works_for_flat_downloads(self):
        """Check that SHA256SUMS verifies assets downloaded into a single directory."""
        self.collect_ok()
        downloads = self.root / "downloads"
        downloads.mkdir()
        for path in self.bundle.rglob("*"):
            if path.is_file():
                shutil.copyfile(path, downloads / path.name)
        result = subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=downloads,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_repackaging_ignores_source_metadata(self):
        self.collect_ok()
        for path in self.cpp.rglob("*"):
            if path.is_file():
                path.chmod(0o755)
                os.utime(path, (1700000000, 1700000000))
        result = self.collect("second-bundle")
        self.assertEqual(result.returncode, 0, result.stderr)
        for path in self.bundle.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(),
                                 (self.root / "second-bundle" / path.relative_to(self.bundle)).read_bytes())

    def test_missing_architecture_rejected(self):
        # Keep the fixture file, but make it unavailable to the wheel glob.
        self.paths[0].rename(self.paths[0].with_suffix(".unavailable"))
        self.assertNotEqual(self.collect().returncode, 0)

    def test_wrong_version_rejected(self):
        path = self.paths[0]
        path.rename(path.with_name(path.name.replace(VERSION, "0.17.1")))
        self.assertNotEqual(self.collect().returncode, 0)

    def test_windows_core_wheels_are_required(self):
        for platform in ("win_amd64", "win_arm64"):
            with self.subTest(platform=platform):
                path = next(p for p in self.paths if p.name.endswith(f"-{platform}.whl"))
                wrong = path.with_name(path.name.replace("streamer-", "streamer_s3-"))
                path.rename(wrong)
                result = self.collect()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Expected one runai_model_streamer wheel for {platform}", result.stderr)
                wrong.rename(path)

    def test_duplicate_platform_wheel_rejected(self):
        path = self.paths[0]
        path.with_name(path.name.replace("manylinux_2_28", "manylinux2014")).write_bytes(b"duplicate")
        self.assertNotEqual(self.collect().returncode, 0)

    def test_checksum_detects_modified_wheel(self):
        """Reject a bundle when a wheel no longer matches its recorded checksum."""
        self.collect_ok()
        (self.bundle / "wheels" / self.paths[0].name).write_bytes(b"changed")
        self.assertNotEqual(self.verify().returncode, 0)

    def test_missing_component_rejected(self):
        """Reject packaging when a required component artifact directory is missing."""
        path = self.cpp / "ci-cpp-azure-aarch64"
        path.rename(path.with_name("unavailable"))
        self.assertNotEqual(self.collect().returncode, 0)

    def test_missing_library_rejected(self):
        """Reject packaging when a component artifact lacks its expected shared library."""
        self.libraries[0].rename(self.libraries[0].with_suffix(".unavailable"))
        self.assertNotEqual(self.collect().returncode, 0)

    def test_missing_header_rejected(self):
        """Reject packaging when an artifact lacks a required public header."""
        path = self.cpp / "ci-cpp-streamer-x86_64" / "include" / "streamer" / "device.h"
        path.rename(path.with_suffix(".unavailable"))
        self.assertNotEqual(self.collect().returncode, 0)

    def test_different_headers_rejected(self):
        """Reject packaging when public header contents differ between component artifacts."""
        path = self.cpp / "ci-cpp-azure-aarch64" / "include" / "streamer" / "device.h"
        path.write_text("different header")
        self.assertNotEqual(self.collect().returncode, 0)

    def test_different_license_rejected(self):
        """Reject packaging when license contents differ between component artifacts."""
        (self.cpp / "ci-cpp-gcs-aarch64" / "LICENSE").write_text("different license")
        self.assertNotEqual(self.collect().returncode, 0)

    def test_missing_third_party_notices_rejected(self):
        """Reject packaging when the third-party notice input is missing."""
        self.notices.unlink()
        self.assertNotEqual(self.collect().returncode, 0)

    def test_empty_third_party_notices_rejected(self):
        """Reject packaging, before any archive is written, when the third-party notice input is empty."""
        self.notices.write_text("")
        result = self.collect()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or empty third-party notices", result.stderr + result.stdout)

    def test_missing_or_empty_source_offer_rejected(self):
        """Reject packaging when the source offer input is missing or empty."""
        self.offer.write_text("")
        result = self.collect()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing or empty source offer", result.stderr + result.stdout)
        self.offer.unlink()
        self.assertNotEqual(self.collect(bundle="second-bundle").returncode, 0)

    def test_sdk_without_source_offer_rejected(self):
        self.collect_ok()
        path = self.archive_path()
        with tarfile.open(path) as archive:
            members = [(member, archive.extractfile(member).read() if member.isfile() else None)
                       for member in archive.getmembers() if not member.name.endswith("SOURCE_OFFER.txt")]
        with tarfile.open(path, "w:gz") as archive:
            for member, data in members:
                archive.addfile(member, None if data is None else io.BytesIO(data))
        manifest = self.bundle / "SHA256SUMS"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text("".join(f"{digest}  {path.name}\n" if path.name in line else line
                                    for line in manifest.read_text().splitlines(keepends=True)))
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SOURCE_OFFER.txt", result.stderr)

    def test_sdk_without_third_party_notices_rejected(self):
        self.collect_ok()
        path = self.archive_path()
        with tarfile.open(path) as archive:
            members = [(member, archive.extractfile(member).read() if member.isfile() else None)
                       for member in archive.getmembers() if not member.name.endswith("THIRD_PARTY_NOTICES.txt")]
        with tarfile.open(path, "w:gz") as archive:
            for member, data in members:
                archive.addfile(member, None if data is None else io.BytesIO(data))
        manifest = self.bundle / "SHA256SUMS"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text("".join(f"{digest}  {path.name}\n" if path.name in line else line
                                    for line in manifest.read_text().splitlines(keepends=True)))
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("THIRD_PARTY_NOTICES.txt", result.stderr)

    def test_sdk_with_a_link_as_third_party_notices_rejected(self):
        self.collect_ok()
        path = self.archive_path()
        with tarfile.open(path) as archive:
            members = [(member, archive.extractfile(member).read() if member.isfile() else None)
                       for member in archive.getmembers() if not member.name.endswith("THIRD_PARTY_NOTICES.txt")]
        with tarfile.open(path, "w:gz") as archive:
            for member, data in members:
                archive.addfile(member, None if data is None else io.BytesIO(data))
            link = tarfile.TarInfo(members[0][0].name.split("/")[0] + "/THIRD_PARTY_NOTICES.txt")
            link.type, link.linkname = tarfile.SYMTYPE, "LICENSE"
            archive.addfile(link)
        manifest = self.bundle / "SHA256SUMS"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text("".join(f"{digest}  {path.name}\n" if path.name in line else line
                                    for line in manifest.read_text().splitlines(keepends=True)))
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("regular, non-empty THIRD_PARTY_NOTICES.txt", result.stderr)

    def test_missing_source_archive_rejected(self):
        """Reject packaging when release_sources.py has not produced the source archive."""
        self.source_path.unlink()
        result = self.collect()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing source archive", result.stderr)

    def test_source_archive_link_rejected(self):
        """Reject packaging when the source archive is a link rather than a regular file."""
        real = self.source_path.with_suffix(".real")
        self.source_path.rename(real)
        self.source_path.symlink_to(real)
        self.assertNotEqual(self.collect().returncode, 0)

    def test_checksum_detects_modified_source_archive(self):
        self.collect_ok()
        with next((self.bundle / "sources").glob("*.tar.gz")).open("ab") as stream:
            stream.write(b"changed")
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stderr)

    def test_source_archive_missing_required_content_rejected(self):
        """Verification rejects a source archive without its listing, rebuild guide or any source."""
        self.collect_ok()
        path = self.bundle / "sources" / self.source_path.name
        manifest = self.bundle / "SHA256SUMS"
        original = manifest.read_text()
        for omitted, message in (("SOURCES.txt", "SOURCES.txt"),
                                 ("build-materials/docs", "native-library-rebuilding.md"),
                                 ("libaio-0.3.113", "source directory")):
            with self.subTest(omitted=omitted):
                sources_archive(self.bundle / "sources", VERSION, omit=(omitted,))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest.write_text("".join(f"{digest}  {path.name}\n" if path.name in line else line
                                            for line in original.splitlines(keepends=True)))
                result = self.verify()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_source_directory_without_a_source_file_rejected(self):
        """An empty component directory, or one whose only file is empty, is not a source."""
        self.collect_ok()
        path = self.bundle / "sources" / self.source_path.name
        manifest = self.bundle / "SHA256SUMS"
        original = manifest.read_text()
        for name, kwargs in (("empty directory", {"omit": ("libaio-0.3.113",), "empty_directories": ("libaio-0.3.113",)}),
                             ("empty file", {"source": b""})):
            with self.subTest(case=name):
                sources_archive(self.bundle / "sources", VERSION, **kwargs)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest.write_text("".join(f"{digest}  {path.name}\n" if path.name in line else line
                                            for line in original.splitlines(keepends=True)))
                result = self.verify()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("source directory", result.stderr)

    def test_wrong_architecture_rejected(self):
        self.libraries[0].write_bytes(self.libraries[4].read_bytes())
        self.assertNotEqual(self.collect().returncode, 0)

    def test_non_elf_library_rejected(self):
        self.libraries[0].write_bytes(b"not an ELF shared library")
        self.assertNotEqual(self.collect().returncode, 0)

    def test_symlink_library_rejected(self):
        path = self.libraries[0]
        real = path.with_suffix(".real")
        path.rename(real)
        path.symlink_to(real)
        self.assertNotEqual(self.collect().returncode, 0)

    def test_checksum_detects_modified_sdk(self):
        self.collect_ok()
        with self.archive_path().open("ab") as stream:
            stream.write(b"changed")
        self.assertNotEqual(self.verify().returncode, 0)

    def test_missing_sdk_rejected_even_without_checksum_entry(self):
        self.collect_ok()
        path = self.archive_path()
        path.rename(self.root / path.name)
        manifest = self.bundle / "SHA256SUMS"
        manifest.write_text("".join(line for line in manifest.read_text().splitlines(keepends=True)
                                    if path.name not in line))
        self.assertNotEqual(self.verify().returncode, 0)

    def test_missing_bundled_wheel_rejected(self):
        self.collect_ok()
        path = self.bundle / "wheels" / self.paths[0].name
        path.rename(self.root / path.name)
        self.assertNotEqual(self.verify().returncode, 0)

    def test_incomplete_checksum_manifest_rejected(self):
        self.collect_ok()
        path = self.bundle / "SHA256SUMS"
        path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
        self.assertNotEqual(self.verify().returncode, 0)

    def test_duplicate_checksum_entry_rejected(self):
        self.collect_ok()
        path = self.bundle / "SHA256SUMS"
        lines = path.read_text().splitlines(keepends=True)
        lines[-1] = lines[0]
        path.write_text("".join(lines))
        self.assertNotEqual(self.verify().returncode, 0)

    def test_unexpected_asset_rejected_even_with_valid_checksum(self):
        self.collect_ok()
        path = self.bundle / "wheels" / "unexpected.whl"
        path.write_bytes(b"unexpected")
        with (self.bundle / "SHA256SUMS").open("a") as stream:
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        self.assertNotEqual(self.verify().returncode, 0)


class ReleaseSourcesTests(unittest.TestCase):
    """release_sources.py works offline here: the "upstream" sources are file:// URLs."""

    DIRECTORIES = (".devcontainer", "cpp/third_party", "cpp/toolchain")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="release-sources-test-"))
        self.repo = self.root / "repo"
        for entry in release_sources.BUILD_MATERIALS:
            path = self.repo / entry
            if entry in self.DIRECTORIES:
                path = path / "file.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"fixture {entry}\n")
        (self.repo / ".devcontainer" / "__pycache__").mkdir()
        (self.repo / ".devcontainer" / "__pycache__" / "skipped.pyc").write_bytes(b"cache")
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        self.files = {}
        for name, data in (("libaio_0.3.113.orig.tar.gz", b"libaio source"),
                           ("glibc_2.31.orig.tar.xz", b"glibc source"),
                           ("glibc_2.31-0ubuntu9.18.dsc", b"glibc dsc")):
            (self.upstream / name).write_bytes(data)
            self.files[name] = {"url": (self.upstream / name).as_uri(),
                                "sha256": hashlib.sha256(data).hexdigest()}
        # The registry files of two modules; both have an overlay/BUILD.bazel with different content.
        self.registry = []
        for module, version in (("libaio", "0.3.113.bcr.1"), ("liburing", "2.14.bcr.2")):
            items = []
            for path in ("source.json", "overlay/BUILD.bazel"):
                data = f"{module} {path}".encode()
                name = f"{module}-{path.replace('/', '-')}"
                (self.upstream / name).write_bytes(data)
                items.append({"path": path, "url": (self.upstream / name).as_uri(),
                              "sha256": hashlib.sha256(data).hexdigest()})
            self.registry.append({"module": module, "version": version, "files": items})
        (self.repo / "cpp" / "MODULE.bazel").write_text(
            'bazel_dep(name = "liburing", version = "2.14.bcr.2")\n'
            'bazel_dep(\n    name = "libaio",\n    version = "0.3.113.bcr.1",\n)\n')
        self.components = [
            {"id": "libaio", "name": "libaio", "version": "0.3.113", "dir": "libaio-0.3.113",
             "files": [self.files["libaio_0.3.113.orig.tar.gz"]]},
            {"id": "glibc-nonshared", "name": "GNU C Library", "version": "2.31-0ubuntu9.18",
             "dir": "glibc-2.31-0ubuntu9.18",
             "files": [self.files["glibc_2.31.orig.tar.xz"], self.files["glibc_2.31-0ubuntu9.18.dsc"]]},
        ]
        # The rows of cpp/NOTICE as the notice generator writes them; the package column is a full
        # name for some rows.
        self.notice_rows = [
            ("libaio", "0.3.113", "LGPL-2.1"),
            ("glibc-nonshared", "2.31", "LGPL-2.1-or-later"),
            ("gcc-runtime", "9", "GPL-3.0-or-later WITH GCC-exception-3.1"),
            ("github.com/axboe/liburing", "2.14", "MIT"),
            ("zlib", "1.3.1", "Zlib"),
        ]

    def write_notice(self):
        rows = "".join(f"| `{package}` | {version} | {licence} | https://example.com/{version} |\n"
                       for package, version, licence in self.notice_rows)
        (self.repo / "cpp" / "NOTICE").write_text(
            "model-streamer - cpp\n\n| Package | Version | License | License source |\n"
            "| --- | --- | --- | --- |\n" + rows)

    def write_manifest(self):
        path = self.root / "release-sources.json"
        path.write_text(json.dumps({"components": self.components, "registry": self.registry}))
        return path

    def create(self, output="out", version=VERSION, cache=None):
        self.write_notice()
        command = [sys.executable, str(SOURCES_SCRIPT), "create", "--version", version,
                   "--root", str(self.repo), "--manifest", str(self.write_manifest()),
                   "--output", str(self.root / output)]
        if cache:
            command += ["--cache", str(self.root / cache)]
        return subprocess.run(command, capture_output=True, text=True)

    def archive_path(self, output="out"):
        return self.root / output / f"runai-model-streamer-sources-{VERSION}.tar.gz"

    def test_archive_layout_and_contents(self):
        result = self.create()
        self.assertEqual(result.returncode, 0, result.stderr)
        root = f"runai-model-streamer-sources-{VERSION}"
        with tarfile.open(self.archive_path()) as archive:
            members = {member.name: archive.extractfile(member).read()
                       for member in archive.getmembers() if member.isfile()}
        for name, data in (("libaio-0.3.113/libaio_0.3.113.orig.tar.gz", b"libaio source"),
                           ("glibc-2.31-0ubuntu9.18/glibc_2.31.orig.tar.xz", b"glibc source"),
                           ("glibc-2.31-0ubuntu9.18/glibc_2.31-0ubuntu9.18.dsc", b"glibc dsc")):
            self.assertEqual(members[f"{root}/{name}"], data)
        for entry in release_sources.BUILD_MATERIALS:
            expected = f"{root}/build-materials/{entry}"
            self.assertTrue(any(name == expected or name.startswith(expected + "/") for name in members), entry)
        self.assertNotIn("skipped.pyc", " ".join(members))
        self.assertTrue({f"{root}/{release_bundle.SOURCES_LISTING}",
                         f"{root}/{release_bundle.SOURCES_GUIDE}"} <= members.keys())
        listing = members[f"{root}/SOURCES.txt"].decode()
        for entry in self.files.values():
            self.assertIn(entry["sha256"], listing)
        self.assertIn("No patches", listing)
        self.assertIn("GCC", listing)
        # The licence in the listing is the one of the cpp/NOTICE row.
        self.assertIn("libaio 0.3.113 - LGPL-2.1", listing)
        self.assertIn("GNU C Library 2.31-0ubuntu9.18 - LGPL-2.1-or-later", listing)
        # Only the two manifest components have a directory.
        self.assertEqual({name.split("/")[1] for name in members
                          if name.count("/") >= 2 and not name.startswith(f"{root}/build-materials")},
                         {"libaio-0.3.113", "glibc-2.31-0ubuntu9.18"})

    def test_registry_files_are_in_the_build_materials_and_listed(self):
        result = self.create()
        self.assertEqual(result.returncode, 0, result.stderr)
        root = f"runai-model-streamer-sources-{VERSION}"
        with tarfile.open(self.archive_path()) as archive:
            members = {member.name: archive.extractfile(member).read()
                       for member in archive.getmembers() if member.isfile()}
        base = f"{root}/build-materials/bazel-registry"
        self.assertEqual(members[f"{base}/libaio/0.3.113.bcr.1/source.json"], b"libaio source.json")
        self.assertEqual(members[f"{base}/libaio/0.3.113.bcr.1/overlay/BUILD.bazel"], b"libaio overlay/BUILD.bazel")
        self.assertEqual(members[f"{base}/liburing/2.14.bcr.2/overlay/BUILD.bazel"], b"liburing overlay/BUILD.bazel")
        listing = members[f"{root}/SOURCES.txt"].decode()
        self.assertIn("bazel-registry", listing)
        self.assertIn("liburing 2.14.bcr.2", listing)
        for module in self.registry:
            for item in module["files"]:
                self.assertIn(item["sha256"], listing)

    def test_registry_files_of_two_modules_do_not_share_a_cache_entry(self):
        self.assertEqual(self.create("first", cache="cache").returncode, 0)
        for path in self.upstream.iterdir():
            path.unlink()
        result = self.create("second", cache="cache")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.archive_path("first").read_bytes(), self.archive_path("second").read_bytes())

    def test_registry_checksum_mismatch_rejected(self):
        self.registry[0]["files"][1]["sha256"] = "0" * 64
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stderr)
        self.assertFalse(self.archive_path().exists())

    def test_registry_version_that_the_build_does_not_use_rejected(self):
        self.registry[0]["version"] = "0.3.113.bcr.2"
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libaio: the registry entry has version 0.3.113.bcr.2", result.stderr)

    def test_registry_module_missing_from_the_module_file_rejected(self):
        (self.repo / "cpp" / "MODULE.bazel").write_text('bazel_dep(name = "liburing", version = "2.14.bcr.2")\n')
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libaio: the registry entry has version", result.stderr)

    def test_registry_file_path_outside_the_module_folder_rejected(self):
        for path in ("../escape", "/absolute"):
            with self.subTest(path=path):
                self.registry[0]["files"][0]["path"] = path
                result = self.create()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid registry file path", result.stderr)

    def test_duplicate_registry_module_rejected(self):
        self.registry.append(self.registry[0])
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate registry module", result.stderr)

    def test_archive_is_reproducible(self):
        self.assertEqual(self.create("first").returncode, 0)
        self.assertEqual(self.create("second").returncode, 0)
        self.assertEqual(self.archive_path("first").read_bytes(), self.archive_path("second").read_bytes())

    def test_cache_serves_a_later_run_without_the_network(self):
        self.assertEqual(self.create("first", cache="cache").returncode, 0)
        for path in self.upstream.iterdir():
            path.unlink()
        result = self.create("second", cache="cache")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.archive_path("first").read_bytes(), self.archive_path("second").read_bytes())

    def test_damaged_cache_entry_is_downloaded_again(self):
        self.assertEqual(self.create("first", cache="cache").returncode, 0)
        cached = self.root / "cache" / "libaio-0.3.113" / "libaio_0.3.113.orig.tar.gz"
        cached.write_bytes(b"damaged")
        result = self.create("second", cache="cache")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(cached.read_bytes(), b"libaio source")

    def test_cache_does_not_hide_a_checksum_mismatch(self):
        self.assertEqual(self.create("first", cache="cache").returncode, 0)
        self.components[0]["files"][0] = {**self.files["libaio_0.3.113.orig.tar.gz"], "sha256": "0" * 64}
        result = self.create("second", cache="cache")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stderr)

    def test_checksum_mismatch_rejected(self):
        self.components[0]["files"][0] = {**self.files["libaio_0.3.113.orig.tar.gz"], "sha256": "0" * 64}
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stderr)
        self.assertFalse(self.archive_path().exists())

    def test_component_without_a_notice_row_rejected(self):
        self.notice_rows = [row for row in self.notice_rows if row[0] != "libaio"]
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("without a row in cpp/NOTICE: libaio", result.stderr)

    def test_notice_row_with_a_full_package_name_matches_by_its_last_part(self):
        self.components.append({"id": "liburing", "name": "liburing", "version": "2.14", "dir": "liburing-2.14",
                                "files": [self.files["libaio_0.3.113.orig.tar.gz"]]})
        result = self.create()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_version_differing_from_the_notice_row_rejected(self):
        self.components[0]["version"] = "0.3.114"
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libaio: the manifest has version 0.3.114 but cpp/NOTICE lists 0.3.113", result.stderr)

    def test_version_with_a_revision_suffix_matches_the_row_version(self):
        self.assertTrue(release_sources.version_matches("2.31-0ubuntu9.18", "2.31"))
        self.assertTrue(release_sources.version_matches("0.3.113", "0.3.113"))
        self.assertTrue(release_sources.version_matches("0.3.113", "0.3.113.bcr.1"))
        self.assertFalse(release_sources.version_matches("0.3.11", "0.3.113.bcr.1"))
        self.assertFalse(release_sources.version_matches("2.310", "2.31"))
        self.assertFalse(release_sources.version_matches("2.32-1", "2.31"))

    def test_duplicate_manifest_id_rejected(self):
        self.components.append(self.components[0])
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate component id", result.stderr)

    def test_missing_build_material_rejected(self):
        (self.repo / "docs" / "native-library-rebuilding.md").unlink()
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("native-library-rebuilding.md", result.stderr)

    def test_existing_archive_not_overwritten(self):
        self.assertEqual(self.create().returncode, 0)
        result = self.create()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Already exists", result.stderr)

    def test_real_manifest_matches_the_notice_rows(self):
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads((root / ".github" / "release-sources.json").read_text())
        selected = release_sources.select_sources(manifest["components"],
                                                  release_sources.notice_rows(root / "cpp" / "NOTICE"))
        self.assertEqual({component["id"] for component, _ in selected}, {"libaio", "glibc-nonshared"})
        for component, licence in selected:
            self.assertTrue(licence.startswith("LGPL"), (component["id"], licence))
            for entry in component["files"]:
                self.assertRegex(entry["sha256"], r"[0-9a-f]{64}")

    def test_real_registry_entries_are_the_versions_the_build_depends_on(self):
        root = Path(__file__).resolve().parents[2]
        manifest = json.loads((root / ".github" / "release-sources.json").read_text())
        entries = release_sources.check_registry(manifest["registry"], root / "cpp" / "MODULE.bazel")
        self.assertEqual({entry["module"] for entry in entries}, {"libaio", "liburing"})
        for entry in entries:
            self.assertIn("source.json", [item["path"] for item in entry["files"]])
            for item in entry["files"]:
                self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(item["url"].startswith(
                    f"https://bcr.bazel.build/modules/{entry['module']}/{entry['version']}/"), item["url"])


class ReleaseTagTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="release-tag-test-"))
        self.git("init", "-b", "master")
        self.git("config", "user.name", "Release test")
        self.git("config", "user.email", "release@example.com")
        self.git("commit", "--allow-empty", "-m", "Initial")
        self.git("branch", "release/0.17")
        self.git("remote", "add", "origin", str(self.root))
        self.git("tag", "-a", VERSION, "-m", "Release")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True)

    def validate(self, version=VERSION):
        output = self.root / "output"
        return subprocess.run(["bash", str(Path(__file__).with_name("validate-release.sh").resolve())],
                              cwd=self.root, capture_output=True, text=True,
                              env={**os.environ, "GITHUB_REF_NAME": version, "GITHUB_REF_TYPE": "tag",
                                   "GITHUB_OUTPUT": str(output)})

    def test_annotated_tag_on_release_branch(self):
        result = self.validate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("branch=release/0.17", (self.root / "output").read_text())

    def test_commit_outside_release_branch_rejected(self):
        self.git("commit", "--allow-empty", "-m", "Master only")
        self.git("tag", "0.17.3")
        result = self.validate("0.17.3")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must point", result.stdout)

    def test_missing_release_branch_rejected(self):
        self.git("tag", "0.18.0")
        self.assertNotEqual(self.validate("0.18.0").returncode, 0)

    def test_lightweight_tag_on_release_branch(self):
        self.git("tag", "0.17.3")
        self.assertEqual(self.validate("0.17.3").returncode, 0)

    def test_tag_different_from_checked_out_commit_rejected(self):
        self.git("commit", "--allow-empty", "-m", "Later commit")
        self.assertNotEqual(self.validate().returncode, 0)

    def test_invalid_tag_rejected_before_fetch(self):
        for version in ("v0.17.2", "0.17.2rc1", "0.17.02", "0.17.2; false"):
            with self.subTest(version=version):
                result = self.validate(version)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("form X.Y.Z", result.stdout)


if __name__ == "__main__":
    unittest.main()
