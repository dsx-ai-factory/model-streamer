# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble and verify wheel, C++ and corresponding-source assets for PR downloads and releases."""

import argparse
import fnmatch
import gzip
import hashlib
from pathlib import Path
import re
import shutil
import struct
import tarfile


COMPONENTS = {"streamer": "libstreamer.so", "s3": "libstreamers3.so",
              "gcs": "libstreamergcs.so", "azure": "libstreamerazure.so"}
ARCHITECTURES = {"x86_64": 62, "aarch64": 183}  # ELF e_machine values
HEADERS = {"streamer.h", "device.h", "response_code.h", "submission_id.h"}
# The third-party notice of the four libraries in the SDK: cpp/NOTICE, kept current by the
# run-ai/repo-housekeeper Renovate pipeline, packed into each SDK archive under this name.
NOTICE_NAME = "THIRD_PARTY_NOTICES.txt"
# Where the corresponding source of the statically linked LGPL components is: the repository's
# SOURCE_OFFER.txt, packed into each SDK archive. The Renovate pipeline owns the NOTICE file and
# overwrites it, so the offer is a file of its own.
OFFER_NAME = "SOURCE_OFFER.txt"
OFFER = Path(OFFER_NAME)  # relative to the repository root, where the workflows run this script
# Files every corresponding-source archive must contain (built by release_sources.py).
SOURCES_LISTING = "SOURCES.txt"
SOURCES_GUIDE = "build-materials/docs/native-library-rebuilding.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_files(directory):
    """Reject links and special files instead of silently dereferencing or skipping them."""
    require(directory.is_dir() and not directory.is_symlink(), f"Missing directory: {directory}")
    files = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), f"Unexpected symlink: {path}")
        if path.is_dir():
            continue
        require(path.is_file(), f"Not a regular file: {path}")
        files[path.relative_to(directory).as_posix()] = path
    return files


def select_wheels(files, version):
    files = list(files)
    selected = []
    for component in COMPONENTS:
        package = "runai_model_streamer" + ("" if component == "streamer" else "_" + component)
        platforms = [f"manylinux*_{arch}" for arch in ARCHITECTURES]
        if component == "streamer":
            platforms.extend(("win_amd64", "win_arm64"))
        for platform in platforms:
            pattern = f"{package}-{version}-py3-none-{platform}.whl"
            matches = [path for path in files if fnmatch.fnmatchcase(path.name, pattern)]
            require(len(matches) == 1, f"Expected one {package} wheel for {platform} at version {version}")
            selected.append(matches[0])
    return selected


def sdk_name(version, arch):
    return f"runai-model-streamer-cpp-sdk-{version}-linux-{arch}"


def sources_name(version):
    return f"runai-model-streamer-sources-{version}"


def sources_input(directory, version):
    """Return the corresponding-source archive that release_sources.py wrote into directory."""
    path = directory / f"{sources_name(version)}.tar.gz"
    require(path.is_file() and not path.is_symlink(), f"Missing source archive: {path}")
    return path


def sdk_inputs(artifacts, notices):
    """Validate component artifacts and return SDK files grouped by architecture."""
    require(notices.is_file() and not notices.is_symlink() and notices.stat().st_size > 0,
            f"Missing or empty third-party notices: {notices}")
    require(OFFER.is_file() and not OFFER.is_symlink() and OFFER.stat().st_size > 0,
            f"Missing or empty source offer: {OFFER}")
    shared_hashes = None
    sdks = {}
    for arch, machine in ARCHITECTURES.items():
        sdk = {}
        for component, library in COMPONENTS.items():
            directory = artifacts / f"ci-cpp-{component}-{arch}"
            files = regular_files(directory)
            shared = {name: path for name, path in files.items()
                      if name == "LICENSE" or name.startswith("include/streamer/")}
            required = {"LICENSE"} | {f"include/streamer/{header}" for header in HEADERS}
            require(required <= shared.keys(), f"Missing public headers or LICENSE in {directory}")
            hashes = {name: checksum(path) for name, path in shared.items()}
            if shared_hashes is None:
                shared_hashes = hashes
            require(hashes == shared_hashes, f"Headers or LICENSE differ in {directory}")
            name = f"lib/{library}"
            require(name in files, f"Missing {name} in {directory}")
            with files[name].open("rb") as stream:
                header = stream.read(64)
            require(len(header) == 64 and header[:6] == b"\x7fELF\x02\x01"
                    and struct.unpack_from("<HH", header, 16) == (3, machine),
                    f"Expected a 64-bit little-endian {arch} ELF shared library: {files[name]}")
            sdk.update(shared)
            sdk[name] = files[name]
        sdk[NOTICE_NAME] = notices
        sdk[OFFER_NAME] = OFFER
        sdks[arch] = sdk
    return sdks


def write_sdk(destination, root, files):
    # Fixed timestamps and metadata keep repackaging the same input reproducible.
    directories = {root}
    for name in files:
        directories.update(parent.as_posix() for parent in (Path(root) / name).parents if parent != Path("."))
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for name in sorted(directories | {f"{root}/{name}" for name in files}):
                info = tarfile.TarInfo(name)
                if name in directories:
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    archive.addfile(info)
                else:
                    path = files[name[len(root) + 1:]]
                    info.mode = 0o644
                    info.size = path.stat().st_size
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)


def create_bundle(wheels, cpp, bundle, version, notices, sources):
    wheel_paths = select_wheels(regular_files(wheels).values(), version)
    sdks = sdk_inputs(cpp, notices)
    source_archive = sources_input(sources, version)
    # A fresh output directory prevents leftover assets from entering a release.
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / "wheels").mkdir()
    (bundle / "cpp").mkdir()
    (bundle / "sources").mkdir()
    assets = []
    destination = bundle / "sources" / source_archive.name
    shutil.copyfile(source_archive, destination)
    assets.append(destination)
    for path in wheel_paths:
        destination = bundle / "wheels" / path.name
        shutil.copyfile(path, destination)
        assets.append(destination)
    for arch, files in sdks.items():
        name = sdk_name(version, arch)
        destination = bundle / "cpp" / f"{name}.tar.gz"
        write_sdk(destination, name, files)
        assets.append(destination)
    with (bundle / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as manifest:
        for path in sorted(assets, key=lambda path: path.name):
            manifest.write(f"{checksum(path)}  {path.name}\n")
    verify_bundle(bundle, version)


def verify_bundle(bundle, version):
    files = regular_files(bundle)
    wheel_paths = select_wheels((bundle / "wheels").glob("*.whl"), version)
    assets = {path.name: path for path in wheel_paths}
    assets.update({f"{sdk_name(version, arch)}.tar.gz": bundle / "cpp" / f"{sdk_name(version, arch)}.tar.gz"
                   for arch in ARCHITECTURES})
    source_name = f"{sources_name(version)}.tar.gz"
    assets[source_name] = bundle / "sources" / source_name
    expected = {path.relative_to(bundle).as_posix() for path in assets.values()} | {"SHA256SUMS"}
    require(set(files) == expected,
            "Release bundle must contain exactly ten wheels, two Linux SDKs, a source archive, and SHA256SUMS")
    lines = files["SHA256SUMS"].read_text(encoding="utf-8").splitlines()
    require(len(lines) == len(assets), f"Checksum manifest must contain all {len(assets)} assets exactly once")
    seen = set()
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([^/\\]+)", line)
        require(match is not None, f"Invalid checksum entry: {line}")
        digest, name = match.groups()
        require(name in assets and name not in seen, f"Unexpected or duplicate checksum entry: {name}")
        require(checksum(assets[name]) == digest, f"Checksum mismatch: {name}")
        seen.add(name)
    for arch in ARCHITECTURES:
        name = sdk_name(version, arch)
        with tarfile.open(bundle / "cpp" / f"{name}.tar.gz") as archive:
            members = {member.name: member for member in archive.getmembers()}
        for required in ("LICENSE", NOTICE_NAME, OFFER_NAME):
            member = members.get(f"{name}/{required}")
            require(member is not None and member.isfile() and member.size > 0,
                    f"{name}.tar.gz does not contain a regular, non-empty {required}")
    root = sources_name(version)
    with tarfile.open(bundle / "sources" / source_name) as archive:
        members = {member.name: member for member in archive.getmembers()}
    for required in (SOURCES_LISTING, SOURCES_GUIDE):
        member = members.get(f"{root}/{required}")
        require(member is not None and member.isfile() and member.size > 0,
                f"{source_name} does not contain a regular, non-empty {required}")
    # A directory entry alone is not a source: a component directory needs a non-empty regular file.
    source_files = [name for name, member in members.items()
                    if member.isfile() and member.size > 0 and name.startswith(f"{root}/")
                    and name.count("/") >= 2 and name.split("/")[1] != "build-materials"]
    require(source_files, f"{source_name} must contain a source directory besides build-materials, "
                          "with at least one non-empty source file")


def main():
    """Parse CLI options and create or verify a bundle with an allowed version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "verify"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--allow-development-version", action="store_true",
                        help="also accept PR versions of the form 0.0.0+dev.g<7-character SHA>")
    parser.add_argument("--bundle", type=Path, default=Path("release-bundle"))
    parser.add_argument("--wheels", type=Path, default=Path("packages"))
    parser.add_argument("--cpp", type=Path, default=Path("cpp-artifacts"))
    parser.add_argument("--notices", type=Path, default=Path("cpp/NOTICE"),
                        help="third-party notice added to each SDK archive")
    parser.add_argument("--sources", type=Path, default=Path("source-archive"),
                        help="directory holding the archive written by release_sources.py")
    args = parser.parse_args()
    try:
        development_version = args.allow_development_version and re.fullmatch(
            r"0\.0\.0\+dev\.g[0-9a-f]{7}", args.version)
        require(development_version or re.fullmatch(
                    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", args.version),
                "Release version must have the form X.Y.Z")
        if args.command == "create":
            create_bundle(args.wheels, args.cpp, args.bundle, args.version, args.notices, args.sources)
        else:
            verify_bundle(args.bundle, args.version)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Release bundle error: {error}\n")


if __name__ == "__main__":
    main()
