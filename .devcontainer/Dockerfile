# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2025 Roman Baron
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-License-Identifier: Apache-2.0

FROM ubuntu:20.04 AS base

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    python3 \
    python3-pip \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Tooling for the system Python 3.8, which only the image build itself still uses (the GCS
# SDK stage runs stdlib-only scripts with it). Builds and tests run on Python 3.11, installed
# at the END of the devcontainer stage so that every SDK build layer below keeps its cache.
# Newest versions still compatible with Python 3.8 - setuptools 76.0.0 needs >=3.9,
# wheel 0.46.0 needs >=3.9. pip 25.1 drops Python 3.8 support.
RUN python3 -m pip install --upgrade "pip==25.0.1" \
    && python3 -m pip install "setuptools==75.3.4" "wheel==0.45.1"

# libc6-dev is pinned because the binaries statically link libc_nonshared.a (LGPL) and the release
# publishes the matching glibc source (.github/release-sources.json, id glibc-nonshared).
# If this version leaves the Ubuntu archive or the base image changes, the build fails here:
# update this pin and the glibc source entry in .github/release-sources.json together (the
# glibc-nonshared version in attribution.json stays the upstream 2.31).
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential binutils libc6-dev=2.31-0ubuntu9.18 gcc-10 g++-10 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 100 \
        --slave /usr/bin/g++ g++ /usr/bin/g++-10 \
        --slave /usr/bin/gcov gcov /usr/bin/gcov-10 \
    && ln -sf cpp-10 /usr/bin/cpp

ARG TARGETARCH

# ThreadSanitizer (`bazel test --config=tsan`).
#
# Ensure libtsan_preinit.o exists next to libtsan.so so -fsanitize=thread links cleanly.
# GCC 10 ships libtsan_preinit.o on Ubuntu 20.04, so the fallback below only builds it
# when missing (equivalent to GCC's libsanitizer/tsan/tsan_preinit.c).
#
# The `test -f libtsan.so` is not a formality: -print-file-name echoes its argument back when the
# file is not there, so without it the object would land in the build directory and --config=tsan
# would keep failing with the same confusing error.
RUN if [ "$TARGETARCH" = amd64 ]; then \
    printf '%s\n' \
        'extern void __tsan_init(void);' \
        'static void __local_tsan_preinit(void) { __tsan_init(); }' \
        '__attribute__((section(".preinit_array"), used))' \
        'static void (*tsan_preinit)(void) = __local_tsan_preinit;' \
        > /tmp/tsan_preinit.c \
    && TSAN_DIR="$(dirname "$(gcc -print-file-name=libtsan.so)")" \
    && test -f "$TSAN_DIR/libtsan.so" \
    && { test -f "$TSAN_DIR/libtsan_preinit.o" \
         || gcc -c -fPIC /tmp/tsan_preinit.c -o "$TSAN_DIR/libtsan_preinit.o"; } \
    && rm /tmp/tsan_preinit.c; \
    fi

COPY .devcontainer/requirements-dev.txt /tmp/devcontainer-requirements-dev.txt
RUN pip install -r /tmp/devcontainer-requirements-dev.txt \
    && rm /tmp/devcontainer-requirements-dev.txt

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    cmake \
    git \
    curl \
    xz-utils \
    libssl-dev \
    libcurl4-openssl-dev \
    libxml2-dev \
    && rm -rf /var/lib/apt/lists/*

# Local storage services used by the integration tests.
COPY .devcontainer/scripts/install-test-services.sh /tmp/install-test-services.sh
RUN bash /tmp/install-test-services.sh "$TARGETARCH"

# CUDA headers only, for compile-time type checking of the driver API. No runtime and no
# libraries: libcuda.so.1 is loaded with dlopen, so the build has no link-time CUDA dependency
# and the image needs no driver.
COPY .devcontainer/scripts/install-cuda-headers.sh /tmp/install-cuda-headers.sh
RUN bash /tmp/install-cuda-headers.sh "$TARGETARCH"

# Build all shared SDK prerequisites before the cloud SDKs. Renovate keeps each annotated version
# current; the script reads the versions from these ARGs.
# attribution: shipped module=py/runai_model_streamer_s3,py/runai_model_streamer_azure,cpp
# renovate: datasource=github-tags depName=openssl/openssl extractVersion=^openssl-(?<version>\d+\.\d+\.\d+)$
ARG OPENSSL_VERSION=3.5.0
# attribution: shipped module=py/runai_model_streamer_s3,py/runai_model_streamer_azure,cpp
# renovate: datasource=github-releases depName=curl/curl versioning=regex:^(?<major>\d+)_(?<minor>\d+)_(?<patch>\d+)$ extractVersion=^curl-(?<version>\d+_\d+_\d+)$
ARG CURL_VERSION=8_13_0
# attribution: shipped module=py/runai_model_streamer_s3,py/runai_model_streamer_azure,cpp
# renovate: datasource=github-releases depName=madler/zlib extractVersion=^v(?<version>.*)$
ARG ZLIB_VERSION=1.3.1
# attribution: shipped module=py/runai_model_streamer_azure,cpp
# renovate: datasource=github-tags depName=GNOME/libxml2 extractVersion=^v(?<version>.*)$
ARG LIBXML2_VERSION=2.13.5
COPY .devcontainer/scripts/build-basic-libs.sh /tmp/build-basic-libs.sh
RUN OPENSSL_VERSION="$OPENSSL_VERSION" CURL_VERSION="$CURL_VERSION" ZLIB_VERSION="$ZLIB_VERSION" \
    LIBXML2_VERSION="$LIBXML2_VERSION" bash /tmp/build-basic-libs.sh "$TARGETARCH"

# Keep AWS in the final image's layer chain so CI can reuse its build layer
# through the published image cache when later dependencies change.
# Cloned with its submodules (aws-crt-cpp and the aws-c-* libraries), which its tag pins.
# attribution: shipped module=py/runai_model_streamer_s3,cpp submodules
# renovate: datasource=github-tags depName=aws/aws-sdk-cpp
ARG AWS_SDK_CPP_VERSION=1.11.945
COPY .devcontainer/scripts/build-aws-sdk.sh /tmp/build-aws-sdk.sh
RUN AWS_SDK_CPP_VERSION="$AWS_SDK_CPP_VERSION" bash /tmp/build-aws-sdk.sh "$TARGETARCH"

# Build Azure SDK for C++ (optimized with shared CMake options)
SHELL ["/bin/bash", "-c"]
# attribution: shipped module=py/runai_model_streamer_azure,cpp
# renovate: datasource=github-tags depName=Azure/azure-sdk-for-cpp extractVersion=^azure-storage-blobs_(?<version>.*)$
ARG AZURE_STORAGE_BLOBS_VERSION=12.15.0
COPY .devcontainer/scripts/build-azure-sdk.sh /tmp/build-azure-sdk.sh
RUN AZURE_STORAGE_BLOBS_VERSION="$AZURE_STORAGE_BLOBS_VERSION" bash /tmp/build-azure-sdk.sh "$TARGETARCH"

# Compile the pinned Google SDK once per image architecture. Only the installed
# archives and headers enter the final image, not sources or the Bazel cache.
FROM base AS gcs-builder
COPY .devcontainer/gcs/.bazelversion /build/gcs/
COPY .devcontainer/gcs/.bazelrc .devcontainer/gcs/MODULE.bazel .devcontainer/gcs/BUILD.bazel \
    .devcontainer/gcs/abi_check.cc .devcontainer/gcs/export.bzl .devcontainer/gcs/install.py \
    .devcontainer/gcs/test_install.py /build/gcs/
COPY .devcontainer/gcs/config/ /build/gcs/config/
COPY .devcontainer/scripts/build-gcs-sdk.sh /build/scripts/build-gcs-sdk.sh
# Cache the SDK as a Docker layer. Bazel caches contain host-specific repository
# configuration and must not be shared between native image builds.
RUN bash /build/scripts/build-gcs-sdk.sh "$TARGETARCH"

FROM base AS devcontainer
COPY --from=gcs-builder /opt/gcs-sdk /opt/gcs-sdk

# Python 3.11 for builds and tests, compiled from source like this image's other
# dependencies - the deadsnakes PPA publishes no arm64 binaries, and both architecture
# images build from this one file. The base image stays Ubuntu 20.04 on purpose: the
# shared libraries released from this image are compiled against its glibc 2.31, and a
# newer base would silently raise their ELF version requirements (for example to pthread
# symbols at GLIBC_2.34) past the documented manylinux_2_28 baseline - see "Linux wheel
# compatibility" in CONTRIBUTING.md. The interpreter does not enter the wheels (they are
# py3-none), so it can move freely: Python 3.11 lifts the torch ceiling the tests had on
# 3.8 (torch 2.4.1, whose gloo process-group destructor bug made the distributed tests
# flaky). No --enable-optimizations: PGO/LTO buys interpreter speed this image does not
# need at several times the build time. `make altinstall` leaves /usr/bin alone and
# installs /usr/local/bin/python3.11 with pip via --with-ensurepip.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    zlib1g-dev \
    libffi-dev \
    libbz2-dev \
    liblzma-dev \
    libreadline-dev \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/Python-3.11.14.tgz https://www.python.org/ftp/python/3.11.14/Python-3.11.14.tgz \
    && echo "563d2a1b2a5ba5d5409b5ecd05a0e1bf9b028cf3e6a6f0c87a5dc8dc3f2d9182  /tmp/Python-3.11.14.tgz" | sha256sum -c - \
    && tar -xzf /tmp/Python-3.11.14.tgz -C /tmp \
    && cd /tmp/Python-3.11.14 \
    && ./configure --with-ensurepip=install \
    && make -j"$(nproc)" \
    && make altinstall \
    && cd / && rm -rf /tmp/Python-3.11.14 /tmp/Python-3.11.14.tgz

# `make build` runs `setup.py bdist_wheel` directly, with no PEP 517 isolation, so it never
# reads py/*/pyproject.toml's setuptools pin (a floor of 70.1). Keep this in sync with that
# pin by hand. Exact pin, not a floor, to match this file's other dependencies; the same
# versions the 3.8 interpreter above pins, all of which also support Python 3.11.
# The development tools reinstall here so they import from the interpreter that runs them.
COPY .devcontainer/requirements-dev.txt /tmp/devcontainer-requirements-dev.txt
RUN update-alternatives --install /usr/bin/python3 python3 /usr/local/bin/python3.11 10 \
    && python3.11 -m pip install --upgrade "pip==25.0.1" \
    && python3.11 -m pip install "setuptools==75.3.4" "wheel==0.45.1" \
    && python3.11 -m pip install -r /tmp/devcontainer-requirements-dev.txt \
    && rm /tmp/devcontainer-requirements-dev.txt
