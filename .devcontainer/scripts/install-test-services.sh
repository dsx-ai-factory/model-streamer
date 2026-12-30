#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Deepak Jain
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: $0 <amd64|arm64>" >&2
    exit 2
fi
target_arch=$1
case "$target_arch" in
    amd64)
        weed_sha256=31fb804858885f9e7f18b6d3b1da09e824baac3e6a55b5a62c3c4c77e6ed6d7d
        node_arch=x64
        node_sha256=e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17
        ;;
    arm64)
        weed_sha256=ba5c9def9ff98f78becdf309a50a9f906922f6383a7c4c772d01ede3cc012e16
        node_arch=arm64
        node_sha256=1d72b6c0f94bed300f455af7a57c373b1b899cf6768c51176b336a200db5de31
        ;;
    *)
        echo "Unsupported test-services architecture: $target_arch" >&2
        exit 2
        ;;
esac

# SeaweedFS provides the S3-compatible service for local tests.
curl -fsSL -o weed.tar.gz "https://github.com/seaweedfs/seaweedfs/releases/download/4.47/linux_${target_arch}.tar.gz"
echo "${weed_sha256}  weed.tar.gz" | sha256sum -c -
tar zxf weed.tar.gz
chmod +x weed
mv weed /usr/local/bin/weed
rm -f weed.tar.gz

# Local Google Cloud Storage emulator (separate from the GCS client SDK).
curl -fsSL -o fake-gcs-server_1.52.2.tar.gz "https://github.com/fsouza/fake-gcs-server/releases/download/v1.52.2/fake-gcs-server_1.52.2_Linux_${target_arch}.tar.gz"
mkdir -p fake-gcs-server
tar zxf fake-gcs-server_1.52.2.tar.gz -C fake-gcs-server
chmod +x fake-gcs-server/fake-gcs-server
mv fake-gcs-server/fake-gcs-server /usr/local/bin/fake-gcs-server
rm -rf fake-gcs-server

# Azurite provides the local Azure storage emulator and requires Node.js. The pinned
# Node.js archive is verified against the checksum for this architecture above, and
# Azurite is installed from the committed lockfile the Dockerfile copies to /opt/azurite,
# so neither install resolves a floating version.
node_version=24.24.0
curl -fsSL -o node-v${node_version}-linux-${node_arch}.tar.xz https://nodejs.org/dist/v${node_version}/node-v${node_version}-linux-${node_arch}.tar.xz
echo "${node_sha256}  node-v${node_version}-linux-${node_arch}.tar.xz" | sha256sum -c -
tar -xJf node-v${node_version}-linux-${node_arch}.tar.xz -C /usr/local --strip-components=1
rm -f node-v${node_version}-linux-${node_arch}.tar.xz
npm ci --prefix /opt/azurite --ignore-scripts --no-audit --no-fund
ln -sf /opt/azurite/node_modules/.bin/azurite /usr/local/bin/azurite
