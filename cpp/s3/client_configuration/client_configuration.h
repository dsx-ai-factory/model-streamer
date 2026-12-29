/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/Aws.h>
#include <aws/s3-crt/S3CrtClient.h>
#include <aws/s3-crt/model/BucketLocationConstraint.h>
#include <aws/s3-crt/model/ChecksumAlgorithm.h>


#include <cstddef>

#include "common/storage_uri/storage_uri.h"

namespace runai::llm::streamer::impl::s3
{

// In-flight window (bytes) for object-storage submission: a bandwidth-delay product from
// the target throughput (target_gbps, i.e. throughputTargetGbps), floored at a couple of
// chunk_bytesize (the client's default_storage_chunk_size). RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB
// (in MiB) overrides it directly.
size_t inflight_window_bytes(size_t chunk_bytesize, double target_gbps);

// Defaults of a client that uploads; RUNAI_STREAMER_S3_WRITE_PART_SIZE (bytes),
// RUNAI_STREAMER_S3_WRITE_TARGET_GBPS and RUNAI_STREAMER_S3_WRITE_MAX_RETRIES override them.
constexpr unsigned long default_write_part_bytesize = 16UL * 1024 * 1024;
constexpr unsigned long default_write_target_gbps = 50;
constexpr unsigned long default_write_max_retries = 10;

struct ClientConfiguration
{
    // write: the configuration of a client that uploads
    explicit ClientConfiguration(bool write = false);

    Aws::S3Crt::ClientConfiguration config;

    // The checksum a write client sends with an upload: CRC32C, or NOT_SET when RUNAI_STREAMER_OBJ_WRITE_CHECKSUM is off.
    Aws::S3Crt::Model::ChecksumAlgorithm write_checksum = Aws::S3Crt::Model::ChecksumAlgorithm::NOT_SET;
};

}; //namespace runai::llm::streamer::impl::s3
