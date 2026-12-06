/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/Aws.h>
#include <aws/s3-crt/S3CrtClient.h>
//#include <aws/s3-crt/model/BucketLocationConstraint.h>

#include <memory>

#include "s3/ca_trust/ca_trust.h"

namespace runai::llm::streamer::impl::s3
{

struct S3Init
{
    S3Init();
    ~S3Init();

    Aws::SDKOptions options;

 private:
    // Created on first use, from inside Aws::InitAPI: it reads the config profile, which the SDK loads there.
    const CaTrust & ca_trust();

    std::unique_ptr<CaTrust> _ca_trust;
};

}; //namespace runai::llm::streamer::impl::s3