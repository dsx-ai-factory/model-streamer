/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/s3_wrapper/s3_wrapper.h"
#include "common/exception/exception.h"

#include <gtest/gtest.h>

namespace runai::llm::streamer::common::s3
{

TEST(PluginAbiTest, LegacyPluginFailsBeforeOpeningABackend)
{
    try
    {
        PluginLibrary library(ObjectPluginType::ObjStorageS3);
        FAIL() << "expected a plugin without manager entry points to fail loading";
    }
    catch (const Exception & e)
    {
        EXPECT_EQ(e.error(), ResponseCode::ObjPluginLoadError);
    }
}

}
