/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/backend_api/object_storage/object_storage.h"
#include "common/backend_api/object_storage/utils.h"

#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include "utils/temp/env/env.h"

namespace runai::llm::streamer::common::backend_api
{

namespace
{

constexpr char MarginEnvVar[] = "RUNAI_STREAMER_INFLIGHT_WINDOW_MARGIN";

} // namespace

TEST(InflightWindowMargin, DefaultWhenUnset)
{
    utils::temp::UnsetEnv unset(MarginEnvVar);
    EXPECT_DOUBLE_EQ(inflight_window_margin(), 1.5);
}

TEST(InflightWindowMargin, ValidPositiveFloat)
{
    utils::temp::UnsetEnv unset(MarginEnvVar);
    utils::temp::Env env(MarginEnvVar, "2.0");
    EXPECT_DOUBLE_EQ(inflight_window_margin(), 2.0);
}

TEST(InflightWindowMargin, TrailingGarbageRejected)
{
    // a numeric prefix followed by junk must not be silently accepted as the prefix value
    utils::temp::UnsetEnv unset(MarginEnvVar);
    utils::temp::Env env(MarginEnvVar, "2.0garbage");
    EXPECT_DOUBLE_EQ(inflight_window_margin(), 1.5);
}

TEST(InflightWindowMargin, NonNumericRejected)
{
    utils::temp::UnsetEnv unset(MarginEnvVar);
    utils::temp::Env env(MarginEnvVar, "abc");
    EXPECT_DOUBLE_EQ(inflight_window_margin(), 1.5);
}

TEST(InflightWindowMargin, NonPositiveRejected)
{
    {
        utils::temp::UnsetEnv unset(MarginEnvVar);
        utils::temp::Env env(MarginEnvVar, "0");
        EXPECT_DOUBLE_EQ(inflight_window_margin(), 1.5);
    }
    {
        utils::temp::UnsetEnv unset(MarginEnvVar);
        utils::temp::Env env(MarginEnvVar, "-2.0");
        EXPECT_DOUBLE_EQ(inflight_window_margin(), 1.5);
    }
}

TEST(ObjectClientConfigLogging, NullEndpointUrlPrintedAsDefault)
{
    // no endpoint configured: the rest of the message must still be printed
    ObjectClientConfig_t config{};
    config.endpoint_url = nullptr;

    std::ostringstream os;
    os << config << " next message";

    EXPECT_TRUE(os.good());
    EXPECT_EQ(os.str(), "endpoint_url: (default), num_initial_params: 0, initial_params:  next message");
}

TEST(ObjectClientConfigLogging, EndpointUrlPrintedAsSet)
{
    ObjectClientConfig_t config{};
    config.endpoint_url = "https://s3.example.com";

    std::ostringstream os;
    os << config;

    EXPECT_TRUE(os.good());
    EXPECT_EQ(os.str(), "endpoint_url: https://s3.example.com, num_initial_params: 0, initial_params: ");
}

TEST(ObjectClientConfigLogging, EndpointUrlForLogging)
{
    ObjectClientConfig_t config{};
    config.endpoint_url = nullptr;
    EXPECT_EQ(std::string(endpoint_url_for_logging(config)), "(default)");

    config.endpoint_url = "https://s3.example.com";
    EXPECT_EQ(std::string(endpoint_url_for_logging(config)), "https://s3.example.com");
}

} // namespace runai::llm::streamer::common::backend_api
