/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/s3.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl::s3
{

struct BackendManagerTest : ::testing::Test
{
    using Code = common::ResponseCode;
    using Handle = common::backend_api::ObjectClientHandle_t;

    void SetUp() override
    {
        for (unsigned i = 0; i < 2; ++i)
        {
            ASSERT_EQ(obj_open_backend(&backends[i]), Code::Success);
            ASSERT_EQ(obj_create_manager(&managers[i]), Code::Success);
        }
    }

    void TearDown() override
    {
        for (unsigned i = 0; i < 2; ++i)
        {
            obj_release_client(clients[i]);
            obj_destroy_manager(managers[i]);
            obj_close_backend(backends[i]);
        }
    }

    size_t window(unsigned i)
    {
        char buffer[32] = {};
        unsigned length = sizeof(buffer);
        EXPECT_EQ(obj_get_backend_config(backends[i], "max_inflight_bytes", buffer, &length), Code::Success);
        return std::strtoull(buffer, nullptr, 10);
    }

    utils::temp::Env no_metadata{"AWS_EC2_METADATA_DISABLED", "true"};
    utils::temp::Env region{"AWS_DEFAULT_REGION", "us-east-1"};
    common::backend_api::ObjectBackendHandle_t backends[2] = {};
    common::backend_api::ObjectManagerHandle_t managers[2] = {};
    Handle clients[2] = {};
    common::backend_api::ObjectConfigParam_t params[3] = {
        {"access_key_id", "test"}, {"secret_access_key", "test"}, {"region", "us-east-1"}
    };
    common::backend_api::ObjectClientConfig_t config{"http://127.0.0.1:9", 8 * 1024 * 1024, params, 3, 1};
};

TEST_F(BackendManagerTest, EachBackendKeepsItsOwnWindow)
{
    {
        utils::temp::Env capacity("RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB", 32);
        ASSERT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &clients[0]), Code::Success);
    }
    {
        utils::temp::Env capacity("RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB", 64);
        ASSERT_EQ(s3::obj_manager_get_client(managers[1], backends[1], &config, &clients[1]), Code::Success);
    }
    EXPECT_EQ(window(0), 32u * 1024 * 1024);
    EXPECT_EQ(window(1), 64u * 1024 * 1024);
}

TEST_F(BackendManagerTest, ReuseAndStopAreLocalToTheManager)
{
    for (unsigned i = 0; i < 2; ++i)
    {
        ASSERT_EQ(s3::obj_manager_get_client(managers[i], backends[i], &config, &clients[i]), Code::Success);
    }
    EXPECT_NE(clients[0], clients[1]);
    auto second = clients[1];
    ASSERT_EQ(obj_release_client(second), Code::Success);
    clients[1] = nullptr;
    ASSERT_EQ(obj_manager_stop(managers[0]), Code::Success);
    char buffer[1];
    EXPECT_EQ(obj_request_read(clients[0], "s3://bucket/object", {0, 1}, buffer, 1), Code::FinishedError);
    ASSERT_EQ(s3::obj_manager_get_client(managers[1], backends[1], &config, &clients[1]), Code::Success);
    EXPECT_EQ(clients[1], second);
    Handle rejected = nullptr;
    EXPECT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &rejected), Code::FinishedError);
    EXPECT_EQ(rejected, nullptr);
}

TEST_F(BackendManagerTest, DestroyRejectsBorrowedClient)
{
    ASSERT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &clients[0]), Code::Success);
    const auto result = obj_destroy_manager(managers[0]);
    if (result == Code::Success)
    {
        managers[0] = nullptr;
        clients[0] = nullptr;
    }
    ASSERT_EQ(result, Code::BusyError);
    ASSERT_EQ(obj_release_client(clients[0]), Code::Success);
    clients[0] = nullptr;
    ASSERT_EQ(obj_destroy_manager(managers[0]), Code::Success);
    managers[0] = nullptr;
}

TEST_F(BackendManagerTest, WriteClientsAreNotHandedToReaders)
{
    Handle writer = nullptr;
    ASSERT_EQ(s3::obj_manager_get_write_client(managers[0], backends[0], &config, &writer), Code::Success);
    ASSERT_NE(writer, nullptr);
    ASSERT_EQ(obj_release_client(writer), Code::Success);

    ASSERT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &clients[0]), Code::Success);
    EXPECT_NE(clients[0], writer);

    Handle again = nullptr;
    ASSERT_EQ(s3::obj_manager_get_write_client(managers[0], backends[0], &config, &again), Code::Success);
    EXPECT_EQ(again, writer);
    ASSERT_EQ(obj_release_client(again), Code::Success);
}

TEST_F(BackendManagerTest, WriteClientLeavesTheReadWindowAlone)
{
    {
        utils::temp::Env capacity("RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB", 32);
        ASSERT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &clients[0]), Code::Success);
    }
    Handle writer = nullptr;
    {
        utils::temp::Env capacity("RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB", 64);
        ASSERT_EQ(s3::obj_manager_get_write_client(managers[0], backends[0], &config, &writer), Code::Success);
    }
    EXPECT_EQ(window(0), 32u * 1024 * 1024);
    ASSERT_EQ(obj_release_client(writer), Code::Success);
}

TEST_F(BackendManagerTest, UploadNeedsAWriteClient)
{
    const auto source = [](void *, char *, size_t) -> size_t { return 0; };
    const auto done = [](void *, Code) {};

    ASSERT_EQ(s3::obj_manager_get_client(managers[0], backends[0], &config, &clients[0]), Code::Success);
    EXPECT_EQ(obj_upload_start(clients[0], "s3://bucket/object", 0, source, nullptr, done, nullptr), Code::InvalidParameterError);
    EXPECT_EQ(obj_upload_start(nullptr, "s3://bucket/object", 0, source, nullptr, done, nullptr), Code::InvalidParameterError);

    Handle writer = nullptr;
    ASSERT_EQ(s3::obj_manager_get_write_client(managers[0], backends[0], &config, &writer), Code::Success);
    EXPECT_EQ(obj_upload_start(writer, nullptr, 0, source, nullptr, done, nullptr), Code::InvalidParameterError);
    EXPECT_EQ(obj_upload_start(writer, "s3://bucket/object", 0, nullptr, nullptr, done, nullptr), Code::InvalidParameterError);
    EXPECT_EQ(obj_upload_start(writer, "s3://bucket/object", 0, source, nullptr, nullptr, nullptr), Code::InvalidParameterError);

    ASSERT_EQ(obj_manager_stop(managers[0]), Code::Success);
    EXPECT_EQ(obj_upload_start(writer, "s3://bucket/object", 0, source, nullptr, done, nullptr), Code::FinishedError);
    ASSERT_EQ(obj_release_client(writer), Code::Success);
}

}
