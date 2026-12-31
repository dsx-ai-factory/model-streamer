/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/client_configuration/client_configuration.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "s3/s3_init/s3_init.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl::s3
{

// The SDK must be initialized before a client configuration can be built, and IMDS must be off or the
// constructor spends five seconds asking EC2 for a region (see the note in s3.cc).
//
// RUNAI_STREAMER_S3_TARGET_GBPS is unset here rather than per test: every case measures against the
// SDK's own default, so a value inherited from the environment would change what is being compared.
class ClientConfigurationTest : public ::testing::Test
{
 protected:
    void SetUp() override
    {
        _imds = std::make_unique<utils::temp::Env>(std::string("AWS_EC2_METADATA_DISABLED"), std::string("true"));
        _target = std::make_unique<utils::temp::UnsetEnv>(std::string("RUNAI_STREAMER_S3_TARGET_GBPS"));
        _part = std::make_unique<utils::temp::UnsetEnv>(std::string("RUNAI_STREAMER_S3_CLIENT_PART_SIZE"));
        _connections = std::make_unique<utils::temp::UnsetEnv>(std::string("RUNAI_STREAMER_S3_MAX_CONNECTIONS"));
        _init = std::make_unique<S3Init>();
    }

    void TearDown() override
    {
        _init.reset();
        _connections.reset();
        _part.reset();
        _target.reset();
        _imds.reset();
    }

    std::unique_ptr<utils::temp::Env> _imds;
    std::unique_ptr<utils::temp::UnsetEnv> _target;
    std::unique_ptr<utils::temp::UnsetEnv> _part;
    std::unique_ptr<utils::temp::UnsetEnv> _connections;
    std::unique_ptr<S3Init> _init;
};

// Undocumented and unset by default: raising it removes the CRT's own splitting of a large read into
// parallel parts, measured at 5.7x slower on a 1 GiB chunk. It exists for benchmarking that effect.
TEST_F(ClientConfigurationTest, The_Part_Size_Is_The_Sdk_Default_Unless_Overridden)
{
    utils::temp::UnsetEnv part(std::string("RUNAI_STREAMER_S3_CLIENT_PART_SIZE"));

    const auto sdk_default = ClientConfiguration().config.partSize;
    EXPECT_GT(sdk_default, 0u);

    utils::temp::Env override_(std::string("RUNAI_STREAMER_S3_CLIENT_PART_SIZE"), 32UL * 1024 * 1024);
    EXPECT_EQ(ClientConfiguration().config.partSize, 32u * 1024 * 1024);
}

// Per client, as it has always been - the streamer builds one client per unit of concurrency, so the
// process target is this times that count.
TEST_F(ClientConfigurationTest, The_Target_Is_Per_Client)
{
    const auto sdk_default = ClientConfiguration().config.throughputTargetGbps;
    EXPECT_GT(sdk_default, 0.0);

    utils::temp::Env target(std::string("RUNAI_STREAMER_S3_TARGET_GBPS"), 25UL);
    EXPECT_DOUBLE_EQ(ClientConfiguration().config.throughputTargetGbps, 25.0);
}

TEST_F(ClientConfigurationTest, The_Connection_Cap_Is_Unset_Unless_Configured)
{
    EXPECT_EQ(ClientConfiguration().config.maxActiveConnectionsOverride, 0u);

    utils::temp::Env connections(std::string("RUNAI_STREAMER_S3_MAX_CONNECTIONS"), 4UL);
    const ClientConfiguration configured;
    EXPECT_EQ(configured.config.maxConnections, 4u);
    EXPECT_EQ(configured.config.maxActiveConnectionsOverride, 4u);
}

// A client that uploads has a part size and a target of its own: the read variables for them do not reach
// it, and the write variables do not reach a read client.
TEST_F(ClientConfigurationTest, A_Write_Client_Has_Its_Own_Part_Size_And_Target)
{
    using Skip = Aws::S3Crt::ClientConfiguration::CONTENT_LENGTH_CONFIGURATION;

    utils::temp::UnsetEnv write_part(std::string("RUNAI_STREAMER_S3_WRITE_PART_SIZE"));
    utils::temp::UnsetEnv write_target(std::string("RUNAI_STREAMER_S3_WRITE_TARGET_GBPS"));
    utils::temp::Env read_part(std::string("RUNAI_STREAMER_S3_CLIENT_PART_SIZE"), 32UL * 1024 * 1024);
    utils::temp::Env read_target(std::string("RUNAI_STREAMER_S3_TARGET_GBPS"), 7UL);

    const ClientConfiguration write(true);
    EXPECT_EQ(write.config.partSize, default_write_part_bytesize);
    EXPECT_EQ(write.config.throughputTargetGbps, static_cast<double>(default_write_target_gbps));
    EXPECT_EQ(write.config.contentLengthConfiguration, Skip::SKIP_CONTENT_LENGTH);

    utils::temp::Env part(std::string("RUNAI_STREAMER_S3_WRITE_PART_SIZE"), 64UL * 1024 * 1024);
    utils::temp::Env target(std::string("RUNAI_STREAMER_S3_WRITE_TARGET_GBPS"), 100UL);

    const ClientConfiguration overridden(true);
    EXPECT_EQ(overridden.config.partSize, 64u * 1024 * 1024);
    EXPECT_EQ(overridden.config.throughputTargetGbps, 100.0);

    const ClientConfiguration read;
    EXPECT_EQ(read.config.partSize, 32u * 1024 * 1024);
    EXPECT_EQ(read.config.throughputTargetGbps, 7.0);
    EXPECT_NE(read.config.contentLengthConfiguration, Skip::SKIP_CONTENT_LENGTH);
}

// The settings of the connection are not about reading or writing, so one variable serves both clients.
TEST_F(ClientConfigurationTest, Connection_Settings_Reach_Read_And_Write_Clients)
{
    utils::temp::Env connections(std::string("RUNAI_STREAMER_S3_MAX_CONNECTIONS"), 7UL);
    utils::temp::Env timeout(std::string("RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS"), 2500UL);
    utils::temp::Env low_speed(std::string("RUNAI_STREAMER_S3_LOW_SPEED_LIMIT"), 4096UL);

    for (const bool write : { false, true })
    {
        const ClientConfiguration client(write);
        EXPECT_EQ(client.config.maxConnections, 7u) << (write ? "write" : "read");
        EXPECT_EQ(client.config.maxActiveConnectionsOverride, 7u) << (write ? "write" : "read");
        EXPECT_EQ(client.config.requestTimeoutMs, 2500) << (write ? "write" : "read");
        EXPECT_EQ(client.config.lowSpeedLimit, 4096u) << (write ? "write" : "read");
    }
}

TEST_F(ClientConfigurationTest, A_Write_Client_Sends_A_Checksum_Unless_It_Is_Turned_Off)
{
    using Algorithm = Aws::S3Crt::Model::ChecksumAlgorithm;

    {
        utils::temp::UnsetEnv unset(std::string("RUNAI_STREAMER_OBJ_WRITE_CHECKSUM"));
        EXPECT_EQ(ClientConfiguration(true).write_checksum, Algorithm::CRC32C);
        EXPECT_EQ(ClientConfiguration().write_checksum, Algorithm::NOT_SET) << "a read client has no upload";
    }
    {
        utils::temp::Env off(std::string("RUNAI_STREAMER_OBJ_WRITE_CHECKSUM"), 0UL);
        EXPECT_EQ(ClientConfiguration(true).write_checksum, Algorithm::NOT_SET);
    }
    {
        utils::temp::Env on(std::string("RUNAI_STREAMER_OBJ_WRITE_CHECKSUM"), 1UL);
        EXPECT_EQ(ClientConfiguration(true).write_checksum, Algorithm::CRC32C);
    }
}

TEST_F(ClientConfigurationTest, A_Write_Client_Has_Its_Own_Retry_Limit)
{
    using Strategy = Aws::S3Crt::S3CrtClientConfiguration::CrtRetryStrategyConfig::CrtRetryStrategyType;

    utils::temp::UnsetEnv write_retries(std::string("RUNAI_STREAMER_S3_WRITE_MAX_RETRIES"));
    utils::temp::UnsetEnv read_retries(std::string("RUNAI_STREAMER_S3_MAX_RETRIES"));

    {
        const ClientConfiguration write(true);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.crtRetryStrategyType, Strategy::EXPONENTIAL_BACKOFF);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.config.maxRetries, default_write_max_retries);

        const ClientConfiguration read;
        EXPECT_EQ(read.config.crtRetryStrategyConfig.crtRetryStrategyType, Strategy::NOT_SET);
    }

    utils::temp::Env read_limit(std::string("RUNAI_STREAMER_S3_MAX_RETRIES"), 3UL);
    {
        const ClientConfiguration write(true);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.config.maxRetries, default_write_max_retries) << "the read variable does not reach a write client";

        const ClientConfiguration read;
        EXPECT_EQ(read.config.crtRetryStrategyConfig.crtRetryStrategyType, Strategy::EXPONENTIAL_BACKOFF);
        EXPECT_EQ(read.config.crtRetryStrategyConfig.config.maxRetries, 3u);
    }

    utils::temp::Env write_limit(std::string("RUNAI_STREAMER_S3_WRITE_MAX_RETRIES"), 25UL);
    {
        const ClientConfiguration write(true);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.crtRetryStrategyType, Strategy::EXPONENTIAL_BACKOFF);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.config.maxRetries, 25u);

        const ClientConfiguration read;
        EXPECT_EQ(read.config.crtRetryStrategyConfig.config.maxRetries, 3u) << "the write variable does not reach a read client";
    }

    // The CRT takes a limit of 0 for its default limit, so no retries is a strategy of its own.
    utils::temp::Env no_retries(std::string("RUNAI_STREAMER_S3_WRITE_MAX_RETRIES"), 0UL);
    {
        const ClientConfiguration write(true);
        EXPECT_EQ(write.config.crtRetryStrategyConfig.crtRetryStrategyType, Strategy::NO_RETRY);
    }
}

}
