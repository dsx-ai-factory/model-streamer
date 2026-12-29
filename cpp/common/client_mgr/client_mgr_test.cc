/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */


#include "common/client_mgr/client_mgr.h"

#include <gtest/gtest.h>

#include <optional>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <thread>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/backend_api/object_storage/object_storage.h"
#include "common/storage_uri/storage_uri.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "utils/random/random.h"

namespace runai::llm::streamer::common
{

bool strequals(const char *a, const char *b) {
    if (a == nullptr && b == nullptr) {
        return true;
    }
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return strcmp(a, b) == 0;
}

struct Helper : IClient
{
    // owned copies: the config's strings belong to the caller and are gone once it returns
    using OptionalString = std::optional<std::string>;
    using Param = std::pair<OptionalString, OptionalString>;

    static OptionalString to_optional(const char * value)
    {
        return value == nullptr ? OptionalString() : OptionalString(value);
    }

    static std::vector<Param> copy_params(const common::backend_api::ObjectClientConfig_t & config)
    {
        std::vector<Param> params;
        for (size_t i = 0; i < config.num_initial_params; ++i)
        {
            params.emplace_back(to_optional(config.initial_params[i].key), to_optional(config.initial_params[i].value));
        }
        return params;
    }

    explicit Helper(const common::backend_api::ObjectClientConfig_t & config, bool write = false) :
        IClient(write),
        write(write),
        endpoint_url(to_optional(config.endpoint_url)),
        initial_params(copy_params(config)),
        counter(++global_counter),
        id(utils::random::number<size_t>())
    {
        if (create_hook) create_hook();
    }

    bool verify_credentials(const common::backend_api::ObjectClientConfig_t& other) const {
        if (throw_on_verify) {
            throw std::runtime_error("invalid configuration");
        }
        if (endpoint_url != to_optional(other.endpoint_url)) {
            return false;
        }
        if (initial_params.size() != other.num_initial_params) {
            return false;
        }
        for (size_t i = 0; i < initial_params.size(); ++i) {
            if (initial_params[i].first != to_optional(other.initial_params[i].key)) {
                return false;
            }
            if (initial_params[i].second != to_optional(other.initial_params[i].value)) {
                return false;
            }
        }
        return true;
    }

    bool stopped = false;
    void stop() { stopped = true; }

    const bool write;

    const OptionalString endpoint_url;
    const std::vector<Param> initial_params;
    static size_t global_counter;
    static bool throw_on_verify;
    static std::function<void()> create_hook;
    const size_t counter;

    const size_t id;
};

inline constexpr char HelperName[] = "Helper";

using ClientMgrHelper = ClientMgr<Helper, HelperName>;

size_t Helper::global_counter = 0;
bool Helper::throw_on_verify = false;
std::function<void()> Helper::create_hook;

struct ClientMgrTest : ::testing::Test
{
    ClientMgrTest() :
        uri(create_uri()),
        credentials(
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr)),
        params(uri, credentials, utils::random::number<size_t>(), 8)
    {}

    void TearDown() override
    {
        manager.clear();

        EXPECT_EQ(manager.size(), 0);
        EXPECT_EQ(manager.unused(), 0);
    }

    static std::shared_ptr<common::s3::StorageUri> create_uri()
    {
        return std::make_shared<common::s3::StorageUri>("s3://" + utils::random::string() + "/" + utils::random::string());
    }

    ClientMgrHelper manager;
    std::shared_ptr<common::s3::StorageUri> uri;
    common::s3::Credentials credentials;
    common::s3::S3ClientWrapper::Params params;
};

TEST_F(ClientMgrTest, Creation_Sanity)
{
    EXPECT_EQ(manager.size(), 0);
    EXPECT_EQ(manager.unused(), 0);
}

TEST_F(ClientMgrTest, Create_Client)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    Helper * helper = manager.pop(config);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 0);

    // used clients are not cleared
    manager.clear();
    EXPECT_EQ(manager.size(), 1);

    manager.push(helper);
    manager.clear();
    EXPECT_EQ(manager.size(), 0);
}

// A configuration that cannot be compared must not take an idle client out of the pool.
TEST_F(ClientMgrTest, Idle_Client_Survives_Failed_Verification)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);

    Helper * helper = manager.pop(config);
    manager.push(helper);
    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);

    Helper::throw_on_verify = true;
    EXPECT_THROW(manager.pop(config), std::runtime_error);
    Helper::throw_on_verify = false;

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);

    // the same client is still reusable
    EXPECT_EQ(manager.pop(config), helper);
    manager.push(helper);
}

TEST_F(ClientMgrTest, Reuse_Client)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    Helper * helper = manager.pop(config);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 0);

    manager.push(helper);
    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);

    const auto expected = helper->counter;

    unsigned n = utils::random::number(2, 20);
    for (unsigned i = 0; i < n; ++i)
    {
        const std::string path = utils::random::string();
        params.uri->path = path;
        std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
        const auto config = params.to_config(initial_params);
        Helper * helper = manager.pop(config);

        EXPECT_TRUE(helper->verify_credentials(config));
        EXPECT_EQ(helper->counter, expected);

        EXPECT_EQ(manager.size(), 1);
        EXPECT_EQ(manager.unused(), 0);

        manager.push(helper);
        EXPECT_EQ(manager.size(), 1);
        EXPECT_EQ(manager.unused(), 1);
    }
}

TEST_F(ClientMgrTest, Credentials_Changed)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    Helper * helper = manager.pop(config);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 0);

    manager.push(helper);
    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);

    auto expected = helper->counter;

    unsigned n = utils::random::number(2, 20);
    for (unsigned i = 0; i < n; ++i)
    {
        common::s3::Credentials new_credentials(
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr));

        auto new_uri = std::make_shared<common::s3::StorageUri>(*uri);
        new_uri->path = utils::random::string();
        common::s3::S3ClientWrapper::Params new_params(new_uri, new_credentials, utils::random::number<size_t>(), 8);
        std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
        const auto new_config = new_params.to_config(initial_params);
        bool changed = !helper->verify_credentials(new_config);
        // assign, do not shadow: a changed config destroys the previous client, so the outer pointer must follow
        helper = manager.pop(new_config);

        EXPECT_TRUE(helper->verify_credentials(new_config));

        EXPECT_EQ(helper->counter != expected, changed);

        expected = helper->counter;

        EXPECT_EQ(manager.size(), 1);
        EXPECT_EQ(manager.unused(), 0);

        manager.push(helper);
        EXPECT_EQ(manager.size(), 1);
        EXPECT_EQ(manager.unused(), 1);
    }
}

TEST_F(ClientMgrTest, Change_Bucket)
{
    std::set<Helper *> used;
    unsigned m = utils::random::number(2, 20);
    for (unsigned i = 0; i < m; ++i)
    {
        std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
        const auto config = params.to_config(initial_params);
        Helper * helper = manager.pop(config);

        EXPECT_EQ(manager.size(), i + 1);
        EXPECT_EQ(manager.unused(), 0);

        used.insert(helper);
    }

    for (auto helper : used)
    {
        manager.push(helper);
    }
    EXPECT_EQ(manager.unused(), m);

    unsigned n = utils::random::number(2, 20);
    auto uri_ = create_uri();
    while (uri_->bucket == uri->bucket)
    {
        uri_ = create_uri();
    }

    used.clear();
    for (unsigned i = 0; i < n; ++i)
    {
        const std::string path = utils::random::string();
        uri_->path = path;
        common::s3::S3ClientWrapper::Params new_params(uri_, credentials, utils::random::number<size_t>(), 8);
        std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
        const auto new_config = new_params.to_config(initial_params);
        Helper * helper = manager.pop(new_config);
        EXPECT_EQ(manager.unused(), (m > i + 1 ? m - i - 1 : 0));

        EXPECT_EQ(manager.size(), (m > i + 1 ? m : i + 1));
        used.insert(helper);
    }

    for (auto helper : used)
    {
        manager.push(helper);
    }
}

TEST_F(ClientMgrTest, Remove_Client)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    Helper * helper = manager.pop(config);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 0);

    manager.push(helper);
}

TEST_F(ClientMgrTest, Remove_Client_Is_Reentrant)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    Helper * helper = manager.pop(config);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 0);

    manager.push(helper);

    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);

    // push is reentrant
    EXPECT_NO_THROW(manager.push(helper));
    EXPECT_EQ(manager.size(), 1);
    EXPECT_EQ(manager.unused(), 1);
}

TEST_F(ClientMgrTest, ManagersHaveSeparatePoolsAndStopScopes)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    ClientMgrHelper second;
    auto first_client = manager.pop(config);
    auto second_client = second.pop(config);
    EXPECT_NE(first_client, second_client);
    EXPECT_EQ(first_client->manager(), &manager);
    EXPECT_EQ(second_client->manager(), &second);

    manager.stop();
    EXPECT_TRUE(first_client->stopped);
    EXPECT_FALSE(second_client->stopped);
    EXPECT_THROW(manager.pop(config), Exception);
    manager.push(first_client);
    manager.clear();
    EXPECT_EQ(manager.size(), 0u);
    EXPECT_EQ(second.size(), 1u);

    second.push(second_client);
    EXPECT_EQ(second.pop(config), second_client);
    second.push(second_client);
}

TEST_F(ClientMgrTest, IdleClientsStayInTheirOwnManager)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    auto first_client = manager.pop(config);
    manager.push(first_client);
    {
        ClientMgrHelper second;
        auto second_client = second.pop(config);
        EXPECT_NE(first_client, second_client);
        second.push(second_client);
        second.stop();
    }
    EXPECT_EQ(manager.size(), 1u);
    EXPECT_EQ(manager.unused(), 1u);
    EXPECT_EQ(manager.pop(config), first_client);
    EXPECT_FALSE(first_client->stopped);
    manager.push(first_client);
}

TEST_F(ClientMgrTest, StopDuringClientCreationRejectsTheClient)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    std::promise<void> started;
    std::promise<void> finish;
    auto release = finish.get_future();
    Helper::create_hook = [&]() { started.set_value(); release.wait(); };
    std::atomic<ResponseCode> result{ResponseCode::UnknownError};
    std::thread worker([&]()
    {
        try
        {
            manager.pop(config);
            result = ResponseCode::Success;
        }
        catch (const Exception & e)
        {
            result = e.error();
        }
    });
    EXPECT_EQ(started.get_future().wait_for(std::chrono::seconds(10)), std::future_status::ready);
    manager.stop();
    finish.set_value();
    worker.join();
    Helper::create_hook = nullptr;
    EXPECT_EQ(result.load(), ResponseCode::FinishedError);
    EXPECT_EQ(manager.size(), 0u);
}

TEST_F(ClientMgrTest, DestroyKeepsBorrowedAndIdleClientsAlive)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    auto guarded = new ClientMgrHelper;
    auto borrowed = guarded->pop(config);
    auto idle = guarded->pop(config);
    guarded->push(idle);

    ASSERT_EQ(ClientMgrHelper::destroy(guarded), ResponseCode::BusyError);
    EXPECT_EQ(guarded->size(), 2u);
    EXPECT_EQ(guarded->unused(), 1u);
    EXPECT_EQ(borrowed->manager(), guarded);
    EXPECT_FALSE(borrowed->stopped);
    EXPECT_EQ(guarded->pop(config), idle);
    guarded->push(idle);
    guarded->push(borrowed);
    EXPECT_EQ(ClientMgrHelper::destroy(guarded), ResponseCode::Success);
}

TEST_F(ClientMgrTest, DestroyDuringClientCreationIsRejected)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    auto guarded = new ClientMgrHelper;
    std::promise<void> started;
    std::promise<void> finish;
    auto release = finish.get_future();
    Helper::create_hook = [&]() { started.set_value(); release.wait(); };
    auto result = std::async(std::launch::async, [&]() { return guarded->pop(config); });
    const auto status = started.get_future().wait_for(std::chrono::seconds(10));
    EXPECT_EQ(status, std::future_status::ready);
    if (status == std::future_status::ready)
    {
        EXPECT_EQ(ClientMgrHelper::destroy(guarded), ResponseCode::BusyError);
    }
    finish.set_value();
    Helper * client = nullptr;
    EXPECT_NO_THROW(client = result.get());
    Helper::create_hook = nullptr;
    EXPECT_NE(client, nullptr);
    if (client != nullptr)
    {
        guarded->push(client);
    }
    EXPECT_EQ(ClientMgrHelper::destroy(guarded), ResponseCode::Success);
}

TEST_F(ClientMgrTest, FailedCreationDoesNotPreventDestruction)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    auto guarded = new ClientMgrHelper;
    Helper::create_hook = []() { throw std::runtime_error("client construction failed"); };
    EXPECT_THROW(guarded->pop(config), std::runtime_error);
    Helper::create_hook = nullptr;
    EXPECT_EQ(ClientMgrHelper::destroy(guarded), ResponseCode::Success);
}

// A read never gets a client built for uploads, and an upload never gets a read client, whatever is idle.
TEST_F(ClientMgrTest, WriteClientsAreKeptApartFromReadClients)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);

    auto writer = manager.pop_write(config);
    EXPECT_TRUE(writer->write);
    EXPECT_EQ(writer->manager(), &manager);
    manager.push(writer);

    auto reader = manager.pop(config);
    EXPECT_NE(reader, writer);
    EXPECT_FALSE(reader->write);
    EXPECT_EQ(manager.size(), 2u);
    EXPECT_EQ(manager.unused(), 1u);
    manager.push(reader);

    auto second_writer = manager.pop_write(config);
    EXPECT_EQ(second_writer, writer);
    auto third_writer = manager.pop_write(config);
    EXPECT_NE(third_writer, writer);
    EXPECT_NE(third_writer, reader);
    EXPECT_TRUE(third_writer->write);

    EXPECT_EQ(manager.pop(config), reader);
    EXPECT_EQ(manager.size(), 3u);
    EXPECT_EQ(manager.unused(), 0u);

    manager.push(reader);
    manager.push(second_writer);
    manager.push(third_writer);
    EXPECT_EQ(manager.unused(), 3u);
}

TEST_F(ClientMgrTest, StaleWriteClientIsReplaced)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);
    auto writer = manager.pop_write(config);
    const auto created = writer->counter;
    manager.push(writer);

    common::s3::S3ClientWrapper::Params other(create_uri(), common::s3::Credentials("other", "other", nullptr, nullptr, nullptr),
                                              utils::random::number<size_t>(), 8);
    std::vector<backend_api::ObjectConfigParam_t> other_params;
    const auto other_config = other.to_config(other_params);

    auto replaced = manager.pop_write(other_config);
    EXPECT_NE(replaced->counter, created);
    EXPECT_TRUE(replaced->write);
    EXPECT_EQ(manager.size(), 1u);
    manager.push(replaced);

    // a write client is recorded as one after its replacement too
    auto reader = manager.pop(other_config);
    EXPECT_NE(reader, replaced);
    manager.push(reader);
}

TEST_F(ClientMgrTest, StopAndDestroyCoverWriteClients)
{
    std::vector<backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);

    auto owned = new ClientMgrHelper;
    auto reader = owned->pop(config);
    auto writer = owned->pop_write(config);
    owned->push(reader);

    EXPECT_EQ(ClientMgrHelper::destroy(owned), ResponseCode::BusyError);

    owned->stop();
    EXPECT_TRUE(reader->stopped);
    EXPECT_TRUE(writer->stopped);
    EXPECT_THROW(owned->pop_write(config), Exception);

    owned->push(writer);
    EXPECT_EQ(ClientMgrHelper::destroy(owned), ResponseCode::Success);
}

}
