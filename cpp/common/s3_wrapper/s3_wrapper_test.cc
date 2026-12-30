/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/s3_wrapper/s3_wrapper.h"

#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <vector>

#include "common/exception/exception.h"
#include "utils/dylib/dylib.h"
#include "utils/random/random.h"
#include "utils/temp/env/env.h"
namespace runai::llm::streamer::common::s3
{

struct S3WrappertTest : ::testing::Test
{
    S3WrappertTest() :
        uri("s3://" + utils::random::string() + "/" + utils::random::string()),
        credentials(
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr),
            (utils::random::boolean() ? utils::random::string().c_str() : nullptr)),
        params(std::make_shared<StorageUri>(uri), credentials, utils::random::number<size_t>(), 8)
    {
        auto ptr = utils::random::number<uintptr_t>();
        request_id = reinterpret_cast<common::backend_api::ObjectRequestId_t>(ptr);
    }

    void TearDown() override
    {
        S3ClientWrapper::shutdown();
    }

    StorageUri uri;
    Credentials credentials;
    S3ClientWrapper::Params params;
    common::backend_api::ObjectRequestId_t request_id;
};

TEST_F(S3WrappertTest, Creation_Sanity)
{
    EXPECT_NO_THROW(S3ClientWrapper wrapper(params));
}

TEST_F(S3WrappertTest, Creation)
{
    utils::Dylib dylib("libstreamers3.so");
    auto verify_mock = dylib.dlsym<int(*)(void)>("runai_mock_s3_clients");
    EXPECT_EQ(verify_mock(), 0);

    {
        S3ClientWrapper wrapper(params);
        EXPECT_EQ(verify_mock(), 1);
    }
    S3ClientWrapper::shutdown();
    EXPECT_EQ(verify_mock(), 0);
}

TEST_F(S3WrappertTest, Read)
{
    S3ClientWrapper wrapper(params);
    Range range;
    auto response_code = wrapper.async_read(params, request_id, range, nullptr);
    EXPECT_EQ(response_code, common::ResponseCode::Success);
}

TEST_F(S3WrappertTest, Response)
{
    S3ClientWrapper wrapper(params);
    Range range;
    auto response_code = wrapper.async_read(params, request_id, range, nullptr);
    EXPECT_EQ(response_code, common::ResponseCode::Success);

    std::vector<backend_api::ObjectCompletionEvent_t> event_buffer;
    response_code = wrapper.async_read_response(event_buffer, 1);
    EXPECT_EQ(response_code, common::ResponseCode::Success);
    EXPECT_EQ(event_buffer.size(), 1);
    EXPECT_EQ(event_buffer.at(0).request_id, request_id);
    EXPECT_EQ(event_buffer.at(0).response_code, common::ResponseCode::Success);
}

TEST_F(S3WrappertTest, Cleanup)
{
    utils::Dylib dylib("libstreamers3.so");
    auto verify_mock = dylib.dlsym<int(*)(void)>("runai_mock_s3_clients");
    auto is_shutdown = dylib.dlsym<bool(*)(void)>("runai_mock_s3_is_shutdown");
    EXPECT_EQ(verify_mock(), 0);
    {
        S3ClientWrapper wrapper(params);
        Range range;
        wrapper.async_read(params, request_id, range, nullptr);

        EXPECT_EQ(verify_mock(), 1);

        S3ClientWrapper::shutdown();
        EXPECT_EQ(verify_mock(), 1);
        EXPECT_EQ(is_shutdown(), false); // client still holds reference to backend handle
    }

    S3ClientWrapper::shutdown();
    EXPECT_EQ(verify_mock(), 0);
    EXPECT_TRUE(is_shutdown()); // The SDK library remains loaded; the backend context is closed.
}

TEST_F(S3WrappertTest, Endpoint_Exists)
{
    auto endpoint = utils::random::string();
    utils::temp::UnsetEnv unset_s3_endpoint("AWS_ENDPOINT_URL_S3"); // would take precedence if set in the environment
    utils::temp::Env endpoint_env("AWS_ENDPOINT_URL", endpoint);

    Credentials credentials_;
    S3ClientWrapper::Params params_(std::make_shared<StorageUri>(uri), credentials_, utils::random::number<size_t>(), 8);
    S3ClientWrapper wrapper(params);

    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;

    EXPECT_EQ(params_.to_config(initial_params).endpoint_url, endpoint);
}

TEST_F(S3WrappertTest, Endpoint_In_Credentials)
{
    auto endpoint = utils::random::string();
    Credentials credentials_(nullptr, nullptr, nullptr, nullptr, endpoint.c_str());

    S3ClientWrapper::Params params_(std::make_shared<StorageUri>(uri), credentials_, utils::random::number<size_t>(), 8);
    S3ClientWrapper wrapper(params);

    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    EXPECT_EQ(params_.to_config(initial_params).endpoint_url, endpoint);
}

// Endpoint resolution: credentials endpoint > AWS_ENDPOINT_URL_S3 > AWS_ENDPOINT_URL > none (SDK default).
// Each test pins every variable involved, so the result does not depend on the ambient environment.
struct S3WrapperEndpointTest : S3WrappertTest
{
    // endpoint_url the client config carries for these credentials, or nullopt when none is set
    std::optional<std::string> resolved_endpoint(const Credentials & credentials_)
    {
        S3ClientWrapper::Params params_(std::make_shared<StorageUri>(uri), credentials_, utils::random::number<size_t>(), 8);
        std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
        const char * endpoint_url = params_.to_config(initial_params).endpoint_url;
        return endpoint_url == nullptr ? std::nullopt : std::optional<std::string>(endpoint_url);
    }

    utils::temp::UnsetEnv unset_s3_endpoint{"AWS_ENDPOINT_URL_S3"};
    utils::temp::UnsetEnv unset_endpoint{"AWS_ENDPOINT_URL"};
    utils::temp::UnsetEnv unset_override_flag{"RUNAI_STREAMER_OVERRIDE_ENDPOINT_URL"};
};

TEST_F(S3WrapperEndpointTest, No_Endpoint)
{
    EXPECT_EQ(resolved_endpoint(Credentials()), std::nullopt);
}

TEST_F(S3WrapperEndpointTest, S3_Specific_Endpoint)
{
    auto s3_endpoint = utils::random::string();
    utils::temp::Env s3_endpoint_env("AWS_ENDPOINT_URL_S3", s3_endpoint);

    EXPECT_EQ(resolved_endpoint(Credentials()), s3_endpoint);
}

TEST_F(S3WrapperEndpointTest, S3_Specific_Endpoint_Takes_Precedence_Over_Global)
{
    auto s3_endpoint = utils::random::string();
    auto global_endpoint = utils::random::string();
    utils::temp::Env s3_endpoint_env("AWS_ENDPOINT_URL_S3", s3_endpoint);
    utils::temp::Env global_endpoint_env("AWS_ENDPOINT_URL", global_endpoint);

    EXPECT_EQ(resolved_endpoint(Credentials()), s3_endpoint);
}

TEST_F(S3WrapperEndpointTest, Credentials_Endpoint_Takes_Precedence_Over_S3_Specific)
{
    auto credentials_endpoint = utils::random::string();
    utils::temp::Env s3_endpoint_env("AWS_ENDPOINT_URL_S3", utils::random::string());
    utils::temp::Env global_endpoint_env("AWS_ENDPOINT_URL", utils::random::string());

    EXPECT_EQ(resolved_endpoint(Credentials(nullptr, nullptr, nullptr, nullptr, credentials_endpoint.c_str())), credentials_endpoint);
}

TEST_F(S3WrapperEndpointTest, Empty_S3_Specific_Endpoint_Falls_Back_To_Global)
{
    // e.g. a k8s manifest templating AWS_ENDPOINT_URL_S3 to "" must not hide a real AWS_ENDPOINT_URL
    auto global_endpoint = utils::random::string();
    utils::temp::Env s3_endpoint_env("AWS_ENDPOINT_URL_S3", std::string(""));
    utils::temp::Env global_endpoint_env("AWS_ENDPOINT_URL", global_endpoint);

    EXPECT_EQ(resolved_endpoint(Credentials()), global_endpoint);
}

TEST_F(S3WrapperEndpointTest, Override_Disabled_Ignores_S3_Specific_Endpoint)
{
    utils::temp::Env s3_endpoint_env("AWS_ENDPOINT_URL_S3", utils::random::string());
    utils::temp::Env override_flag_env("RUNAI_STREAMER_OVERRIDE_ENDPOINT_URL", false);

    EXPECT_EQ(resolved_endpoint(Credentials()), std::nullopt);
}

TEST_F(S3WrappertTest, Shutdown_Policy)
{
    utils::Dylib dylib("libstreamers3.so");
    auto verify_mock = dylib.dlsym<int(*)(void)>("runai_mock_s3_clients");
    auto opens = dylib.dlsym<size_t(*)(void)>("runai_mock_s3_backend_opens");
    auto closes = dylib.dlsym<size_t(*)(void)>("runai_mock_s3_backend_closes");
    // set shutdown policy to on streamer shutdown
    auto set_shutdown_policy = dylib.dlsym<void(*)(common::backend_api::ObjectShutdownPolicy_t)>("runai_s3_mock_set_backend_shutdown_policy");
    set_shutdown_policy(common::backend_api::OBJECT_SHUTDOWN_POLICY_ON_STREAMER_SHUTDOWN);

    const size_t open_before = opens() - closes();

    EXPECT_EQ(verify_mock(), 0);
    {
        S3ClientWrapper wrapper(params);
        Range range;
        wrapper.async_read(params, request_id, range, nullptr);

        EXPECT_EQ(verify_mock(), 1);

        EXPECT_EQ(opens() - closes(), open_before + 1);

        EXPECT_NO_THROW(S3ClientWrapper::shutdown());
        EXPECT_EQ(opens() - closes(), open_before + 1); // client still holds reference to backend context
    }

    EXPECT_NO_THROW(S3ClientWrapper::shutdown());
    EXPECT_EQ(opens() - closes(), open_before);
}

// Plugin registry and backend contexts. Two libraries stand for two plugins: libstreamers3.so is the S3 mock and
// libstreamergcs.so is a copy of it, so each has statics of its own.
struct PluginRegistryTest : ::testing::Test
{
    using Policy = common::backend_api::ObjectShutdownPolicy_t;

    void SetUp() override
    {
        PluginRegistry::instance().reset();
        set_policy(Policy::OBJECT_SHUTDOWN_POLICY_ON_STREAMER_SHUTDOWN);
    }

    void TearDown() override
    {
        PluginRegistry::instance().set_loader(nullptr);
        PluginRegistry::instance().reset();
        set_policy(Policy::OBJECT_SHUTDOWN_POLICY_ON_PROCESS_EXIT);
    }

    void set_policy(Policy policy)
    {
        for (const auto & dylib : {&s3, &gcs})
        {
            (*dylib)->dlsym<void(*)(Policy)>("runai_s3_mock_set_backend_shutdown_policy")(policy);
        }
    }

    static size_t opens(const std::shared_ptr<utils::Dylib> & dylib) { return dylib->dlsym<size_t(*)()>("runai_mock_s3_backend_opens")(); }
    static size_t closes(const std::shared_ptr<utils::Dylib> & dylib) { return dylib->dlsym<size_t(*)()>("runai_mock_s3_backend_closes")(); }
    static size_t requests(const std::shared_ptr<utils::Dylib> & dylib) { return dylib->dlsym<size_t(*)()>("runai_mock_s3_requests")(); }

    static size_t loaded() { return PluginRegistry::instance().loaded().size(); }

    std::shared_ptr<utils::Dylib> s3 = std::make_shared<utils::Dylib>("libstreamers3.so");
    std::shared_ptr<utils::Dylib> gcs = std::make_shared<utils::Dylib>("libstreamergcs.so");
};

TEST_F(PluginRegistryTest, TwoContextsShareOneLibrary)
{
    const size_t opened = opens(s3);
    const size_t closed = closes(s3);
    {
        auto first = BackendContext::make(ObjectPluginType::ObjStorageS3);
        auto second = BackendContext::make(ObjectPluginType::ObjStorageS3);
        EXPECT_EQ(&first->api(), &second->api());
        EXPECT_EQ(loaded(), 1);
        EXPECT_EQ(opens(s3), opened + 2);

        // each client is created with its own context's handle, which the mock checks is open
        const S3ClientWrapper::Params params(std::make_shared<StorageUri>("s3://bucket/path"), Credentials(), 1024, 1);
        EXPECT_NO_THROW(S3ClientWrapper(first, params));
        EXPECT_NO_THROW(S3ClientWrapper(second, params));
    }
    EXPECT_EQ(opens(s3) - opened, closes(s3) - closed);
}

TEST_F(PluginRegistryTest, WindowsAndCancellationBelongToEachContext)
{
    auto window = s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_inflight_window");
    const S3ClientWrapper::Params params(std::make_shared<StorageUri>("s3://bucket/path"), Credentials(), 1024, 1);
    auto first = BackendContext::make(ObjectPluginType::ObjStorageS3);
    auto second = BackendContext::make(ObjectPluginType::ObjStorageS3);
    window(1024);
    S3ClientWrapper first_client(first, params);
    window(4096);
    S3ClientWrapper second_client(second, params);
    EXPECT_EQ(first_client.max_inflight_bytes(), 1024u);
    EXPECT_EQ(second_client.max_inflight_bytes(), 4096u);

    first->stop();
    EXPECT_EQ(first_client.async_read(params, 1, Range(), nullptr), ResponseCode::FinishedError);
    EXPECT_EQ(second_client.async_read(params, 2, Range(), nullptr), ResponseCode::Success);
    window(static_cast<size_t>(-1));
}

TEST_F(PluginRegistryTest, FailedManagerCreationClosesBackend)
{
    auto fail = s3->dlsym<void(*)(int)>("runai_mock_s3_set_create_manager_response");
    const auto opened = opens(s3);
    const auto closed = closes(s3);
    fail(static_cast<int>(ResponseCode::UnknownError));
    EXPECT_THROW(BackendContext::make(ObjectPluginType::ObjStorageS3), Exception);
    EXPECT_EQ(opens(s3), opened + 1);
    EXPECT_EQ(closes(s3), closed + 1);
    EXPECT_EQ(loaded(), 0);
    fail(static_cast<int>(ResponseCode::Success));
    EXPECT_NO_THROW(BackendContext::make(ObjectPluginType::ObjStorageS3));
}

TEST_F(PluginRegistryTest, FailedDestructionKeepsTheManagerForRetry)
{
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    const auto manager = context->manager_handle();
    const S3ClientWrapper::Params params(std::make_shared<StorageUri>("s3://bucket/path"), Credentials(), 1024, 1);
    {
        S3ClientWrapper client(context, params);
        EXPECT_THROW(context->cleanup(), Exception);
        EXPECT_EQ(context->manager_handle(), manager);
    }
    EXPECT_NO_THROW(context->cleanup());
    EXPECT_EQ(context->manager_handle(), nullptr);
}

TEST_F(PluginRegistryTest, UnknownMockManagerReturnsError)
{
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    common::backend_api::ObjectClientConfig_t config{};
    common::backend_api::ObjectClientHandle_t client = nullptr;
    EXPECT_EQ(context->api().manager_get_client(nullptr, context->backend_handle(), &config, &client),
              ResponseCode::UnknownError);
}

TEST_F(PluginRegistryTest, UnknownMockClientReturnsError)
{
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    common::backend_api::ObjectCompletionEvent_t event{};
    unsigned count = 0;
    EXPECT_EQ(context->api().wait_for_completions(nullptr, &event, 1, &count,
              common::backend_api::OBJECT_WAIT_MODE_NON_BLOCKING), ResponseCode::UnknownError);
}

TEST_F(PluginRegistryTest, RemovedPluginEntryPointsAreNotExported)
{
    for (const char * symbol : {"obj_create_client", "obj_remove_client", "obj_cancel_all_reads", "obj_remove_all_clients"})
    {
        EXPECT_THROW(s3->dlsym<void(*)()>(symbol), std::exception);
    }
}

TEST_F(PluginRegistryTest, LibraryUnloadsWhenTheLastContextGoes)
{
    auto first = BackendContext::make(ObjectPluginType::ObjStorageS3);
    auto second = BackendContext::make(ObjectPluginType::ObjStorageS3);

    first.reset();
    EXPECT_EQ(loaded(), 1);   // the second context still uses it

    second.reset();
    EXPECT_EQ(loaded(), 0);
}

TEST_F(PluginRegistryTest, LibraryStaysLoadedUntilProcessExit)
{
    set_policy(Policy::OBJECT_SHUTDOWN_POLICY_ON_PROCESS_EXIT);
    const size_t closed = closes(s3);
    {
        auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    }
    EXPECT_EQ(loaded(), 1);
    EXPECT_EQ(closes(s3), closed + 1);

    // a streamer that comes later reuses the loaded library
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    EXPECT_EQ(loaded(), 1);
}

TEST_F(PluginRegistryTest, LibraryLoadsAgainAfterUnload)
{
    { auto context = BackendContext::make(ObjectPluginType::ObjStorageS3); }
    EXPECT_EQ(loaded(), 0);

    EXPECT_NO_THROW(BackendContext::make(ObjectPluginType::ObjStorageS3));
    EXPECT_EQ(loaded(), 0);
}

TEST_F(PluginRegistryTest, MixedPluginsInOneProcess)
{
    const auto s3_uri = std::make_shared<StorageUri>("s3://bucket/object");
    const auto gcs_uri = std::make_shared<StorageUri>("gs://bucket/object");
    S3ClientWrapper::Params s3_params(s3_uri, 8 * 1024 * 1024, 1);
    S3ClientWrapper::Params gcs_params(gcs_uri, 8 * 1024 * 1024, 1);

    auto s3_context = BackendContext::make(BackendContext::get_libstreamers_plugin_type(s3_uri));
    auto gcs_context = BackendContext::make(BackendContext::get_libstreamers_plugin_type(gcs_uri));
    EXPECT_EQ(loaded(), 2);

    S3ClientWrapper s3_client(s3_context, s3_params);
    S3ClientWrapper gcs_client(gcs_context, gcs_params);

    const size_t s3_before = requests(s3);
    const size_t gcs_before = requests(gcs);
    Range range;
    EXPECT_EQ(s3_client.async_read(s3_params, 1, range, nullptr), common::ResponseCode::Success);
    EXPECT_EQ(requests(s3), s3_before + 1);
    EXPECT_EQ(requests(gcs), gcs_before);   // the GCS plugin did not see the S3 read

    EXPECT_EQ(gcs_client.async_read(gcs_params, 2, range, nullptr), common::ResponseCode::Success);
    EXPECT_EQ(requests(s3), s3_before + 1);
    EXPECT_EQ(requests(gcs), gcs_before + 1);
}

TEST_F(PluginRegistryTest, ClosingOnePluginLeavesTheOtherReading)
{
    const auto s3_uri = std::make_shared<StorageUri>("s3://bucket/object");
    S3ClientWrapper::Params s3_params(s3_uri, 8 * 1024 * 1024, 1);

    auto s3_context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    S3ClientWrapper s3_client(s3_context, s3_params);
    {
        auto gcs_context = BackendContext::make(ObjectPluginType::ObjStorageGCS);
        gcs_context->cleanup();
    }
    EXPECT_EQ(loaded(), 1);   // the GCS library is gone, the S3 one is not

    Range range;
    EXPECT_EQ(s3_client.async_read(s3_params, 1, range, nullptr), common::ResponseCode::Success);
}

TEST_F(PluginRegistryTest, MissingLibraryFailsOnlyThatPlugin)
{
    // no libstreamerazure.so exists in this test
    try
    {
        BackendContext::make(ObjectPluginType::ObjStorageAzure);
        FAIL() << "expected the load to fail";
    }
    catch (const common::Exception & e)
    {
        EXPECT_EQ(e.error(), common::ResponseCode::AzureBlobNotSupported);
    }

    EXPECT_EQ(loaded(), 0);
    EXPECT_NO_THROW(BackendContext::make(ObjectPluginType::ObjStorageS3));
    EXPECT_EQ(loaded(), 0);   // that context is already gone
}

TEST_F(PluginRegistryTest, FailedLoadIsNotCached)
{
    std::atomic<int> calls(0);
    PluginRegistry::instance().set_loader([&](const ObjectPluginType & type) -> std::shared_ptr<PluginLibrary>
    {
        if (++calls == 1)
        {
            throw common::Exception(common::ResponseCode::GCSNotSupported);
        }
        return std::make_shared<PluginLibrary>(type);
    });

    EXPECT_THROW(PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageGCS), common::Exception);
    EXPECT_EQ(loaded(), 0);

    auto library = PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageGCS);
    EXPECT_NE(library, nullptr);
    EXPECT_EQ(calls, 2);
}

TEST_F(PluginRegistryTest, FailedLoadDoesNotAffectAnotherPlugin)
{
    PluginRegistry::instance().set_loader([&](const ObjectPluginType & type) -> std::shared_ptr<PluginLibrary>
    {
        if (type == ObjectPluginType::ObjStorageGCS)
        {
            throw common::Exception(common::ResponseCode::GCSNotSupported);
        }
        return std::make_shared<PluginLibrary>(type);
    });

    auto s3_library = PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageS3);
    EXPECT_THROW(PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageGCS), common::Exception);

    EXPECT_EQ(loaded(), 1);
    EXPECT_EQ(PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageS3), s3_library);
}

TEST_F(PluginRegistryTest, OpenFailureReachesOnlyThatStreamer)
{
    gcs->dlsym<void(*)(int)>("runai_mock_s3_set_open_backend_response")(static_cast<int>(common::ResponseCode::FileAccessError));

    auto s3_context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    try
    {
        BackendContext::make(ObjectPluginType::ObjStorageGCS);
        FAIL() << "expected the open to fail";
    }
    catch (const common::Exception & e)
    {
        EXPECT_EQ(e.error(), common::ResponseCode::FileAccessError);
    }

    // the library of the failed open is released, the S3 context is intact
    EXPECT_EQ(loaded(), 1);
    EXPECT_EQ(opens(gcs), closes(gcs));

    gcs->dlsym<void(*)(int)>("runai_mock_s3_set_open_backend_response")(-1);
    EXPECT_NO_THROW(BackendContext::make(ObjectPluginType::ObjStorageGCS));
}

TEST_F(PluginRegistryTest, StreamerWithoutBackendNeverTouchesPlugins)
{
    EXPECT_NO_THROW(S3ClientWrapper::stop());
    EXPECT_NO_THROW(S3ClientWrapper::shutdown());
    EXPECT_EQ(loaded(), 0);   // neither call loaded anything
}

TEST_F(PluginRegistryTest, ConcurrentFirstUseLoadsOnce)
{
    constexpr unsigned threads = 8;
    std::atomic<int> calls(0);
    std::atomic<unsigned> entered(0);
    PluginRegistry::instance().set_loader([&](const ObjectPluginType & type)
    {
        ++calls;
        // hold the load until every thread has set out to acquire the library
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (entered < threads && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        return std::make_shared<PluginLibrary>(type);
    });

    std::vector<std::shared_ptr<PluginLibrary>> libraries(threads);
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < threads; ++i)
    {
        workers.emplace_back([&, i]()
        {
            ++entered;
            libraries[i] = PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageS3);
        });
    }
    for (auto & worker : workers)
    {
        worker.join();
    }

    EXPECT_EQ(calls, 1);
    for (const auto & library : libraries)
    {
        EXPECT_EQ(library, libraries[0]);
    }
}

TEST_F(PluginRegistryTest, DifferentPluginsLoadInParallel)
{
    std::mutex mutex;
    std::condition_variable cv;
    unsigned in_flight = 0;
    bool timed_out = false;
    PluginRegistry::instance().set_loader([&](const ObjectPluginType & type)
    {
        std::unique_lock<std::mutex> lock(mutex);
        ++in_flight;
        cv.notify_all();
        // each load waits for the other to start: it never does if a load holds a lock that blocks the other
        if (!cv.wait_for(lock, std::chrono::seconds(10), [&]() { return in_flight == 2; }))
        {
            timed_out = true;
        }
        lock.unlock();
        return std::make_shared<PluginLibrary>(type);
    });

    std::shared_ptr<PluginLibrary> s3_library, gcs_library;
    std::thread first([&]() { s3_library = PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageS3); });
    std::thread second([&]() { gcs_library = PluginRegistry::instance().acquire(ObjectPluginType::ObjStorageGCS); });
    first.join();
    second.join();

    EXPECT_FALSE(timed_out);
    EXPECT_NE(s3_library, nullptr);
    EXPECT_NE(gcs_library, nullptr);
}

// Uploads through the wrapper, against the mock plugin.
struct UploadTest : PluginRegistryTest
{
    using Code = common::ResponseCode;

    // The bytes of one object and the end of its upload.
    struct Source
    {
        explicit Source(size_t size) : data(utils::random::buffer(size)) {}

        static size_t read(void * context, char * destination, size_t length)
        {
            auto & self = *static_cast<Source *>(context);
            {
                auto lock = std::unique_lock<std::mutex>(self.mutex);
                self.released.wait_for(lock, std::chrono::seconds(30), [&self]() { return !self.held; });
            }
            if (self.fail_at <= self.offset)
            {
                return common::backend_api::OBJECT_WRITE_FAILED;
            }
            const size_t count = std::min(length, self.data.size() - self.offset);
            std::copy_n(self.data.data() + self.offset, count, destination);
            self.offset += count;
            ++self.calls;
            return count;
        }

        static void ended(void * context, Code result)
        {
            static_cast<Source *>(context)->done.set_value(result);
        }

        void release()
        {
            {
                const auto lock = std::unique_lock<std::mutex>(mutex);
                held = false;
            }
            released.notify_all();
        }

        Code wait()
        {
            auto result = done.get_future();
            if (result.wait_for(std::chrono::seconds(30)) != std::future_status::ready)
            {
                // The plugin may still call this source, so the test cannot go on and free it.
                ADD_FAILURE() << "the upload did not end";
                std::abort();
            }
            return result.get();
        }

        std::vector<uint8_t> data;
        size_t offset = 0;
        size_t calls = 0;
        size_t fail_at = static_cast<size_t>(-1);
        std::promise<Code> done;

        // while held, read gives no bytes
        std::mutex mutex;
        std::condition_variable released;
        bool held = false;
    };

    void TearDown() override
    {
        s3->dlsym<void(*)(Code, size_t)>("runai_mock_s3_fail_uploads")(Code::Success, static_cast<size_t>(-1));
        s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1024 * 1024);
        PluginRegistryTest::TearDown();
    }

    size_t stored_size() { return s3->dlsym<size_t(*)(const char *)>("runai_mock_s3_object_size")(path.c_str()); }

    std::vector<uint8_t> stored()
    {
        std::vector<uint8_t> object(stored_size() == static_cast<size_t>(-1) ? 0 : stored_size());
        s3->dlsym<size_t(*)(const char *, char *, size_t)>("runai_mock_s3_read_object")(path.c_str(), reinterpret_cast<char *>(object.data()), object.size());
        return object;
    }

    const std::string path = "s3://bucket/" + utils::random::string();
    const S3ClientWrapper::Params params{std::make_shared<StorageUri>(path), Credentials(), 1024, 1};
};

TEST_F(UploadTest, ObjectIsStoredWhenTheUploadEnds)
{
    s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1000);
    Source source(10 * 1000 + 17);
    {
        S3ClientWrapper writer(BackendContext::make(ObjectPluginType::ObjStorageS3), params, true);
        ASSERT_EQ(writer.upload_start(path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::Success);
        EXPECT_EQ(source.wait(), Code::Success);
    }
    EXPECT_EQ(source.calls, 11u);
    EXPECT_EQ(stored(), source.data);
}

// With no size the object ends at the first read that returns fewer bytes than asked.
TEST_F(UploadTest, UnknownSizeEndsAtAShortRead)
{
    s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(4096);
    for (size_t size : {size_t(0), size_t(100), size_t(4096), size_t(3 * 4096 + 1)})
    {
        Source source(size);
        S3ClientWrapper writer(BackendContext::make(ObjectPluginType::ObjStorageS3), params, true);
        ASSERT_EQ(writer.upload_start(path.c_str(), 0, Source::read, &source, Source::ended, &source), Code::Success);
        EXPECT_EQ(source.wait(), Code::Success);
        EXPECT_EQ(stored(), source.data);
    }
}

TEST_F(UploadTest, FailingSourceStoresNothing)
{
    s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1000);
    Source source(5000);
    source.fail_at = 2000;
    S3ClientWrapper writer(BackendContext::make(ObjectPluginType::ObjStorageS3), params, true);
    ASSERT_EQ(writer.upload_start(path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::Success);
    EXPECT_EQ(source.wait(), Code::FileAccessError);
    EXPECT_EQ(source.calls, 2u);
    EXPECT_EQ(stored_size(), static_cast<size_t>(-1));
}

TEST_F(UploadTest, StoreFailureIsReportedOnceAndStoresNothing)
{
    s3->dlsym<void(*)(Code, size_t)>("runai_mock_s3_fail_uploads")(Code::FileAccessError, 3000);
    s3->dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1000);
    Source source(5000);
    S3ClientWrapper writer(BackendContext::make(ObjectPluginType::ObjStorageS3), params, true);
    ASSERT_EQ(writer.upload_start(path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::Success);
    EXPECT_EQ(source.wait(), Code::FileAccessError);
    EXPECT_EQ(source.calls, 3u);
    EXPECT_EQ(stored_size(), static_cast<size_t>(-1));
}

TEST_F(UploadTest, WriteClientsAreBorrowedApartFromReadClients)
{
    auto write_clients = s3->dlsym<int(*)()>("runai_mock_s3_write_clients");
    auto clients = s3->dlsym<int(*)()>("runai_mock_s3_clients");
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    {
        S3ClientWrapper writer(context, params, true);
        EXPECT_EQ(write_clients(), 1);
    }
    {
        // the idle write client is not reused for reading
        S3ClientWrapper reader(context, params);
        EXPECT_EQ(clients(), 2);
        EXPECT_EQ(write_clients(), 1);

        Source source(10);
        EXPECT_EQ(reader.upload_start(path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::InvalidParameterError);
    }
    {
        S3ClientWrapper writer(context, params, true);
        EXPECT_EQ(clients(), 2);
    }
}

TEST_F(UploadTest, SecondUploadOnABusyClientIsRefused)
{
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    S3ClientWrapper writer(context, params, true);

    Source first(4096);
    first.held = true;
    ASSERT_EQ(writer.upload_start(path.c_str(), first.data.size(), Source::read, &first, Source::ended, &first), Code::Success);

    Source second(10);
    EXPECT_EQ(writer.upload_start(path.c_str(), second.data.size(), Source::read, &second, Source::ended, &second), Code::BusyError);
    EXPECT_EQ(second.calls, 0u);

    first.release();
    EXPECT_EQ(first.wait(), Code::Success);
    EXPECT_EQ(stored(), first.data);

    Source third(10);
    ASSERT_EQ(writer.upload_start(path.c_str(), third.data.size(), Source::read, &third, Source::ended, &third), Code::Success);
    EXPECT_EQ(third.wait(), Code::Success);
}

// A client that was taken back while it uploads would be handed, busy, to the next borrower.
TEST_F(UploadTest, ClientIsNotReleasedWhileItsUploadRuns)
{
    namespace api = common::backend_api;
    api::ObjectBackendHandle_t backend = nullptr;
    api::ObjectManagerHandle_t manager = nullptr;
    api::ObjectClientHandle_t client = nullptr;
    api::ObjectClientConfig_t config{};
    config.default_storage_chunk_size = 1024;
    config.concurrent_readers = 1;

    ASSERT_EQ(s3->dlsym<api::ResponseCode_t(*)(api::ObjectBackendHandle_t *)>("obj_open_backend")(&backend), Code::Success);
    ASSERT_EQ(s3->dlsym<api::ResponseCode_t(*)(api::ObjectManagerHandle_t *)>("obj_create_manager")(&manager), Code::Success);
    ASSERT_EQ(s3->dlsym<api::ResponseCode_t(*)(api::ObjectManagerHandle_t, api::ObjectBackendHandle_t, const api::ObjectClientConfig_t *,
                                               api::ObjectClientHandle_t *)>("obj_manager_get_write_client")(manager, backend, &config, &client),
              Code::Success);
    const auto upload_start = s3->dlsym<api::ResponseCode_t(*)(api::ObjectClientHandle_t, const char *, size_t, api::ObjectWriteSource_t, void *,
                                                               api::ObjectWriteDone_t, void *)>("obj_upload_start");
    const auto release = s3->dlsym<api::ResponseCode_t(*)(api::ObjectClientHandle_t)>("obj_release_client");

    Source source(4096);
    source.held = true;
    ASSERT_EQ(upload_start(client, path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::Success);
    EXPECT_EQ(release(client), Code::BusyError);

    source.release();
    EXPECT_EQ(source.wait(), Code::Success);
    EXPECT_EQ(release(client), Code::Success);

    EXPECT_EQ(s3->dlsym<api::ResponseCode_t(*)(api::ObjectManagerHandle_t)>("obj_destroy_manager")(manager), Code::Success);
    EXPECT_EQ(s3->dlsym<api::ResponseCode_t(*)(api::ObjectBackendHandle_t)>("obj_close_backend")(backend), Code::Success);
}

// The plugin frees the client before the done callback, so the callback may start the client's next upload.
TEST_F(UploadTest, DoneCallbackStartsTheNextUpload)
{
    struct Chain
    {
        static void first_ended(void * context, Code result)
        {
            auto & self = *static_cast<Chain *>(context);
            self.started = self.writer.upload_start(self.path.c_str(), self.second.data.size(), Source::read, &self.second, Source::ended, &self.second);
            // Destroys a manager on the thread of the upload that has just ended.
            self.idle.reset();
            Source::ended(&self.first, result);
        }

        S3ClientWrapper & writer;
        const std::string & path;
        std::shared_ptr<BackendContext> idle;
        Source first{4096};
        Source second{10};
        Code started = Code::UnknownError;
    };

    S3ClientWrapper writer(BackendContext::make(ObjectPluginType::ObjStorageS3), params, true);
    Chain chain{writer, path, BackendContext::make(ObjectPluginType::ObjStorageS3)};
    ASSERT_EQ(writer.upload_start(path.c_str(), chain.first.data.size(), Source::read, &chain.first, Chain::first_ended, &chain), Code::Success);
    EXPECT_EQ(chain.first.wait(), Code::Success);
    EXPECT_EQ(chain.started, Code::Success);
    EXPECT_EQ(chain.second.wait(), Code::Success);
    EXPECT_EQ(stored(), chain.second.data);
}

TEST_F(UploadTest, StoppedManagerStartsNoUpload)
{
    auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
    S3ClientWrapper writer(context, params, true);
    context->stop();
    Source source(10);
    EXPECT_EQ(writer.upload_start(path.c_str(), source.data.size(), Source::read, &source, Source::ended, &source), Code::FinishedError);
    EXPECT_EQ(s3->dlsym<size_t(*)()>("runai_mock_s3_uploads")(), 0u);
}

// A plugin that lacks any entry point of the write feature still loads and reads; only a write client is refused.
TEST_F(UploadTest, PluginWithoutTheWriteFeature)
{
    struct Lacks
    {
        bool write_client;
        bool upload_start;
    };

    for (const auto lacks : {Lacks{true, true}, Lacks{false, true}, Lacks{true, false}})
    {
        PluginRegistry::instance().reset();
        PluginRegistry::instance().set_loader([lacks](const ObjectPluginType & type)
        {
            auto library = std::make_shared<PluginLibrary>(type);
            if (lacks.write_client)
            {
                library->api.manager_get_write_client = nullptr;
            }
            if (lacks.upload_start)
            {
                library->api.upload_start = nullptr;
            }
            return library;
        });

        auto context = BackendContext::make(ObjectPluginType::ObjStorageS3);
        EXPECT_FALSE(context->api().supports_write());
        EXPECT_NO_THROW(S3ClientWrapper(context, params));
        try
        {
            S3ClientWrapper writer(context, params, true);
            FAIL() << "expected a write client to be refused";
        }
        catch (const Exception & e)
        {
            EXPECT_EQ(e.error(), Code::InvalidParameterError);
        }
    }
}

TEST(BackendHandle, GetPluginType_S3)
{
    auto storage_uri = std::make_shared<StorageUri>("s3://bucket/path");
    ObjectPluginType plugin_type = BackendContext::get_libstreamers_plugin_type(storage_uri);
    EXPECT_EQ(plugin_type, ObjectPluginType::ObjStorageS3);
}

TEST(BackendHandle, GetPluginType_GCS)
{
    auto storage_uri = std::make_shared<StorageUri>("gs://bucket/path");
    ObjectPluginType plugin_type = BackendContext::get_libstreamers_plugin_type(storage_uri);
    EXPECT_EQ(plugin_type, ObjectPluginType::ObjStorageGCS);
}

// A typed field rather than a dictionary entry, so it needs no key, no parsing and no validation -
// and GCS and Azure divide by the same number the streamer resolved.
TEST(Params, The_Reader_Count_Reaches_The_Client_Config)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;

    const S3ClientWrapper::Params params(std::make_shared<StorageUri>("s3://bucket/path"), Credentials(),
                                         8 * 1024 * 1024, 8);

    EXPECT_EQ(params.to_config(initial_params).concurrent_readers, 8u);
}

// The short constructor takes no credentials, and must still carry the count: it is not a default,
// so an overload that dropped it would divide by a number nobody chose.
TEST(Params, The_Reader_Count_Survives_The_Credentialless_Constructor)
{
    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;

    const S3ClientWrapper::Params params(std::make_shared<StorageUri>("s3://bucket/path"), 8 * 1024 * 1024, 4);

    EXPECT_EQ(params.to_config(initial_params).concurrent_readers, 4u);
}

}; // namespace runai::llm::streamer::common::s3
