/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sai Nivedh
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/s3_mock/s3_mock.h"

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <thread>

#include "common/s3_credentials/s3_credentials.h"

#include "utils/logging/logging.h"
#include "utils/random/random.h"
#include "utils/env/env.h"

namespace runai::llm::streamer::common::s3
{

std::set<common::backend_api::ObjectClientHandle_t> __mock_clients;
std::map<common::backend_api::ObjectClientHandle_t /* client */, std::set<common::backend_api::ObjectRequestId_t /* request id */>> __mock_client_requests;
std::set<common::backend_api::ObjectClientHandle_t> __mock_unused;
std::map<std::string, std::string> __mock_last_client_config;
unsigned __mock_response_time_ms = 0;
std::mutex __mutex;
std::atomic<bool> __forced_stop(false);
struct MockManager
{
    std::atomic<bool> stopped{false};
};
std::map<void *, std::unique_ptr<MockManager>> __managers;
std::map<void *, MockManager *> __client_managers;
std::map<void *, std::map<std::string, std::string>> __client_configs;
std::map<uintptr_t, size_t> __backend_windows;
std::atomic<int> __forced_manager_response{0};
void (*__destroy_callback)() = nullptr;
// obj_open_backend / obj_close_backend calls that succeeded. Every streamer opens its own backend, so several are open at once.
std::atomic<size_t> __backend_opens(0);
std::atomic<size_t> __backend_closes(0);
// handles that obj_open_backend returned and obj_close_backend has not yet closed; guarded by __mutex
std::set<uintptr_t> __open_backend_handles;
uintptr_t __next_backend_handle = 1;
// completion gate: while held, obj_wait_for_completions blocks (before taking __mutex) until released or stopped
std::mutex __gate_mutex;
std::condition_variable __gate_cv;
bool __gate_held = false;
std::atomic<unsigned> __gate_waiting(0);
// forced obj_open_backend result of this library copy; -1 = not forced (RUNAI_STREAMER_S3_MOCK_RESPONSE_CODE applies)
std::atomic<int> __forced_open_response(-1);
// in-flight window (bytes) reported by obj_get_backend_config("max_inflight_bytes").
// default SIZE_MAX = unbounded (no window); set via runai_mock_s3_set_inflight_window.
std::atomic<size_t> __mock_max_inflight_bytes{static_cast<size_t>(-1)};
// peak per-client in-flight (submitted-but-not-completed) request count, for window tests
std::atomic<size_t> __mock_max_concurrent{0};
std::atomic<size_t> __mock_requests{0};
// requests whose path matched __mock_failing_path at submission time; their completion
// events are reported with FileAccessError instead of the global response code, for
// per-file error-isolation tests. __mock_failing_path is a substring match; empty = none.
// Keyed by (client, request_id): request ids (chunk handles) are only unique per client
// (each worker owns a client and a per-worker handle counter), so a flat request-id set would
// cross-attribute the mark when two clients reuse the same handle number.
std::string __mock_failing_path;
std::set<std::pair<common::backend_api::ObjectClientHandle_t, common::backend_api::ObjectRequestId_t>> __mock_failing_requests;
// Per-attempt completion overrides for deterministic retry tests. The same chunk handle may appear more
// than once sequentially; the override is consumed when its completion is returned, before a retry submits
// that handle again.
unsigned __mock_read_failures_remaining = 0;
common::ResponseCode __mock_read_failure_code = common::ResponseCode::RetryableFileAccessError;
size_t __mock_total_read_requests = 0;
std::map<std::pair<common::backend_api::ObjectClientHandle_t, common::backend_api::ObjectRequestId_t>, common::ResponseCode> __mock_completion_overrides;
// peak number of completion events returned by a single obj_wait_for_completions call,
// for batch (max_responses > 1) tests
std::atomic<size_t> __mock_max_events_per_wait{0};
// when set, obj_wait_for_completions appends a FinishedError sentinel event (handle 0) once
// the ready requests are drained - mimicking the azure/gcs plugins, which pop their responder
// up to max_events and emit the SharedQueue "finished" sentinel. Used to test that the worker
// tolerates the sentinel rather than treating handle 0 as an unknown completion.
std::atomic<bool> __mock_append_finished_sentinel{false};
common::backend_api::ObjectShutdownPolicy_t __shutdown_policy = common::backend_api::OBJECT_SHUTDOWN_POLICY_ON_PROCESS_EXIT;

std::set<common::backend_api::ObjectClientHandle_t> __mock_write_clients;
std::map<common::backend_api::ObjectClientHandle_t, std::thread> __mock_upload_threads;
// Upload threads left for a later teardown, because the call that would join them came from their own done callback.
std::vector<std::thread> __mock_chained_upload_threads;
std::set<common::backend_api::ObjectClientHandle_t> __mock_uploading;
std::map<std::string, std::string> __mock_objects;
size_t __mock_uploads = 0;
size_t __mock_upload_part_size = 1024 * 1024;
unsigned __mock_upload_part_delay_ms = 0;
common::ResponseCode __mock_upload_failure = common::ResponseCode::Success;
size_t __mock_upload_failure_after = static_cast<size_t>(-1);
std::mutex __upload_gate_mutex;
std::condition_variable __upload_gate_cv;
bool __upload_gate_held = false;

std::vector<std::pair<std::string, size_t>> __mock_files;
common::backend_api::ResponseCode_t __mock_list_files_response = common::ResponseCode::Success;
int __mock_last_list_files_is_recursive = -1;

void runai_s3_mock_set_backend_shutdown_policy(common::backend_api::ObjectShutdownPolicy_t policy)
{
    __shutdown_policy = policy;
}

common::backend_api::ResponseCode_t obj_open_backend(common::backend_api::ObjectBackendHandle_t* out_backend_handle)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    const int forced = __forced_open_response.load();
    auto response_code = common::response_code_from(forced != -1 ? forced :
        utils::getenv<int>("RUNAI_STREAMER_S3_MOCK_RESPONSE_CODE", static_cast<int>(common::ResponseCode::Success)));
    if (response_code != common::ResponseCode::Success)
    {
        LOG(ERROR) << "S3 mock backend not opened";
        return response_code;
    }

    const auto handle = __next_backend_handle++;
    __open_backend_handles.insert(handle);
    __backend_windows[handle] = static_cast<size_t>(-1);
    *out_backend_handle = reinterpret_cast<common::backend_api::ObjectBackendHandle_t>(handle);
    ++__backend_opens;
    return response_code;
}

common::backend_api::ResponseCode_t obj_close_backend(common::backend_api::ObjectBackendHandle_t backend_handle)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    // Read-failure injection must not prevent teardown from closing a backend.
    if (__open_backend_handles.erase(reinterpret_cast<uintptr_t>(backend_handle)) == 0)
    {
        LOG(ERROR) << "S3 mock backend handle " << backend_handle << " is not open";
        return common::ResponseCode::UnknownError;
    }

    __backend_windows.erase(reinterpret_cast<uintptr_t>(backend_handle));
    ++__backend_closes;
    return common::ResponseCode::Success;
}

common::backend_api::ObjectShutdownPolicy_t obj_get_backend_shutdown_policy()
{
    return __shutdown_policy;
}

common::backend_api::ResponseCode_t obj_get_backend_config(common::backend_api::ObjectBackendHandle_t backend_handle,
                                                           const char* key,
                                                           char* out_value_buffer,
                                                           unsigned int* in_out_buffer_len)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    if (!key || !out_value_buffer || !in_out_buffer_len || __backend_windows.count(reinterpret_cast<uintptr_t>(backend_handle)) == 0)
    {
        return common::ResponseCode::UnknownError;
    }

    if (std::strcmp(key, "max_inflight_bytes") == 0)
    {
        const std::string value = std::to_string(__backend_windows.at(reinterpret_cast<uintptr_t>(backend_handle)));
        const unsigned int needed = static_cast<unsigned int>(value.size()) + 1;   // including null terminator
        if (*in_out_buffer_len < needed)
        {
            *in_out_buffer_len = needed;
            return common::ResponseCode::UnknownError;
        }
        std::memcpy(out_value_buffer, value.c_str(), needed);
        *in_out_buffer_len = static_cast<unsigned int>(value.size());
        return common::ResponseCode::Success;
    }

    return common::ResponseCode::UnknownError;
}

void runai_mock_s3_set_response_time_ms(unsigned milliseconds)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_response_time_ms = milliseconds;
}

void runai_mock_s3_set_inflight_window(size_t bytes)
{
    __mock_max_inflight_bytes.store(bytes);
}

size_t runai_mock_s3_requests()
{
    return __mock_requests.load();
}

size_t runai_mock_s3_max_concurrent()
{
    return __mock_max_concurrent.load();
}

void runai_mock_s3_set_failing_path(const char* substr)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_failing_path = (substr != nullptr) ? substr : "";
}

void runai_mock_s3_set_read_failures(unsigned count, common::backend_api::ResponseCode_t response_code)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_read_failures_remaining = count;
    __mock_read_failure_code = response_code;
}

size_t runai_mock_s3_total_read_requests()
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    return __mock_total_read_requests;
}

size_t runai_mock_s3_max_events_per_wait()
{
    return __mock_max_events_per_wait.load();
}

void runai_mock_s3_set_append_finished_sentinel(bool enabled)
{
    __mock_append_finished_sentinel.store(enabled);
}

common::backend_api::ResponseCode_t obj_create_manager(common::backend_api::ObjectManagerHandle_t* out_manager)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    *out_manager = nullptr;
    auto ret = common::response_code_from(__forced_manager_response.load());
    if (ret != common::ResponseCode::Success)
    {
        return ret;
    }
    auto manager = std::make_unique<MockManager>();
    *out_manager = manager.get();
    __managers[*out_manager] = std::move(manager);
    return common::ResponseCode::Success;
}

void runai_mock_s3_set_create_manager_response(int response)
{
    __forced_manager_response = response;
}

void runai_mock_s3_stop()
{
    const auto gate = std::unique_lock<std::mutex>(__gate_mutex);
    __forced_stop = true;
    __gate_cv.notify_all();
}

static common::backend_api::ResponseCode_t get_client(
    common::backend_api::ObjectManagerHandle_t manager,
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const common::backend_api::ObjectClientConfig_t* client_initial_config,
    common::backend_api::ObjectClientHandle_t* out_client_handle,
    bool write)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    if (__open_backend_handles.count(reinterpret_cast<uintptr_t>(backend_handle)) == 0)
    {
        LOG(ERROR) << "S3 mock backend handle " << backend_handle << " is not open";
        return common::ResponseCode::UnknownError;
    }

    const auto found_manager = __managers.find(manager);
    if (found_manager == __managers.end())
    {
        LOG(ERROR) << "S3 mock manager handle " << manager << " is unknown";
        return common::ResponseCode::UnknownError;
    }
    auto owner = found_manager->second.get();
    if (owner->stopped)
    {
        return common::ResponseCode::FinishedError;
    }
    if (!write)
    {
        __backend_windows.at(reinterpret_cast<uintptr_t>(backend_handle)) = __mock_max_inflight_bytes.load();
    }

    // capture the credentials/config this client is created with, so tests can verify they arrived from
    // runai_file_streamer_set_credentials through the C++ layer to the plugin. Copy the strings (the config array is the
    // caller's temporary).
    __mock_last_client_config.clear();
    if (client_initial_config != nullptr)
    {
        if (client_initial_config->endpoint_url != nullptr)
        {
            __mock_last_client_config["endpoint_url"] = client_initial_config->endpoint_url;
        }
        for (unsigned i = 0; i < client_initial_config->num_initial_params; ++i)
        {
            const auto & param = client_initial_config->initial_params[i];
            if (param.key != nullptr)
            {
                __mock_last_client_config[param.key] = (param.value != nullptr) ? param.value : "";
            }
        }
    }

    for (auto client : __mock_unused)
    {
        if (__client_managers.at(client) == owner && __client_configs.at(client) == __mock_last_client_config &&
            (__mock_write_clients.count(client) != 0) == write)
        {
            __mock_unused.erase(client);
            __mock_client_requests[client] = {};
            *out_client_handle = client;
            return common::ResponseCode::Success;
        }
    }

    do
    {
        *out_client_handle = reinterpret_cast<common::backend_api::ObjectClientHandle_t>(utils::random::number());
    } while (__mock_clients.count(*out_client_handle) || __mock_unused.count(*out_client_handle));

    __mock_clients.insert(*out_client_handle);
    if (write)
    {
        __mock_write_clients.insert(*out_client_handle);
    }
    __client_managers[*out_client_handle] = owner;
    __client_configs[*out_client_handle] = __mock_last_client_config;

    if (__mock_client_requests.find(*out_client_handle) != __mock_client_requests.end())
    {
        LOG(ERROR) << "Client " << *out_client_handle << " already exists";
        return common::ResponseCode::UnknownError;
    }

    __mock_client_requests[*out_client_handle] = {};

    LOG(DEBUG) << "created client " << *out_client_handle << " - mock size is " << __mock_client_requests.size();
    return common::ResponseCode::Success;
}

common::backend_api::ResponseCode_t obj_manager_get_client(
    common::backend_api::ObjectManagerHandle_t manager,
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const common::backend_api::ObjectClientConfig_t* client_initial_config,
    common::backend_api::ObjectClientHandle_t* out_client_handle)
{
    return get_client(manager, backend_handle, client_initial_config, out_client_handle, false);
}

common::backend_api::ResponseCode_t obj_manager_get_write_client(
    common::backend_api::ObjectManagerHandle_t manager,
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const common::backend_api::ObjectClientConfig_t* client_initial_config,
    common::backend_api::ObjectClientHandle_t* out_client_handle)
{
    return get_client(manager, backend_handle, client_initial_config, out_client_handle, true);
}

// The thread of a client's last upload, taken out of the map so that it is joined without the mock lock.
static std::thread take_upload_thread(common::backend_api::ObjectClientHandle_t client_handle)
{
    std::thread thread;
    const auto found = __mock_upload_threads.find(client_handle);
    if (found != __mock_upload_threads.end())
    {
        thread = std::move(found->second);
        __mock_upload_threads.erase(found);
    }
    return thread;
}

// Joins the threads, without the mock lock. The calling thread is kept for a later teardown: it cannot join itself.
static void join_upload_threads(std::vector<std::thread> & threads)
{
    for (auto & thread : threads)
    {
        if (!thread.joinable())
        {
            continue;
        }
        if (thread.get_id() != std::this_thread::get_id())
        {
            thread.join();
            continue;
        }
        const auto guard = std::unique_lock<std::mutex>(__mutex);
        __mock_chained_upload_threads.push_back(std::move(thread));
    }
}

static void run_upload(common::backend_api::ObjectClientHandle_t client_handle, std::string path, size_t total_size,
                       common::backend_api::ObjectWriteSource_t source_callback, void* source_context,
                       common::backend_api::ObjectWriteDone_t done_callback, void* done_context,
                       size_t part_size, unsigned part_delay_ms, common::ResponseCode failure, size_t failure_after)
{
    std::string object;
    auto result = common::ResponseCode::Success;
    bool ended = false;
    while (!ended)
    {
        if (failure != common::ResponseCode::Success && object.size() >= failure_after)
        {
            result = failure;
            break;
        }

        {
            auto gate = std::unique_lock<std::mutex>(__upload_gate_mutex);
            __upload_gate_cv.wait(gate, []() { return !__upload_gate_held; });
        }

        const size_t left = total_size == 0 ? part_size : std::min(part_size, total_size - object.size());
        if (left == 0)
        {
            break;
        }

        if (part_delay_ms != 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(part_delay_ms));
        }

        const size_t offset = object.size();
        object.resize(offset + left);
        const size_t copied = source_callback(source_context, &object[offset], left);
        if (copied == common::backend_api::OBJECT_WRITE_FAILED || copied > left)
        {
            result = common::ResponseCode::FileAccessError;
            break;
        }
        object.resize(offset + copied);
        ended = copied < left;
    }

    if (result == common::ResponseCode::Success && failure != common::ResponseCode::Success)
    {
        result = failure;
    }
    if (result == common::ResponseCode::Success && total_size != 0 && object.size() != total_size)
    {
        result = common::ResponseCode::FileAccessError;
    }

    {
        const auto guard = std::unique_lock<std::mutex>(__mutex);
        if (result == common::ResponseCode::Success)
        {
            __mock_objects[path] = std::move(object);
        }
        __mock_uploading.erase(client_handle);
    }
    done_callback(done_context, result);
}

common::backend_api::ResponseCode_t obj_upload_start(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* path,
    size_t total_size,
    common::backend_api::ObjectWriteSource_t source_callback,
    void* source_context,
    common::backend_api::ObjectWriteDone_t done_callback,
    void* done_context)
{
    std::thread previous;
    {
        const auto guard = std::unique_lock<std::mutex>(__mutex);

        if (!__mock_write_clients.count(client_handle) || __mock_unused.count(client_handle) ||
            path == nullptr || source_callback == nullptr || done_callback == nullptr)
        {
            LOG(ERROR) << "Mock client " << client_handle << " is not a borrowed write client, or an argument is null";
            return common::ResponseCode::InvalidParameterError;
        }

        if (__forced_stop || __client_managers.at(client_handle)->stopped)
        {
            return common::ResponseCode::FinishedError;
        }
        if (!__mock_uploading.insert(client_handle).second)
        {
            return common::ResponseCode::BusyError;
        }
        previous = take_upload_thread(client_handle);
    }
    std::vector<std::thread> ended;
    ended.push_back(std::move(previous));
    join_upload_threads(ended);

    const auto guard = std::unique_lock<std::mutex>(__mutex);
    try
    {
        // The entry first: a thread that is running must not be dropped by a failure to make its entry.
        auto & thread = __mock_upload_threads[client_handle];
        thread = std::thread(run_upload, client_handle, std::string(path), total_size,
                             source_callback, source_context, done_callback, done_context,
                             __mock_upload_part_size, __mock_upload_part_delay_ms, __mock_upload_failure, __mock_upload_failure_after);
    }
    catch (const std::exception &)
    {
        // No upload runs, so no done callback will free the client.
        __mock_upload_threads.erase(client_handle);
        __mock_uploading.erase(client_handle);
        return common::ResponseCode::UnknownError;
    }
    ++__mock_uploads;
    return common::ResponseCode::Success;
}

void runai_mock_s3_hold_uploads(bool hold)
{
    {
        const auto gate = std::unique_lock<std::mutex>(__upload_gate_mutex);
        __upload_gate_held = hold;
    }
    __upload_gate_cv.notify_all();
}

int runai_mock_s3_write_clients()
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    return __mock_write_clients.size();
}

size_t runai_mock_s3_uploads()
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    return __mock_uploads;
}

void runai_mock_s3_set_upload_part_size(size_t bytes)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_upload_part_size = bytes;
}

void runai_mock_s3_set_upload_part_delay_ms(unsigned milliseconds)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_upload_part_delay_ms = milliseconds;
}

size_t runai_mock_s3_object_size(const char* path)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    const auto found = __mock_objects.find(path);
    return found == __mock_objects.end() ? static_cast<size_t>(-1) : found->second.size();
}

size_t runai_mock_s3_read_object(const char* path, char* destination, size_t capacity)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    const auto found = __mock_objects.find(path);
    if (found == __mock_objects.end())
    {
        return 0;
    }
    const size_t count = std::min(capacity, found->second.size());
    std::memcpy(destination, found->second.data(), count);
    return count;
}

void runai_mock_s3_fail_uploads(common::backend_api::ResponseCode_t response_code, size_t after_bytes)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_upload_failure = response_code;
    __mock_upload_failure_after = after_bytes;
}

common::backend_api::ResponseCode_t obj_release_client(common::backend_api::ObjectClientHandle_t client_handle)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    try
    {
        ASSERT(client_handle) << "No client";
        ASSERT(__mock_client_requests.find(client_handle) != __mock_client_requests.end()) << "Client " << client_handle << " not found";
        if (__mock_uploading.count(client_handle) != 0)
        {
            return common::ResponseCode::BusyError;
        }
        for (auto request : __mock_client_requests.at(client_handle))
        {
            __mock_failing_requests.erase({client_handle, request});
            __mock_completion_overrides.erase({client_handle, request});
        }
        __mock_client_requests.erase(client_handle);
        __mock_unused.insert(client_handle);
        LOG(DEBUG) << "Removed S3 client " << client_handle << " - mock size is " << __mock_client_requests.size();
    }
    catch(const std::exception& e)
    {
        LOG(ERROR) << "Failed to remove object storage client " << client_handle;
        return common::ResponseCode::UnknownError;
    }
    return common::ResponseCode::Success;
}

common::ResponseCode get_response_code(void * client)
{
    try
    {
        auto response_code = common::response_code_from(utils::getenv<int>("RUNAI_STREAMER_S3_MOCK_RESPONSE_CODE", static_cast<int>(common::ResponseCode::Success)));
        return response_code;
    }
    catch(const std::exception& e)
    {
    }
    return common::ResponseCode::UnknownError;
}

common::backend_api::ResponseCode_t obj_request_read(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* path,
    common::backend_api::ObjectRange_t range,
    char* destination_buffer,
    common::backend_api::ObjectRequestId_t request_id)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    ++__mock_requests;

    if (!__mock_clients.count(client_handle) || __mock_unused.count(client_handle))
    {
        LOG(ERROR) << "Mock client " << client_handle << " not found or unused";
        return common::ResponseCode::UnknownError;
    }

    if (__forced_stop || __client_managers.at(client_handle)->stopped)
    {
        LOG(DEBUG) <<"Mock s3 is stopped";
        return common::ResponseCode::FinishedError;
    }

    auto r = get_response_code(client_handle);

    ASSERT(__mock_client_requests.find(client_handle) != __mock_client_requests.end()) << "Client " << client_handle << " not found";
    __mock_client_requests[client_handle].insert(request_id);
    ++__mock_total_read_requests;

    if (__mock_read_failures_remaining > 0)
    {
        --__mock_read_failures_remaining;
        __mock_completion_overrides[{client_handle, request_id}] = __mock_read_failure_code;
    }

    // mark this request to fail at completion if its path matches the configured failing path
    if (!__mock_failing_path.empty() && path != nullptr && std::string(path).find(__mock_failing_path) != std::string::npos)
    {
        __mock_failing_requests.insert({client_handle, request_id});
    }

    // track peak per-client in-flight (submitted-but-not-completed) for window tests
    const size_t inflight = __mock_client_requests[client_handle].size();
    if (inflight > __mock_max_concurrent.load())
    {
        __mock_max_concurrent.store(inflight);
    }

    return r;
}

common::backend_api::ResponseCode_t obj_wait_for_completions(common::backend_api::ObjectClientHandle_t client_handle,
                                                              common::backend_api::ObjectCompletionEvent_t* event_buffer,
                                                              unsigned int max_events_to_retrieve,
                                                              unsigned int* out_num_events_retrieved,
                                                              common::backend_api::ObjectWaitMode_t wait_mode)
{
    if (out_num_events_retrieved == nullptr)
    {
        LOG(ERROR) << "output parameter out_num_events_retrieved is null";
        return common::ResponseCode::UnknownError;
    }

    if (event_buffer == nullptr)
    {
        LOG(ERROR) << "output parameter event_buffer is null";
        return common::ResponseCode::UnknownError;
    }

    MockManager * owner;
    {
        const auto guard = std::unique_lock<std::mutex>(__mutex);
        const auto found = __client_managers.find(client_handle);
        if (found == __client_managers.end())
        {
            LOG(ERROR) << "Mock client " << client_handle << " is not registered";
            return common::ResponseCode::UnknownError;
        }
        owner = found->second;
    }
    {
        auto gate = std::unique_lock<std::mutex>(__gate_mutex);
        if (__gate_held && !(__forced_stop || owner->stopped))
        {
            ++__gate_waiting;
            __gate_cv.wait(gate, [owner]() { return !__gate_held || __forced_stop || owner->stopped; });
            --__gate_waiting;
        }
    }

    const auto guard = std::unique_lock<std::mutex>(__mutex);

    if (!__mock_clients.count(client_handle) || __mock_unused.count(client_handle))
    {
        LOG(ERROR) << "Mock client " << client_handle << " not found or unused";
        return common::ResponseCode::UnknownError;
    }

    if (__mock_response_time_ms)
    {
        unsigned counter = 100;
        while (!(__forced_stop || owner->stopped) && counter > 0)
        {
            LOG(DEBUG) << "Sleeping for " << __mock_response_time_ms << " milliseconds";
            ::usleep(10 * __mock_response_time_ms);
            --counter;
        }
    }

    if (__forced_stop || owner->stopped)
    {
        // A stopped responder reports FinishedError in the event, not the API return code.
        *out_num_events_retrieved = 0;
        if (max_events_to_retrieve > 0)
        {
            event_buffer[0].request_id = 0;
            event_buffer[0].response_code = common::ResponseCode::FinishedError;
            *out_num_events_retrieved = 1;
        }
        return common::ResponseCode::Success;
    }

    auto r = get_response_code(client_handle);

    if (__mock_client_requests.find(client_handle) == __mock_client_requests.end())
    {
        LOG(ERROR) << "Mock client " << client_handle << " not found";
        return common::ResponseCode::UnknownError;
    }

    auto & client_requests = __mock_client_requests[client_handle];

    *out_num_events_retrieved = 0;
    for (auto it = client_requests.begin(); it != client_requests.end() && *out_num_events_retrieved < max_events_to_retrieve; )
    {
        // A deterministic per-attempt override wins, then a path-marked failure, then the global code.
        const auto key = std::make_pair(client_handle, *it);
        auto override_it = __mock_completion_overrides.find(key);
        auto code = r;
        if (override_it != __mock_completion_overrides.end())
        {
            code = override_it->second;
            __mock_completion_overrides.erase(override_it);
        }
        else if (__mock_failing_requests.erase(key) != 0)
        {
            code = common::ResponseCode::FileAccessError;
        }
        event_buffer[*out_num_events_retrieved].request_id = *it;
        event_buffer[*out_num_events_retrieved].response_code = code;
        it = client_requests.erase(it);
        ++*out_num_events_retrieved;
    }
    // track the peak count of real completions per wait (before any sentinel), for batch tests
    if (*out_num_events_retrieved > __mock_max_events_per_wait.load())
    {
        __mock_max_events_per_wait.store(*out_num_events_retrieved);
    }

    // mimic azure/gcs: once ready requests are drained, append a FinishedError sentinel event
    // (handle 0) if the buffer still has room - the worker must tolerate this
    if (__mock_append_finished_sentinel.load() && *out_num_events_retrieved < max_events_to_retrieve)
    {
        event_buffer[*out_num_events_retrieved].request_id = 0;
        event_buffer[*out_num_events_retrieved].response_code = common::ResponseCode::FinishedError;
        ++*out_num_events_retrieved;
    }

    if (*out_num_events_retrieved == 0)
    {
        LOG(DEBUG) << "No more ranges to return";
        r = common::ResponseCode::FinishedError;
    }

    return r;
}

int runai_mock_s3_clients()
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    return __mock_clients.size();
}

void runai_mock_s3_set_destroy_callback(void (*callback)())
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __destroy_callback = callback;
}

common::backend_api::ResponseCode_t obj_destroy_manager(common::backend_api::ObjectManagerHandle_t manager)
{
    auto owner = static_cast<MockManager *>(manager);

    std::vector<std::thread> uploads;
    {
        const auto guard = std::unique_lock<std::mutex>(__mutex);
        uploads.swap(__mock_chained_upload_threads);
        for (const auto & [client, client_manager] : __client_managers)
        {
            if (client_manager == owner && __mock_unused.count(client) != 0)
            {
                uploads.push_back(take_upload_thread(client));
            }
        }
    }
    join_upload_threads(uploads);

    const auto guard = std::unique_lock<std::mutex>(__mutex);
    for (const auto & [client, client_manager] : __client_managers)
    {
        if (client_manager == owner && __mock_unused.count(client) == 0)
        {
            LOG(ERROR) << "Cannot destroy mock manager with borrowed clients";
            return common::ResponseCode::BusyError;
        }
    }
    if (__destroy_callback != nullptr)
    {
        __destroy_callback();
    }
    for (auto it = __client_managers.begin(); it != __client_managers.end(); )
    {
        if (it->second == owner)
        {
            auto client = it->first;
            ASSERT(__mock_unused.count(client) != 0);
            __mock_clients.erase(client);
            __mock_write_clients.erase(client);
            __mock_unused.erase(client);
            __mock_client_requests.erase(client);
            __client_configs.erase(client);
            it = __client_managers.erase(it);
        }
        else
        {
            ++it;
        }
    }
    __managers.erase(manager);
    return common::ResponseCode::Success;
}

common::backend_api::ResponseCode_t obj_manager_stop(common::backend_api::ObjectManagerHandle_t manager)
{
    {
        const auto gate = std::unique_lock<std::mutex>(__gate_mutex);
        static_cast<MockManager *>(manager)->stopped = true;
    }
    __gate_cv.notify_all();
    return common::ResponseCode::Success;
}

void runai_mock_s3_set_files(const char** paths, const size_t* sizes, unsigned count)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_files.clear();
    for (unsigned i = 0; i < count; ++i)
    {
        __mock_files.emplace_back(paths[i], sizes[i]);
    }
}

void runai_mock_s3_set_list_files_response(common::backend_api::ResponseCode_t response)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_list_files_response = response;
}

int runai_mock_s3_last_list_files_is_recursive()
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);
    return __mock_last_list_files_is_recursive;
}

common::backend_api::ResponseCode_t obj_list_files(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* prefix,
    int is_recursive,
    common::backend_api::ObjectFileEntry_t** out_entries,
    unsigned* out_num_entries)
{
    const auto guard = std::unique_lock<std::mutex>(__mutex);

    __mock_last_list_files_is_recursive = is_recursive;

    if (!__mock_clients.count(client_handle) || __mock_unused.count(client_handle))
    {
        LOG(ERROR) << "Mock client " << client_handle << " not found or unused";
        return common::ResponseCode::UnknownError;
    }

    if (__mock_list_files_response != common::ResponseCode::Success)
    {
        return __mock_list_files_response; // out_entries left untouched on error
    }

    *out_num_entries = static_cast<unsigned>(__mock_files.size());
    if (__mock_files.empty())
    {
        *out_entries = nullptr;
        return common::ResponseCode::Success;
    }

    auto* entries = new common::backend_api::ObjectFileEntry_t[__mock_files.size()];
    for (size_t i = 0; i < __mock_files.size(); ++i)
    {
        entries[i].path = ::strdup(__mock_files[i].first.c_str());
        entries[i].size = __mock_files[i].second;
    }
    *out_entries = entries;
    return common::ResponseCode::Success;
}

void obj_free_file_list(common::backend_api::ObjectFileEntry_t* entries, unsigned num_entries)
{
    if (entries == nullptr)
    {
        return;
    }
    for (unsigned i = 0; i < num_entries; ++i)
    {
        ::free(entries[i].path);
    }
    delete[] entries;
}

const char* runai_mock_s3_last_client_config_value(const char* key)
{
    // Keep the result valid until this thread's next call, independent of map updates.
    thread_local std::string value;

    const auto guard = std::unique_lock<std::mutex>(__mutex);
    if (key == nullptr)
    {
        return nullptr;
    }
    auto it = __mock_last_client_config.find(key);
    if (it == __mock_last_client_config.end())
    {
        return nullptr;
    }
    value = it->second;
    return value.c_str();
}

void runai_mock_s3_hold_completions(bool hold)
{
    {
        const auto gate = std::unique_lock<std::mutex>(__gate_mutex);
        __gate_held = hold;
    }
    __gate_cv.notify_all();
}

unsigned runai_mock_s3_waiting_for_completions()
{
    return __gate_waiting.load();
}

void runai_mock_s3_cleanup()
{
    runai_mock_s3_hold_completions(false);
    runai_mock_s3_set_response_time_ms(0);
    __forced_stop = false;
    __mock_max_inflight_bytes.store(static_cast<size_t>(-1));
    __mock_max_concurrent.store(0);
    __mock_requests.store(0);
    __mock_max_events_per_wait.store(0);
    __mock_append_finished_sentinel.store(false);
    __forced_open_response.store(-1);
    __forced_manager_response = 0;
    __backend_opens.store(0);
    __backend_closes.store(0);
    runai_s3_mock_set_backend_shutdown_policy(common::backend_api::OBJECT_SHUTDOWN_POLICY_ON_PROCESS_EXIT);

    runai_mock_s3_hold_uploads(false);

    std::vector<std::thread> uploads;
    {
        const auto guard = std::unique_lock<std::mutex>(__mutex);
        uploads.swap(__mock_chained_upload_threads);
        for (auto & [client, upload] : __mock_upload_threads)
        {
            uploads.push_back(std::move(upload));
        }
        __mock_upload_threads.clear();
    }
    join_upload_threads(uploads);

    const auto guard = std::unique_lock<std::mutex>(__mutex);
    __mock_uploading.clear();
    __mock_objects.clear();
    __mock_uploads = 0;
    __mock_upload_part_size = 1024 * 1024;
    __mock_upload_part_delay_ms = 0;
    __mock_upload_failure = common::ResponseCode::Success;
    __mock_upload_failure_after = static_cast<size_t>(-1);
    __destroy_callback = nullptr;
    __open_backend_handles.clear();
    __backend_windows.clear();
    __mock_failing_path.clear();
    __mock_failing_requests.clear();
    __mock_read_failures_remaining = 0;
    __mock_read_failure_code = common::ResponseCode::RetryableFileAccessError;
    __mock_total_read_requests = 0;
    __mock_completion_overrides.clear();
    __mock_files.clear();
    __mock_last_client_config.clear();
    __mock_list_files_response = common::ResponseCode::Success;
    __mock_last_list_files_is_recursive = -1;
}

bool runai_mock_s3_is_shutdown()
{
    return __backend_opens == __backend_closes;
}

size_t runai_mock_s3_backend_opens()
{
    return __backend_opens;
}

size_t runai_mock_s3_backend_closes()
{
    return __backend_closes;
}

void runai_mock_s3_set_open_backend_response(int response_code)
{
    __forced_open_response = response_code;
}

}; //namespace runai::llm::streamer::common::s3
