/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sai Nivedh
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common/range/range.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/response_code/response_code.h"
#include "common/backend_api/response/response.h"
#include "common/backend_api/object_storage/object_storage.h"

namespace runai::llm::streamer::common::s3
{

// --- Backend API ---

extern "C" common::backend_api::ResponseCode_t obj_open_backend(common::backend_api::ObjectBackendHandle_t* out_backend_handle);
extern "C" common::backend_api::ResponseCode_t obj_close_backend(common::backend_api::ObjectBackendHandle_t backend_handle);
extern "C" common::backend_api::ObjectShutdownPolicy_t obj_get_backend_shutdown_policy();
extern "C" common::backend_api::ResponseCode_t obj_get_backend_config(
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const char* key,
    char* out_value_buffer,
    unsigned int* in_out_buffer_len);
// --- Client API ---

extern "C" common::backend_api::ResponseCode_t obj_create_manager(common::backend_api::ObjectManagerHandle_t* out_manager);

extern "C" common::backend_api::ResponseCode_t obj_manager_get_client(
    common::backend_api::ObjectManagerHandle_t manager,
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const common::backend_api::ObjectClientConfig_t* client_initial_config,
    common::backend_api::ObjectClientHandle_t* out_client_handle
);

extern "C" common::backend_api::ResponseCode_t obj_manager_get_write_client(
    common::backend_api::ObjectManagerHandle_t manager,
    common::backend_api::ObjectBackendHandle_t backend_handle,
    const common::backend_api::ObjectClientConfig_t* client_initial_config,
    common::backend_api::ObjectClientHandle_t* out_client_handle
);

// The upload runs on a thread of the mock, which asks the source callback for the object part by part.
extern "C" common::backend_api::ResponseCode_t obj_upload_start(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* path,
    size_t total_size,
    common::backend_api::ObjectWriteSource_t source_callback,
    void* source_context,
    common::backend_api::ObjectWriteDone_t done_callback,
    void* done_context
);

extern "C" common::backend_api::ResponseCode_t obj_release_client(
    common::backend_api::ObjectClientHandle_t client_handle
);

extern "C" common::backend_api::ResponseCode_t obj_request_read(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* path,
    common::backend_api::ObjectRange_t range,
    char* destination_buffer,
    common::backend_api::ObjectRequestId_t request_id
);

extern "C" common::backend_api::ResponseCode_t obj_wait_for_completions(
    common::backend_api::ObjectClientHandle_t client_handle,
    common::backend_api::ObjectCompletionEvent_t* event_buffer,
    unsigned int max_events_to_retrieve,
    unsigned int* out_num_events_retrieved,
    common::backend_api::ObjectWaitMode_t wait_mode
);

extern "C" common::backend_api::ResponseCode_t obj_manager_stop(common::backend_api::ObjectManagerHandle_t manager);
extern "C" common::backend_api::ResponseCode_t obj_destroy_manager(common::backend_api::ObjectManagerHandle_t manager);

extern "C" common::backend_api::ResponseCode_t obj_list_files(
    common::backend_api::ObjectClientHandle_t client_handle,
    const char* prefix,
    int is_recursive,
    common::backend_api::ObjectFileEntry_t** out_entries,
    unsigned* out_num_entries
);

extern "C" void obj_free_file_list(common::backend_api::ObjectFileEntry_t* entries, unsigned num_entries);

// Test hooks for obj_list_files:
//   set the files that the next obj_list_files call returns
extern "C" void runai_mock_s3_set_files(const char** paths, const size_t* sizes, unsigned count);
//   force obj_list_files to return the given response code (Success restores normal behavior)
extern "C" void runai_mock_s3_set_list_files_response(common::backend_api::ResponseCode_t response);
//   the is_recursive argument observed by the last obj_list_files call (-1 if never called)
extern "C" int runai_mock_s3_last_list_files_is_recursive();

// Test hooks for uploads:
//   clients borrowed with obj_manager_get_write_client and not destroyed
extern "C" int runai_mock_s3_write_clients();
//   obj_upload_start calls that started an upload since the last cleanup
extern "C" size_t runai_mock_s3_uploads();
//   bytes the mock asks the source callback for in one call (default 1 MiB)
extern "C" void runai_mock_s3_set_upload_part_size(size_t bytes);
//   how long an upload that starts from now waits before it asks its source for each part (default 0)
extern "C" void runai_mock_s3_set_upload_part_delay_ms(unsigned milliseconds);
//   size of the object stored under path, or SIZE_MAX when there is none
extern "C" size_t runai_mock_s3_object_size(const char* path);
//   copies up to capacity bytes of the stored object; returns the bytes copied
extern "C" size_t runai_mock_s3_read_object(const char* path, char* destination, size_t capacity);
//   uploads fail with response_code once they have read after_bytes bytes (SIZE_MAX: after the whole
//   object); nothing is stored. Success restores normal behavior.
extern "C" void runai_mock_s3_fail_uploads(common::backend_api::ResponseCode_t response_code, size_t after_bytes);
//   while held, an upload does not ask its source callback for bytes
extern "C" void runai_mock_s3_hold_uploads(bool hold);

extern "C" void runai_mock_s3_set_response_time_ms(unsigned milliseconds);
// Sets the in-flight window captured when a client is acquired.
extern "C" void runai_mock_s3_set_inflight_window(size_t bytes);
// Peak per-client in-flight (submitted-but-not-completed) request count observed since the last cleanup.
extern "C" size_t runai_mock_s3_max_concurrent();
// Total obj_request_read calls since the last cleanup - how many reads the backend was actually asked
// for, which is what shows whether small ranges were packed into one request or issued one by one.
extern "C" size_t runai_mock_s3_requests();
// Fail (with FileAccessError) the completion of any read whose path contains substr; "" / nullptr disables.
extern "C" void runai_mock_s3_set_failing_path(const char* substr);
// Fail the next `count` submitted reads at completion with `response_code`. A retry that reuses the same
// request id is a new submission and consumes another count. Used to test application-level retries.
extern "C" void runai_mock_s3_set_read_failures(unsigned count, common::backend_api::ResponseCode_t response_code);
extern "C" size_t runai_mock_s3_total_read_requests();
// Peak number of completion events returned by a single obj_wait_for_completions call since the last cleanup.
extern "C" size_t runai_mock_s3_max_events_per_wait();
// When enabled, obj_wait_for_completions appends a FinishedError sentinel event (handle 0) after the
// ready completions, mimicking the azure/gcs plugins' responder-drain behavior.
extern "C" void runai_mock_s3_set_append_finished_sentinel(bool enabled);
extern "C" void runai_s3_mock_set_backend_shutdown_policy(common::backend_api::ObjectShutdownPolicy_t policy);
extern "C" int runai_mock_s3_clients();
// Values come from the last borrowed client's config; unknown keys return nullptr.
extern "C" const char* runai_mock_s3_last_client_config_value(const char* key);
extern "C" void runai_mock_s3_cleanup();
extern "C" void runai_mock_s3_stop();
extern "C" void runai_mock_s3_set_create_manager_response(int response_code);
// Runs under the mock lock when an idle manager is about to be destroyed.
extern "C" void runai_mock_s3_set_destroy_callback(void (*callback)());
extern "C" bool runai_mock_s3_is_shutdown();
// obj_open_backend and obj_close_backend calls that succeeded in this library copy
extern "C" size_t runai_mock_s3_backend_opens();
extern "C" size_t runai_mock_s3_backend_closes();
// forces the result of obj_open_backend in this library copy only; -1 removes the override
extern "C" void runai_mock_s3_set_open_backend_response(int response_code);
// Held completion waits wake on release or their manager stopping.
extern "C" void runai_mock_s3_hold_completions(bool hold);
// obj_wait_for_completions calls blocked by the hold now
extern "C" unsigned runai_mock_s3_waiting_for_completions();

}; //namespace runai::llm::streamer::common::s3
