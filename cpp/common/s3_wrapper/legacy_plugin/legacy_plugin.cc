/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/backend_api/object_storage/object_storage.h"

namespace api = runai::llm::streamer::common::backend_api;
using Code = api::ResponseCode_t;

extern "C"
{
Code obj_open_backend(api::ObjectBackendHandle_t*) { return Code::Success; }
Code obj_close_backend(api::ObjectBackendHandle_t) { return Code::Success; }
Code obj_create_client(api::ObjectBackendHandle_t, const api::ObjectClientConfig_t*, api::ObjectClientHandle_t*)
{
    return Code::Success;
}
Code obj_remove_client(api::ObjectClientHandle_t) { return Code::Success; }
Code obj_cancel_all_reads() { return Code::Success; }
Code obj_remove_all_clients() { return Code::Success; }
Code obj_request_read(api::ObjectClientHandle_t, const char*, api::ObjectRange_t, char*, api::ObjectRequestId_t)
{
    return Code::UnknownError;
}
Code obj_wait_for_completions(api::ObjectClientHandle_t, api::ObjectCompletionEvent_t*, unsigned, unsigned*, api::ObjectWaitMode_t)
{
    return Code::UnknownError;
}
Code obj_list_files(api::ObjectClientHandle_t, const char*, int, api::ObjectFileEntry_t**, unsigned*)
{
    return Code::UnknownError;
}
void obj_free_file_list(api::ObjectFileEntry_t*, unsigned) {}
api::ObjectShutdownPolicy_t obj_get_backend_shutdown_policy()
{
    return api::OBJECT_SHUTDOWN_POLICY_ON_STREAMER_SHUTDOWN;
}
Code obj_get_backend_config(api::ObjectBackendHandle_t, const char*, char*, unsigned*)
{
    return Code::UnknownError;
}
}
