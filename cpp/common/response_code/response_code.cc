/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sai Nivedh
 * SPDX-License-Identifier: Apache-2.0
 */


#include "common/response_code/response_code.h"

#include <array>
#include <string>

#include "utils/logging/logging.h"

namespace runai::llm::streamer::common
{

const char * response_invalid = "Invalid response code";

ResponseCode response_code_from(int value)
{
    if (value < 0 || value >= static_cast<int>(ResponseCode::__Max))
    {
        LOG(ERROR) << "Value " << value << " is not a valid response code";
        throw;
    }

    return static_cast<ResponseCode>(value);
}

constexpr std::array<const char *, static_cast<size_t>(ResponseCode::__Max)> __messages = {
    "Request sent successfuly",
    "Finished all responses",
    "File access error",
    "End of file reached",
    "S3 not supported",
    "GLIBC version should be at least 2.28",
    "Increase process fd limit or decrease the concurrency level. Recommended value for the streamer alone is the concurrency multiplied by 256, in addition to your application fd usage",
    "Invalid request parameters",
    "Empty request parameters",
    "Streamer is handling previous request",
    "CA bundle file not found",
    "Unknown Error",
    "Error loading object storage plugin. The plugin and core versions must match.",
    "GCS not supported",
    "Azure Blob not supported",
    "Object storage returned an unexpected number of bytes for the requested range (truncated or over-length response)",
    "Timed out waiting for a response",
    "Streamer is locked to a single object-storage backend (S3/GCS/Azure); mixing object-storage backends in one streamer or submission is not supported",
    "Credentials were already set to a different value; create a new streamer to use different credentials",
    "Retryable object storage file access error",
    "The filesystem read strategy was already set to a different value; set RUNAI_STREAMER_FS_STRATEGY, or call runai_file_streamer_set_fs_strategy, once before the first request",
    "None of the filesystem read strategies in the list can be served on this host; add sync_buffered to the list to allow the synchronous reader",
    "The asynchronous filesystem reader for this mount failed and will not be used again; the storage itself is healthy, and re-requesting these ranges reads them through the synchronous reader",
    "The requested device type is not supported by this build of the streamer; only RUNAI_FILE_STREAMER_DEVICE_CPU can be read into",
    "No usable device is present: the device driver could not be loaded, or it reports no devices",
    "There is no device with the requested ordinal",
    "An allocation on the device path was refused - device memory, or host memory to be pinned; ask for less, or release what is already held",
    "The transfer to the device failed; these ranges were not written and the destination is unchanged",
    "The device driver failed; the driver and the installed libraries do not agree, or the context is gone",
    "Writing is not enabled on this streamer; set RUNAI_STREAMER_WRITE_ENABLED before the streamer is created",
    "The limit on objects open for writing is reached; open again after the response to a close (RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY)",
    "The object cannot be committed because bytes are missing; send the missing ranges, or discard it",
    "The object was discarded before this range was copied",
};

// The published numbers ARE the contract: a compiled caller holds them, and Python hardcodes four of
// them by value (libstreamer.py). Pinned here so renumbering fails the build instead of silently
// changing what an existing caller reads.
//
// The last code is pinned too, which is what catches an INSERTION - inserting anywhere shifts every
// code after it, and the last one always moves.
static_assert(RUNAI_FILE_STREAMER_RESPONSE_SUCCESS == 0, "published response code changed");
static_assert(RUNAI_FILE_STREAMER_RESPONSE_FINISHED_ERROR == 1, "published response code changed");
static_assert(RUNAI_FILE_STREAMER_RESPONSE_FILE_ACCESS_ERROR == 2, "published response code changed");
static_assert(RUNAI_FILE_STREAMER_RESPONSE_TIMED_OUT == 16, "published response code changed");
static_assert(RUNAI_FILE_STREAMER_RESPONSE_UNSUPPORTED_DEVICE_TYPE == 23, "published response code changed");
static_assert(RUNAI_FILE_STREAMER_RESPONSE_DEVICE_DRIVER_ERROR == 28, "published response code changed");

// A short list is NOT a compile error on its own: std::array value-initializes the rest to nullptr,
// and description() would hand that to a caller who builds a std::string from it.
constexpr bool every_code_has_a_message()
{
    for (const auto * message : __messages)
    {
        if (message == nullptr)
        {
            return false;
        }
    }
    return true;
}

static_assert(every_code_has_a_message(), "a ResponseCode has no entry in __messages");


const char * description(int response_code)
{
    if (response_code < 0 || response_code >= static_cast<int>(ResponseCode::__Max))
    {
        return response_invalid;
    }

    return __messages[response_code];
}

std::ostream & operator<<(std::ostream & os, const ResponseCode & ret)
{
    return os << " response code: " << description(static_cast<int>(ret));
}

}; // namespace runai::llm::streamer::common
