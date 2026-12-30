/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <vector>

#include "common/submission/submission_id.h"
#include "streamer/impl/batch/batch.h"
#include "streamer/impl/write/write_request/write_request.h"

namespace runai::llm::streamer::impl
{

// One unit of work for a destination open for writing: ranges to write, or its close. The ranges are the
// tasks of its batches, in the order they were handed over; a close has no batches.
struct WriteWorkload
{
    enum class Kind { Write, Commit, Discard };

    WriteWorkload() = default;
    WriteWorkload(WriteHandle handle, Kind kind, std::string path, size_t total_size, SubmissionId close_id = 0, size_t accepted = 0);

    WriteWorkload(WriteWorkload &&) = default;
    WriteWorkload & operator=(WriteWorkload &&) = default;

    WriteHandle handle = 0;
    Kind kind = Kind::Write;
    std::string path;
    size_t total_size = 0;               // 0 when not known
    SubmissionId close_id = 0;   // the submission that answers a close
    size_t accepted = 0;                 // of a commit: the bytes handed over to the streamer
    std::vector<Batch> batches;
    size_t handled = 0;                  // batches that the worker has answered or taken over
};

}; // namespace runai::llm::streamer::impl
