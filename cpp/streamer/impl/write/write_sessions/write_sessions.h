/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/response/response.h"
#include "common/response_code/response_code.h"
#include "common/submission/submission_id.h"
#include "streamer/impl/write/write_request/write_request.h"

namespace runai::llm::streamer::impl
{

// The table of destinations open for writing on one streamer, and the rules that hold for every kind of
// destination. A call that fails a rule changes nothing.
class WriteSessions
{
 public:
    explicit WriteSessions(unsigned max_open);

    // Opens a destination. total_size of 0 means the size is not known. WriteLimitReached when max_open
    // destinations are open.
    common::ResponseCode open(const std::string & path, size_t total_size, WriteHandle * out_handle);

    // Removes a destination that was opened and has received nothing.
    void remove(WriteHandle handle);

    // Checks one write call and, when all of it is valid, records its bytes as handed over.
    common::ResponseCode accept(const std::vector<HandleRanges> & request);

    // Records the close of a destination; close_id is the submission that answers it. WriteIncomplete for
    // a commit when the size is known and fewer bytes were handed over. out_accepted receives the bytes
    // handed over.
    common::ResponseCode close(WriteHandle handle, bool commit, SubmissionId close_id, size_t * out_accepted);

    // Takes back a close that could not be handed to a worker: the destination is open again.
    void reopen(WriteHandle handle);

    // For the response to a close: removes its destination from the table and returns the handle.
    std::optional<WriteHandle> on_response(const common::Response & response);

    // The destination of an open handle. Throws InvalidParameterError for a handle that is not open.
    std::string path(WriteHandle handle) const;
    size_t total_size(WriteHandle handle) const;

    unsigned size() const;

 private:
    struct WriteSession
    {
        std::string path;
        size_t total = 0;                    // 0 when not known
        size_t accepted = 0;                 // bytes handed over so far
        SubmissionId close_id = 0;   // 0 until a close is accepted
    };

    const WriteSession & find(WriteHandle handle) const;

    const unsigned _max_open;

    mutable std::mutex _mutex;
    WriteHandle _next_handle = 1;
    std::map<WriteHandle, WriteSession> _sessions;
};

}; // namespace runai::llm::streamer::impl
