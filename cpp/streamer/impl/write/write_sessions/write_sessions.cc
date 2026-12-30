/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/write_sessions/write_sessions.h"

#include <algorithm>
#include <set>

#include "common/exception/exception.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

WriteSessions::WriteSessions(unsigned max_open) :
    _max_open(max_open)
{}

common::ResponseCode WriteSessions::open(const std::string & path, size_t total_size, WriteHandle * out_handle)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    if (_sessions.size() >= _max_open)
    {
        LOG(ERROR) << "Cannot open " << path << " for writing: " << _sessions.size() << " destinations are open, which is the limit";
        return common::ResponseCode::WriteLimitReached;
    }

    // Built before it is inserted: an open that fails must leave no entry, which would take a place for good.
    WriteSession session;
    session.path = path;
    session.total = total_size;

    const auto handle = _next_handle++;
    _sessions.emplace(handle, std::move(session));
    *out_handle = handle;
    return common::ResponseCode::Success;
}

void WriteSessions::remove(WriteHandle handle)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    _sessions.erase(handle);
}

common::ResponseCode WriteSessions::accept(const std::vector<HandleRanges> & request)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    size_t ranges = 0;
    std::set<WriteHandle> seen;
    for (const auto & file : request)
    {
        const auto found = _sessions.find(file.handle);
        if (found == _sessions.end() || found->second.close_id != 0 || !seen.insert(file.handle).second)
        {
            LOG(ERROR) << "Write handle " << file.handle << " is not open, is closed, or is named twice in one call";
            return common::ResponseCode::InvalidParameterError;
        }

        const auto & session = found->second;
        for (const auto & range : file.ranges)
        {
            if ((range.src == nullptr && range.size != 0) || range.size > static_cast<size_t>(-1) - range.offset)
            {
                LOG(ERROR) << "A range written to " << session.path << " has bytes and no source, or ends past the largest offset";
                return common::ResponseCode::InvalidParameterError;
            }
            if (session.total != 0 && (range.offset > session.total || range.size > session.total - range.offset))
            {
                LOG(ERROR) << "A range written to " << session.path << " ends past its size of " << session.total << " bytes";
                return common::ResponseCode::InvalidParameterError;
            }
        }
        ranges += file.ranges.size();
    }

    if (ranges == 0)
    {
        return common::ResponseCode::EmptyRequestError;
    }

    for (const auto & file : request)
    {
        auto & session = _sessions.at(file.handle);
        for (const auto & range : file.ranges)
        {
            session.accepted += range.size;
        }
    }
    return common::ResponseCode::Success;
}

common::ResponseCode WriteSessions::close(WriteHandle handle, bool commit, SubmissionId close_id, size_t * out_accepted)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    const auto found = _sessions.find(handle);
    if (found == _sessions.end() || found->second.close_id != 0)
    {
        LOG(ERROR) << "Write handle " << handle << " is not open or is already closed";
        return common::ResponseCode::InvalidParameterError;
    }

    auto & session = found->second;
    if (commit && session.total != 0 && session.accepted < session.total)
    {
        LOG(ERROR) << "Cannot commit " << session.path << ": " << session.accepted << " of " << session.total << " bytes were handed over";
        return common::ResponseCode::WriteIncomplete;
    }

    session.close_id = close_id;
    *out_accepted = session.accepted;
    return common::ResponseCode::Success;
}

void WriteSessions::reopen(WriteHandle handle)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    const auto found = _sessions.find(handle);
    if (found != _sessions.end())
    {
        found->second.close_id = 0;
    }
}

std::optional<WriteHandle> WriteSessions::on_response(const common::Response & response)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    // 0 is the close_id of a session that is not closing, and is never the id of a submission.
    if (response.submission_id == 0)
    {
        return std::nullopt;
    }

    const auto found = std::find_if(_sessions.begin(), _sessions.end(),
        [&](const auto & entry) { return entry.second.close_id == response.submission_id; });
    if (found == _sessions.end())
    {
        return std::nullopt;
    }

    const auto handle = found->first;
    _sessions.erase(found);
    return handle;
}

const WriteSessions::WriteSession & WriteSessions::find(WriteHandle handle) const
{
    const auto found = _sessions.find(handle);
    if (found == _sessions.end())
    {
        throw common::Exception(common::ResponseCode::InvalidParameterError);
    }
    return found->second;
}

std::string WriteSessions::path(WriteHandle handle) const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return find(handle).path;
}

size_t WriteSessions::total_size(WriteHandle handle) const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return find(handle).total;
}

unsigned WriteSessions::size() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _sessions.size();
}

}; // namespace runai::llm::streamer::impl
