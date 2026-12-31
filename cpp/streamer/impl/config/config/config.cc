/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/config/config/config.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <stdexcept>
#include <string>

#include "posix_io/alignment/alignment.h"

#include <utility>

#include "common/s3_wrapper/s3_wrapper.h"

#include "utils/env/env.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

namespace
{

// A zero read from the environment is rejected here, where the variable is known. The ASSERTs in the
// constructor catch it too, but by then nothing says which variable or value it came from.
unsigned long nonzero(unsigned long value, const char * variable)
{
    if (value == 0)
    {
        throw std::invalid_argument(std::string(variable) + "=0 is not allowed, and must be a positive number");
    }

    return value;
}

// Object storage: the specific variable when set, then the legacy one, then the default. Resolved on
// PRESENCE - getenv with a default cannot tell "unset" from "set to the default", so the legacy
// variable could never take precedence over a default of its own.
unsigned resolve_obj_concurrency()
{
    unsigned long configured = 0;
    if (utils::try_getenv("RUNAI_STREAMER_OBJ_CONCURRENCY", configured))
    {
        return Config::to_concurrency(nonzero(configured, "RUNAI_STREAMER_OBJ_CONCURRENCY"),
                                      "RUNAI_STREAMER_OBJ_CONCURRENCY");
    }

    return Config::to_concurrency(nonzero(utils::getenv<unsigned long>("RUNAI_STREAMER_CONCURRENCY",
                                                                       Config::default_s3_concurrency),
                                          "RUNAI_STREAMER_CONCURRENCY"),
                                  "RUNAI_STREAMER_CONCURRENCY");
}

} // namespace

namespace
{

// File system types are compared case-insensitively, as FsQueueDepth compares them.
std::string lowered(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

} // namespace

// Comma separated, lowercased, empties dropped - so "nfs," and "" both mean what they look like.
std::vector<std::string> Config::split_types(const std::string & value)
{
    std::vector<std::string> out;

    for (size_t begin = 0; begin <= value.size(); )
    {
        const size_t comma = value.find(',', begin);
        const size_t end = comma == std::string::npos ? value.size() : comma;

        std::string type = lowered(value.substr(begin, end - begin));

        if (!type.empty())
        {
            out.push_back(std::move(type));
        }

        if (comma == std::string::npos)
        {
            break;
        }
        begin = comma + 1;
    }

    return out;
}

bool Config::registers_buffers(const std::string & fs_type) const
{
    if (!fs_register_buffers)
    {
        return false;
    }

    const auto type = lowered(fs_type);

    for (const auto & denied : fs_no_register_buffers)
    {
        if (type.rfind(denied, 0) == 0)
        {
            return false;
        }
    }

    return true;
}

unsigned Config::fs_workers_per_mount()
{
    const unsigned configured = to_fs_workers_per_mount(
        utils::getenv<unsigned long>("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT", 1UL),
        "RUNAI_STREAMER_FS_WORKERS_PER_MOUNT");

    // NODE WIDE, AND DIVIDED, exactly as the queue depth is. The readers of one mount all queue
    // against the same device, so what the storage sees is this number times the processes on the
    // node. Left per process it would multiply with the tensor parallelism, asking one mount for
    // eight times as many readers at TP=8 as the same setting asks for at TP=1.
    //
    // ASYNC ONLY. The synchronous pool and object storage never read this: a mount gets more than
    // one reader only where an engine serves it.
    const unsigned processes = utils::getenv_positive<unsigned>("RUNAI_STREAMER_PROCESS_GROUP_SIZE", 1U);

    // AT LEAST ONE: to_concurrency caps but does not floor, and the division can reach zero on its
    // own. A mount with no readers is a pool with no threads, which reads nothing at all.
    const unsigned each = std::max(1u, configured / processes);
    const unsigned node_total = each * processes;

    // Logged rather than applied silently, as the depth does: a number that never materialises is
    // worse than one that is rejected. Covers both directions - the floor above raises a share of
    // zero, and the division drops any remainder.
    //
    // ONLY WHERE SOMEBODY ASKED. Unset, this reads one, and one per process over N processes is N
    // for the mount - a deviation from a number nobody named.
    //
    // ONCE PER PROCESS, like the cap above: this resolves on every submission.
    static std::atomic<bool> deviation_reported(false);
    if (utils::env_exists("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT") && node_total != configured &&
        !deviation_reported.exchange(true))
    {
        LOG(WARNING) << "RUNAI_STREAMER_FS_WORKERS_PER_MOUNT=" << configured << " over " << processes
                     << " processes on this node is " << each << " each, so a mount is read by "
                     << node_total << " readers rather than the " << configured;
    }

    return each;
}

unsigned Config::resolve_fs_direct_fds()
{
    const auto value = utils::getenv<unsigned long>("RUNAI_STREAMER_FS_DIRECT_FDS", default_fs_direct_fds);
    const auto used = std::clamp(value, 1UL, max_fs_direct_fds);
    if (used != value)
    {
        LOG(WARNING) << "RUNAI_STREAMER_FS_DIRECT_FDS=" << value << " is outside 1 to "
                     << max_fs_direct_fds << "; using " << used;
    }
    return static_cast<unsigned>(used);
}

unsigned Config::to_concurrency(unsigned long value, const char * source)
{
    // Caps BEFORE narrowing. The variables are parsed as 64-bit, so a cast alone would wrap:
    // 4294967301 becomes 5, and 4294967296 becomes 0, which the assertions above then read as a
    // deliberate zero. Both are silently wrong rather than merely too large.
    if (value > max_concurrency)
    {
        LOG(WARNING) << "Value " << value << " from " << source << " is above the limit of "
                     << max_concurrency << " and is capped to it. Each unit costs an OS thread and"
                     << " its own I/O resources";
        return max_concurrency;
    }

    return static_cast<unsigned>(value);
}

unsigned Config::to_fs_workers_per_mount(unsigned long value, const char * source)
{
    // CAPPED LOWER THAN THE CONCURRENCIES, because a unit here costs more than a thread: each
    // reader also builds an io engine with its own ring and a pinned staging slab. The cap is the
    // last thing between an operator's typo and that allocation, so it is set where a mount can
    // still be served rather than where the arithmetic stops overflowing.
    if (value > max_fs_workers_per_mount)
    {
        // ONCE PER PROCESS. The assigner resolves this on every submission and the reporting path
        // asks again on every request, so one warning per call would repeat hundreds of times in a
        // single model load and bury everything else. The condition it reports cannot change: the
        // cap is a constant, and the setting is read at the start of a run.
        static std::atomic<bool> reported(false);
        if (!reported.exchange(true))
        {
            LOG(WARNING) << "Value " << value << " from " << source << " is above the limit of "
                         << max_fs_workers_per_mount << " and is capped to it. Each reader is a thread, "
                         << "an io engine with its own ring, and a pinned staging slab";
        }
        return max_fs_workers_per_mount;
    }

    return static_cast<unsigned>(value);
}

Config::Config(unsigned concurrency, unsigned s3_concurrency, size_t s3_block_bytesize, size_t fs_sync_read_block_bytesize,
               bool enforce_minimum, size_t fs_async_chunk_bytesize, FsQueueDepth fs_async_queue_depth,
               std::string fs_strategy_candidates, unsigned long object_storage_retry_timeout_seconds,
               std::string fs_no_register_buffers, bool fs_register_buffers, bool fs_direct_async,
               unsigned long fs_workers_per_mount_node) :
    fs_workers_per_mount_node(to_fs_workers_per_mount(fs_workers_per_mount_node,
                                                      "RUNAI_STREAMER_FS_WORKERS_PER_MOUNT")),
    concurrency(concurrency),
    s3_concurrency(s3_concurrency),
    s3_block_bytesize(s3_block_bytesize),
    fs_sync_read_block_bytesize(fs_sync_read_block_bytesize),
    fs_async_chunk_bytesize(fs_async_chunk_bytesize),
    fs_strategy_candidates(std::move(fs_strategy_candidates)),
    fs_async_queue_depth(std::move(fs_async_queue_depth)),
    fs_no_register_buffers(split_types(fs_no_register_buffers)),
    fs_register_buffers(fs_register_buffers),
    fs_direct_async(fs_direct_async),
    object_storage_retry_timeout(object_storage_retry_timeout_seconds)
{
    // Resolved here, with the other configuration, so a malformed RUNAI_STREAMER_DIRECT_BLOCK fails
    // like every other malformed variable: runai_file_streamer_start builds a Config first and turns any failure
    // into InvalidParameterError, while a failure in the Streamer that follows becomes UnknownError.
    //
    // It has to be forced, because the value lives behind a cached static and is otherwise resolved
    // lazily on the first read - so a typo would surface mid-load, as a failed read, with nothing
    // naming the variable that caused it.
    (void)posix_io::direct_block_size();

    ASSERT(concurrency) << " threadpool size must be a positive number";

    // Zero divides the workload between no workers, and asks for a zero file descriptor budget.
    ASSERT(s3_concurrency) << "object storage concurrency must be a positive number";

    // A backstop for the positional constructor, whose caller passes a number directly. The values
    // that come from the environment were already capped where they were narrowed, in
    // resolve_obj_concurrency and resolve_fs_settings.
    this->concurrency = to_concurrency(this->concurrency, "the streamer configuration");
    this->s3_concurrency = to_concurrency(this->s3_concurrency, "the streamer configuration");

    ASSERT(s3_block_bytesize) << "s3 chunk bytesize must be positive";

    // Tasks are cut on multiples of this, so zero would divide by zero rather than merely misbehave.
    ASSERT(fs_async_chunk_bytesize) << "file system chunk bytesize must be positive";
    // parse() rejects a zero; a positional caller can still pass one
    ASSERT(this->fs_async_queue_depth.default_value()) << "file system queue depth must be positive";


    if (enforce_minimum)
    {
        if (s3_block_bytesize < common::s3::S3ClientWrapper::min_chunk_bytesize)
        {
            // For S3 requests the chunk size is the minimal value of 5 MB
            LOG(INFO) << "Setting s3 reading block size to 5 MiB";
            this->s3_block_bytesize = common::s3::S3ClientWrapper::min_chunk_bytesize;
        }

        if (fs_sync_read_block_bytesize < min_fs_sync_read_block_bytesize)
        {
            LOG(INFO) << "Setting file system reading block size to 2 MiB";
            this->fs_sync_read_block_bytesize = min_fs_sync_read_block_bytesize;
        }
    }

    // AFTER the clamp, because the clamp is what a zero usually meets first - and it is skipped when
    // the minimum is not enforced. This value sizes the synchronous reader's staging buffers, and a
    // buffer of no bytes reads nothing: the batch would take one per turn and never advance.
    ASSERT(this->fs_sync_read_block_bytesize) << "file system reading block size must be positive";
}

Config::FsSettings Config::resolve_fs_settings()
{
    std::string configured;
    if (utils::try_getenv("RUNAI_STREAMER_FS_QUEUE_DEPTH", configured))
    {
        auto depth = FsQueueDepth::parse(configured);
        const auto concurrency = depth.default_value();   // per-type entries are for the mounts

        LOG(DEBUG) << "File system settings from RUNAI_STREAMER_FS_QUEUE_DEPTH=" << configured;
        return FsSettings{ std::move(depth), concurrency };
    }

    unsigned long legacy = 0;
    if (utils::try_getenv("RUNAI_STREAMER_CONCURRENCY", legacy))
    {
        const auto concurrency = to_concurrency(nonzero(legacy, "RUNAI_STREAMER_CONCURRENCY"),
                                                "RUNAI_STREAMER_CONCURRENCY");

        LOG(DEBUG) << "File system settings from RUNAI_STREAMER_CONCURRENCY=" << legacy
                   << ", because RUNAI_STREAMER_FS_QUEUE_DEPTH is unset";
        return FsSettings{ FsQueueDepth(concurrency), concurrency };
    }

    // Apart, because a read costs a thread in one reader and a queue slot in the other.
    return FsSettings{ FsQueueDepth(Config::default_fs_async_queue_depth), Config::default_concurrency };
}

Config::Config(bool enforce_minimum /* = true */) :
    Config(resolve_fs_settings(), enforce_minimum)
{}

Config::Config(FsSettings fs, bool enforce_minimum) :
    Config(fs.concurrency,
           resolve_obj_concurrency(),
           nonzero(utils::getenv<size_t>("RUNAI_STREAMER_CHUNK_BYTESIZE",
                                         common::s3::S3ClientWrapper::default_chunk_bytesize),
                   "RUNAI_STREAMER_CHUNK_BYTESIZE"),
           nonzero(utils::getenv<size_t>("RUNAI_STREAMER_CHUNK_BYTESIZE", min_fs_sync_read_block_bytesize),
                   "RUNAI_STREAMER_CHUNK_BYTESIZE"),
           enforce_minimum,
           nonzero(utils::getenv<size_t>("RUNAI_STREAMER_FS_CHUNK_BYTESIZE", default_fs_async_chunk_bytesize),
                   "RUNAI_STREAMER_FS_CHUNK_BYTESIZE"),
           std::move(fs.depth),
           utils::getenv<std::string>("RUNAI_STREAMER_FS_STRATEGY", default_fs_strategy_candidates),
           utils::getenv<unsigned long>("RUNAI_STREAMER_S3_TIMEOUT", 0UL),
           utils::getenv<std::string>("RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS",
                                      default_fs_no_register_buffers),
           utils::getenv<bool>("RUNAI_STREAMER_FS_REGISTER_BUFFERS", default_fs_register_buffers),
           utils::getenv<bool>("RUNAI_STREAMER_FS_DIRECT_ASYNC", default_fs_direct_async),
           utils::getenv_positive<unsigned>("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT", 1U))
{}

std::ostream & operator<<(std::ostream & os, const Config & config)
{
    return os << "Streamer concurrency " << config.concurrency << " ; s3 concurrency " << config.s3_concurrency << " ; s3 block size " << config.s3_block_bytesize << " bytes; " << " ; file system block size " << config.fs_sync_read_block_bytesize << " bytes; " << " ; file system chunk size " << config.fs_async_chunk_bytesize << " bytes; " << " ; file system queue depth " << config.fs_async_queue_depth << " (node-wide); " << " ; file system readers per mount " << config.fs_workers_per_mount_node << " (node-wide); " << " ; file system strategy " << config.fs_strategy_candidates << "; object storage retry timeout " << config.object_storage_retry_timeout.count() << " seconds; ";
}

}; // namespace runai::llm::streamer::impl
