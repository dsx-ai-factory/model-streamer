/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device/backends/backends.h"
#include "streamer/impl/streamer/streamer.h"

#include <sys/sysmacros.h>   // major/minor
#include <unistd.h>

#include <fnmatch.h>

#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/logging/logging.h"
#include "utils/scope_guard/scope_guard.h"

#include "streamer/impl/workload/workload.h"
#include "streamer/impl/async_io/async_io_worker/async_io_worker.h"
#include "streamer/impl/async_io/async_io_settings/async_io_settings.h"
#include "streamer/impl/filesystem_worker/filesystem_worker.h"
#include "streamer/impl/object_storage_worker/object_storage_worker.h"
#include "streamer/impl/write/object_storage_write_worker/object_storage_write_worker.h"
#include "streamer/impl/write/write_workload/write_workload.h"
#include "streamer/impl/assigner/assigner.h"
#include "streamer/impl/batches/batches.h"
#include "common/exception/exception.h"
#include "posix_io/alignment/alignment.h"
#include "common/storage_uri/storage_uri.h"

namespace runai::llm::streamer::impl
{

namespace
{

// A client holds a descriptor for each connection, and also some for each event loop of its own. The number
// of loops grows with the cores of the host, so these leave room for hosts with many cores.
constexpr rlim_t fds_per_read_client = 256;
constexpr rlim_t fds_per_write_client = 1024;

// Reading is refused when the hard limit is below this for each client.
constexpr rlim_t min_fds_per_read_client = 64;

rlim_t read_fds(const Config & config)
{
    return config.s3_concurrency * fds_per_read_client;
}

// Raises the soft limit up to the hard limit, and never lowers it. Returns nullptr if it is high enough.
std::unique_ptr<utils::FdLimitSetter> raise_fd_limit(rlim_t desired)
{
    const auto current = utils::get_cur_file_descriptors();
    if (current >= desired)
    {
        LOG(DEBUG) << "Process file descriptors limit is " << current << ", at least the " << desired << " that object storage may need";
        return nullptr;
    }
    LOG(INFO) << "Raising the file descriptors soft limit from " << current << " towards " << desired;
    return std::make_unique<utils::FdLimitSetter>(desired);
}

} // namespace

Streamer::Streamer() : Streamer(Config())
{}

Streamer::Streamer(Config config, Environment environment) :
    _config(std::make_shared<Config>(config)),
    _router(config.fs_strategy_candidates, std::move(environment)),
    // The LOOKUP, not a backend and not one type's factory: the device a submission names picks the
    // implementation, and nothing is loaded until a submission names one. CUDA is the only type
    // backend_for answers today, and this file does not need to know that.
    _device_writer(std::make_shared<DeviceWriter>(device::backend_for)),
    _device_issuer(std::make_shared<DeviceIssuer>(_device_writer)),
    // Three worker factories, one per pool kind, in the order BackendPools takes them: the synchronous
    // filesystem reader (concurrency threads), the async one the strategy router builds per mount, and
    // object storage (s3_concurrency threads). Pools are created lazily on first use of each kind.
    _pools(
        [writer = _device_writer, issuer = _device_issuer, block = config.fs_sync_read_block_bytesize]()
            -> std::unique_ptr<utils::Worker<Workload>>
        {
            return std::make_unique<FileSystemWorker>(writer, issuer, block);
        },
        _router.worker_factory(_device_writer),
        // each object-storage worker reads the streamer's credentials once, at client creation, via this
        // provider. It captures the shared credentials state by value, so the state outlives the worker
        // regardless of destruction order (it never captures `this`).
        [state = _credentials_state, slot = _backend_slot, writer = _device_writer, issuer = _device_issuer,
         retainer = _retained_pools]()
            -> std::unique_ptr<utils::Worker<Workload>>
        {
            return std::make_unique<ObjectStorageWorker>([state]() { return state->get(); }, writer, issuer,
                                                         retainer,
                                                         [slot](const std::shared_ptr<common::s3::StorageUri> & uri) { return slot->get_or_create(uri); });
        },
        _config->concurrency, _config->s3_concurrency),
    // Captures `this` for the responder, which is constructed after the pools: the factory runs only from
    // write_open. A worker keeps its own references, so it does not depend on the streamer afterwards.
    _write_pools(
        [this, state = _credentials_state, slot = _backend_slot, config = _config](std::shared_ptr<WriteSignal> signal)
            -> std::unique_ptr<utils::Worker<WriteWorkload>>
        {
            return std::make_unique<ObjectStorageWriteWorker>(
                [state]() { return state->get(); },
                [slot](const std::shared_ptr<common::s3::StorageUri> & uri) { return slot->get_or_create(uri); },
                _responder, config, std::move(signal));
        }),
    _write_sessions(_config->obj_write_concurrency),
    // One PERSISTENT responder for the streamer's lifetime, shared by all submissions and
    // demuxed by submission_id. increment() grows its expected count per accepted submission.
    _responder(std::make_shared<common::Responder>(0, common::QueueMode::PERSISTENT))
{
    LOG(DEBUG) << config;
}

Streamer::~Streamer()
{
    try
    {
        // At INFO because it is the only way to tell a real direct read from one that bounced every
        // pass through the scratch buffer. Both reach the same bytes and both look identical in the
        // log otherwise, so without this a run that lost congruence reads as a working direct run.
        //
        // Reported here, at the end, because the counters are totals over the streamer's life: a
        // ratio taken mid-run would only describe the submissions seen so far.
        //
        // Silent when nothing was read asynchronously, so a synchronous run does not gain a line of
        // zeroes that means nothing.
        const auto counters = async_counters();
        if (counters.bytes_read != 0)
        {
            LOG(INFO) << "Async io totals: " << counters;
        }

        LOG(DEBUG) << "Streamer shutting down";
        // unblock any consumer parked in response()/pop() on the persistent responder
        _responder->stop();
    }
    catch(...)
    {}
}

common::ResponseCode Streamer::sync_read(const std::string & path, size_t file_offset, size_t bytesize, void * dst)
{
    LOG(SPAM) << "Requested to read " << bytesize << " bytes from " << path << " offset " << file_offset;

    auto r = async_read(path, file_offset, bytesize, dst, 1, &bytesize);
    if (r != common::ResponseCode::Success)
    {
        return r;
    }

    // consume the single response (blocking); consuming it also forgets the submission's registry record
    bool submission_done = false;
    return response(0, submission_done).ret;
}

common::ResponseCode Streamer::async_read(const std::string & path, size_t file_offset, size_t bytesize, void * dst, unsigned num_sizes, size_t * internal_sizes)
{
    common::ResponseCode ret = common::ResponseCode::Success;

    try
    {
        // This convenience wrapper keeps the classic contiguous semantics: the sub ranges tile
        // [file_offset, file_offset + bytesize) in order, and are written consecutively from dst.
        // The general API can express any layout; here the offsets and destinations are accumulated.
        std::vector<FileRanges> request(1);
        request[0].path = path;
        request[0].ranges.reserve(num_sizes);

        size_t offset = file_offset;
        char * destination = static_cast<char *>(dst);
        for (unsigned i = 0; i < num_sizes; ++i)
        {
            request[0].ranges.push_back(ReadRange{ offset, internal_sizes[i], destination });
            offset += internal_sizes[i];
            destination += internal_sizes[i];
        }

        ret = async_request(request, common::Device::host());
    }
    catch(const common::Exception & e)
    {
        LOG(ERROR) << "caught exception " << e.what();
        ret = e.error();
    }

    return ret;
}

common::ResponseCode Streamer::CredentialsState::set(const common::s3::Credentials & credentials)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    if (!_credentials.has_value())
    {
        _credentials = credentials;   // first set wins
        return common::ResponseCode::Success;
    }

    // set-once: re-setting the same credentials is a no-op (concurrent submitters all set the same value);
    // a different set is rejected - the client may already be built from the first set, so silently
    // replacing them would be misleading.
    if (_credentials.value() != credentials)
    {
        LOG(ERROR) << "Credentials were already set to a different value; create a new streamer to use different credentials";
        return common::ResponseCode::CredentialsAlreadySet;
    }

    return common::ResponseCode::Success;
}

common::s3::Credentials Streamer::CredentialsState::get() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _credentials.value_or(common::s3::Credentials{});
}

common::ResponseCode Streamer::set_credentials(const common::s3::Credentials & credentials)
{
    return _credentials_state->set(credentials);
}

common::s3::Credentials Streamer::credentials() const
{
    return _credentials_state->get();
}

const AsyncIoStats & Streamer::stats() const
{
    return _stats;
}

AsyncIoCounters Streamer::async_counters() const
{
    return _router.counters();
}

unsigned Streamer::fs_readers_per_mount(const std::vector<std::string> & paths)
{
    // NO ASYNCHRONOUS READER, NO READERS AT ALL. The synchronous reader serves every mount from one
    // shared pool sized by RUNAI_STREAMER_CONCURRENCY, so nothing here builds a reader per mount and
    // a ring grown for them would be grown for nobody. The first exclusion groups() makes.
    if (!_router.may_be_async())
    {
        return 1;
    }

    const unsigned asked = Config::fs_workers_per_mount();

    // Filesystem paths only, for the reason direct_block_for gives: an object-storage URI names no
    // mount, and stat'ing "s3:/" would report the current directory's.
    std::vector<std::string> filesystem;
    filesystem.reserve(paths.size());
    for (const auto & path : paths)
    {
        if (try_parse_uri(path) == nullptr)
        {
            filesystem.push_back(path);
        }
    }

    const auto mounts = _router.depths_for(filesystem, _config->fs_async_queue_depth);

    // SUMMED over the mounts, because they all drain into ONE ring and the caller multiplies this
    // by a per-reader budget. A request spanning two mounts builds an engine for each, and their
    // readers fill the same slots.
    //
    // It can over-report where two mounts share an engine, which BackendPools does once its engine
    // cap is reached. Erring that way on purpose: an over-sized ring costs memory, while an
    // under-sized one leaves readers waiting on slots, which costs the read rate.
    unsigned readers = 0;
    for (const auto depth : mounts.depths)
    {
        readers += AsyncIoSettings::readers_within(asked, depth);
    }

    if (readers != 0)
    {
        return readers;
    }

    // Every mount we read serves these files from the synchronous pool, so no reader is built for
    // them however deep the queue is.
    if (mounts.served_by_the_sync_reader)
    {
        return 1;
    }

    // Nothing named a mount we could read: no path, object storage only, or nothing stattable. The
    // default depth is the only answer left, and it is the one the pool uses for an unlisted type.
    return AsyncIoSettings::readers_within(asked,
                                           _config->fs_async_queue_depth.default_value());
}

unsigned Streamer::async_engines() const
{
    return _pools.async_engines();
}

common::ResponseCode Streamer::set_fs_strategy(const std::string & candidates)
{
    return _router.set_candidates(candidates);
}

posix_io::Strategy Streamer::fs_strategy() const
{
    return _router.strategy();
}

bool Streamer::async_pool_used() const
{
    return _pools.async_pool_used();
}

common::Response Streamer::response(unsigned timeout_ms, bool & submission_done)
{
    submission_done = false;

    // Persistent + timed pop: a drained-but-open responder is not terminal (it blocks / times
    // out); FinishedError comes only from teardown. Completion is per-submission, tracked below.
    auto r = _responder->pop(timeout_ms);

    if (r.ret != common::ResponseCode::FinishedError && r.ret != common::ResponseCode::TimedOut)
    {
        // The response to a close ends its write: the handle leaves the table and its pool becomes idle.
        // Not asked while writing is off, so that a read pays nothing for it.
        if (_config->write_enabled)
        {
            if (const auto handle = _write_sessions.on_response(r); handle.has_value())
            {
                _write_pools.release(handle.value());
            }
        }

        submission_done = consume_submission_response(r.submission_id);
    }

    return r;
}

common::ResponseCode Streamer::async_request(
    std::vector<FileRanges> & request,
    common::Device device,
    SubmissionId * out_submission_id)
{
    // Default the caller's id to 0 ("none"). It is overwritten with the real id the instant one is
    // minted (below), so only a failure before that point (verify / plugin lock) reports no id.
    if (out_submission_id != nullptr)
    {
        *out_submission_id = 0;
    }

    // verify input
    verify_requests(request);

    // A streamer serves a single object-storage plugin; reject a submission that mixes object-storage plugins
    // or differs from the locked plugin. Nothing is committed yet, so returning is clean. Credentials are
    // streamer-scoped and read only at client creation (in the worker), so they are not touched here.
    if (const auto ret = lock_object_plugin(request); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    // One response per range whatever its size, so total_ranges counts every range - a zero-sized one is
    // completed below without reaching storage. A COUNT, unlike total_bytes beside it.
    size_t total_ranges = 0;
    size_t total_bytes = 0;
    for (const auto & file : request)
    {
        total_ranges += file.ranges.size();
        for (const auto & range : file.ranges)
        {
            total_bytes += range.size;
        }
    }

    // The responder and the submission registry both carry the expected count as `unsigned`, so a total
    // that does not fit would truncate to total_ranges % 2^32 - fewer responses expected than ranges
    // submitted, so the submission reports done early and the caller frees buffers still being written.
    // Rejected before an id is minted, rather than narrowed silently.
    //
    // Untested on purpose: unreachable below ~4.29 billion ranges in one submission.
    if (total_ranges > std::numeric_limits<unsigned>::max())
    {
        LOG(ERROR) << "Submission has " << total_ranges << " ranges, which exceeds the maximum of "
                   << std::numeric_limits<unsigned>::max();
        return common::ResponseCode::InvalidParameterError;
    }

    // Settle which filesystem strategy this streamer uses - once, here, for the same reasons as the
    // plugin lock above: nothing is committed yet, so returning is clean, and every setter has had
    // its chance to run. Idempotent, so every later submission takes a fast path through it.
    //
    // ONLY for a filesystem submission that READS something. The strategy names a filesystem engine,
    // so resolving it otherwise fails a submission for a reason that cannot apply to it - an
    // unservable strategy rejecting an S3 read, or a request with no ranges at all. A lone empty
    // `s3://` entry arrives here as a filesystem submission, because is_object_storage_submission
    // ignores files with no ranges.
    //
    // Still BEFORE the id is minted, so a refusal leaves nothing behind.
    const bool object_storage = is_object_storage_submission(request);

    if (!object_storage && total_ranges != 0)
    {
        if (const auto ret = _router.resolve(); ret != common::ResponseCode::Success)
        {
            return ret;
        }
    }

    // Mint the submission id up front so batches can be stamped with it, and hand it back to the
    // caller immediately: the id is always reported once it exists, regardless of how the call
    // ends. On success it identifies the submission; on a failure AFTER commit (a dispatch throw
    // under memory pressure) it lets the caller drain this submission's already-accounted
    // responses; on a pre-commit build failure it is informational (the caller sees the error and
    // will not wait on it). The submission is committed (registered + increment + dispatched) only
    // once fully built, so a build failure below just returns the error - no registry entry, no
    // increment, no workloads, and no shared cancel() that would disturb other submissions.
    const SubmissionId submission_id = _submissions.generate();
    if (out_submission_id != nullptr)
    {
        *out_submission_id = submission_id;
    }

    // A submission with no ranges at all owes no responses, so it is deliberately NOT registered:
    // completion is driven by consuming responses, and _submissions.add() with an expected count of
    // zero would insert an entry that consume() can never erase. Returning Success with the minted id
    // leaves nothing behind. (A submission whose ranges are all ZERO SIZED is different - it does owe
    // one response per range, and goes through the normal path below.)
    if (total_ranges == 0)
    {
        LOG(DEBUG) << "Submission " << submission_id << " contains no ranges; nothing to read";
        return common::ResponseCode::Success;
    }

    // Object storage has no mount to probe and no strategy to consult, so it is not asked.
    const auto groups = object_storage ? FsAsyncRouter::Groups{}
                                       : _router.groups(request, _config->fs_async_queue_depth, device,
                                                        [this](const std::string & fs_type)
                                                        { return _config->registers_buffers(fs_type); },
                                                        _config->fs_direct_async);
    Assigner assigner(request, _config, groups.by_file);

    std::vector<Workload> workloads(assigner.num_workloads());

    // Create batches for each contiguous transfer. Batches is built per transfer rather than per file:
    // within a transfer the ranges tile one contiguous span of both file and destination, which is the
    // assumption Batch is built on. A file whose ranges are not all adjacent yields several transfers.

    unsigned params_file_index = 0;
    bool has_params = false;
    common::s3::S3ClientWrapper::Params params;

    for (const auto & transfer : assigner.transfers())
    {
        const auto & path = request[transfer.file_index].path;

        // Transfers are produced grouped by file, so the params are rebuilt only when the file changes;
        // handle_s3 parses the URI, which would otherwise be repeated for every transfer of a file.
        if (!has_params || transfer.file_index != params_file_index)
        {
            params = handle_s3(transfer.file_index, path);
            params_file_index = transfer.file_index;
            has_params = true;
        }

        LOG(DEBUG) << "Submission " << submission_id << " creating batches for file index " << transfer.file_index
                   << " path: " << path << " offset " << transfer.offset << " size " << transfer.size
                   << " ranges " << transfer.range_sizes.size() << " from index " << transfer.first_range_index;

        Batches batches(submission_id, transfer.file_index, transfer.tasks, _config, _responder, path, params,
                        transfer.range_sizes, transfer.first_range_index, device);
        const auto num_batches = batches.size();
        LOG(DEBUG) << "Created " << num_batches << " batches for file index " << transfer.file_index;
        for (size_t j = 0; j < num_batches; ++j)
        {
            auto & batch = batches[j];
            if (batch.tasks.size() == 0)
            {
                LOG(WARNING) << "Found empty batch " << batch;
                continue;
            }

            const auto workload_index = batch.workload_index;

            LOG(DEBUG) << "Submission " << submission_id << " Batch: file index " << batch.file_index << " with " << batch.tasks.size() << " tasks for workload " << workload_index << " total bytes " << batch.total_bytes();

            const auto & result = workloads[workload_index].add_batch(std::move(batch));
            LOG(DEBUG) << "Submission " << submission_id << " added batch to workload " << workload_index << " with result " << result;
            if (result != common::ResponseCode::Success)
            {
                LOG(ERROR) << "Submission " << submission_id << " failed to add batch to workload " << workload_index << " error: " << result;
                return result; // nothing committed yet
            }
        }
    }

    // Commit the submission: register it, grow the persistent responder's expected count, then
    // dispatch. increment() must happen before any workload runs so _running covers the responses.
    // narrowing is safe: the guard above rejected anything that does not fit
    const auto expected_responses = static_cast<unsigned>(total_ranges);
    _submissions.add(submission_id, expected_responses, total_bytes);
    _responder->increment(expected_responses);

    // The drain guard relies on push_back's strong guarantee for the workload whose push throws,
    // which holds only because Workload's move is noexcept (so the throw is the node allocation,
    // before the move). Enforce it so a future throwing-move member fails the build here.
    static_assert(std::is_nothrow_move_constructible<Workload>::value,
                  "Workload move must be noexcept for the async_request dispatch drain to be safe");

    // If dispatch throws (e.g. bad_alloc) after increment(), drain the not-yet-dispatched
    // workloads (index >= next) as UnknownError on unwind, so every sub-range still completes and
    // the responder/registry reach zero - the consumer gets a clean failure instead of hanging.
    size_t next = 0;
    utils::ScopeGuard drain_guard([&]() { drain_undispatched(submission_id, workloads, next); });

    try
    {
        for (; next < workloads.size(); ++next) // ++next runs after the body, so a throwing push leaves next at it
        {
            if (workloads[next].size() > 0)
            {
                LOG(DEBUG) << "Submission " << submission_id << " sending workload to worker with batches " << workloads[next].size();

                // Route to this workload's pool - a workload is homogeneous.
                //
                // The filesystem choice is the strategy resolved above, which is streamer-scoped, so
                // The pool was decided per file before the batches were built, and nothing moves
                // between pools afterwards - so this only reads the answer.
                const int group = workloads[next].is_object_storage() ? -1 : assigner.group_of_workload(next);

                if (workloads[next].is_object_storage())
                {
                    _pools.push(BackendPools::Pool::ObjectStorage, std::move(workloads[next]));
                }
                else if (group < 0)
                {
                    _pools.push(BackendPools::Pool::FileSystem, std::move(workloads[next]));
                }
                else
                {
                    // The mount picks the engine. Every task in this workload is on one mount, which
                    // is why the group exists - see Assigner's group_by_file.
                    ASSERT(static_cast<size_t>(group) < groups.devices.size())
                        << "async workload " << next << " has group " << group
                        << " but only " << groups.devices.size() << " mounts were probed";

                    workloads[next].direct_block = groups.blocks[group];
                    workloads[next].direct_fds = groups.spreads[group] ? _config->fs_direct_fds : 1;
                    _pools.push_async(groups.devices[group], groups.blocks[group], groups.depths[group],
                                      groups.registers[group], groups.async_direct[group],
                                      std::move(workloads[next]));
                }
            }
        }
    }
    catch (...)
    {
        // UnknownError - "abort everything" - because the drain is best-effort: a range may end up with
        // no response and the submission may never complete, so a caller told to carry on would wait
        // forever. Normalised here so a future common::Exception cannot surface its own code instead.
        LOG(ERROR) << "Submission " << submission_id << " failed during dispatch; reporting UnknownError";
        return common::ResponseCode::UnknownError;
    }

    drain_guard.cancel(); // all workloads dispatched

    // Recorded only once every workload is dispatched. A submission that failed before this point was
    // never read by anything, so recording it would say a run happened that did not.
    {
        SubmissionStats stats;
        stats.submission_id = submission_id;
        stats.shared_engine_mounts = _pools.shared_engine_mounts();

        // Object-storage files are left out rather than labelled: the strategy names a filesystem
        // reader, and none of it applies to them.
        if (!object_storage)
        {
            stats.files.reserve(request.size());
            for (size_t i = 0; i < request.size(); ++i)
            {
                const int group = i < groups.by_file.size() ? groups.by_file[i] : -1;
                stats.files.push_back({ request[i].path,
                                        group < 0 ? posix_io::Strategy::SyncBuffered
                                                  : _router.strategy() });
            }
        }

        _stats.record(stats);
    }

    return common::ResponseCode::Success;
}

common::ResponseCode Streamer::write_open(const std::string & path, size_t total_size, WriteHandle * out_handle)
{
    if (!_config->write_enabled)
    {
        LOG(ERROR) << "Writing is not enabled; set RUNAI_STREAMER_WRITE_ENABLED before the streamer is created";
        return common::ResponseCode::WriteDisabled;
    }

    const auto uri = try_parse_uri(path);
    if (uri == nullptr || out_handle == nullptr)
    {
        LOG(ERROR) << "Cannot open " << path << " for writing: it is not an object storage URI";
        return common::ResponseCode::InvalidParameterError;
    }

    // The plugin library is asked before the streamer is bound to it, so that a store that cannot be
    // written leaves the streamer free for another one. Loading the library is local.
    const auto type = common::s3::BackendContext::get_libstreamers_plugin_type(uri);
    auto & plugins = common::s3::PluginRegistry::instance();
    if (!plugins.acquire(type)->api.supports_write())
    {
        LOG(ERROR) << "Cannot open " << path << " for writing: its object storage plugin does not support writing";
        plugins.release_if_unused(type);
        return common::ResponseCode::InvalidParameterError;
    }

    if (const auto ret = _backend_slot->bind(type); ret != common::ResponseCode::Success)
    {
        plugins.release_if_unused(type);
        return ret;
    }

    // handle_s3 sets up the teardown of the plugin's clients and, as reads need, ignores a plugin that
    // cannot be opened. The context is asked for again to report that here. The store is not contacted.
    handle_s3(0, path);
    _backend_slot->get_or_create(uri);

    // Clients that read count too: they keep their descriptors while idle, and reads may follow.
    std::call_once(_write_fd_limit_flag, [this]()
    {
        _write_fd_limit = raise_fd_limit(read_fds(*_config) + _config->obj_write_concurrency * fds_per_write_client);
    });

    if (const auto ret = _write_sessions.open(path, total_size, out_handle); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    try
    {
        _write_pools.assign(*out_handle);
    }
    catch (...)
    {
        _write_sessions.remove(*out_handle);
        *out_handle = 0;
        throw;
    }
    return common::ResponseCode::Success;
}

common::ResponseCode Streamer::async_write_request(
    std::vector<HandleRanges> & request,
    common::Device device,
    SubmissionId * out_submission_id)
{
    if (out_submission_id != nullptr)
    {
        *out_submission_id = 0;
    }

    if (!_config->write_enabled)
    {
        return common::ResponseCode::WriteDisabled;
    }

    if (!device.is_host())
    {
        LOG(ERROR) << "Writing from " << device << " is not supported";
        return common::ResponseCode::UnsupportedDeviceType;
    }

    size_t total_ranges = 0;
    size_t total_bytes = 0;
    for (const auto & file : request)
    {
        total_ranges += file.ranges.size();
        for (const auto & range : file.ranges)
        {
            total_bytes += range.size;
        }
    }
    if (total_ranges > std::numeric_limits<unsigned>::max())
    {
        return common::ResponseCode::InvalidParameterError;
    }

    const SubmissionId submission_id = _submissions.generate();

    // Built before the call is checked, to keep the check and the queueing short: a handle that is not
    // open throws here, and a call that the check refuses drops its workloads.
    //
    // One workload for each handle of the call, with its ranges as tasks in the order given. A batch holds
    // ranges that continue each other, so a range that does not opens a new batch; the worker refuses it.
    // No chunk boundary applies to a write, so the chunk size is the largest one.
    constexpr size_t no_chunks = std::numeric_limits<size_t>::max();
    std::vector<WriteWorkload> workloads;
    workloads.reserve(request.size());
    for (unsigned file_index = 0; file_index < request.size(); ++file_index)
    {
        const auto & file = request[file_index];
        if (file.ranges.empty())
        {
            continue;
        }

        const auto path = _write_sessions.path(file.handle);

        const common::s3::S3ClientWrapper::Params params(try_parse_uri(path), _config->s3_block_bytesize, _config->s3_concurrency);
        WriteWorkload workload(file.handle, WriteWorkload::Kind::Write, path, _write_sessions.total_size(file.handle));

        Tasks tasks;
        const auto add_batch = [&]()
        {
            workload.batches.emplace_back(submission_id, 0, file_index, path, params, std::move(tasks), _responder, _config, no_chunks, device);
            tasks = Tasks();
        };

        for (unsigned index = 0; index < file.ranges.size(); ++index)
        {
            const auto & range = file.ranges[index];
            if (!tasks.empty() && tasks.back().info.end != range.offset)
            {
                add_batch();
            }
            auto range_request = std::make_shared<Request>(range.offset, file_index, index, 1, range.size,
                                                           const_cast<char *>(static_cast<const char *>(range.src)));
            tasks.emplace_back(std::move(range_request), range.offset, range.size, 0);
        }
        add_batch();
        workloads.push_back(std::move(workload));
    }

    const auto guard = std::unique_lock<std::mutex>(_write_order);

    // The last check that can refuse the call: it records the bytes as handed over.
    if (const auto ret = _write_sessions.accept(request); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    // As for a read: a call with no ranges owes no response, so its submission is not registered.
    if (total_ranges == 0)
    {
        if (out_submission_id != nullptr)
        {
            *out_submission_id = submission_id;
        }
        return common::ResponseCode::Success;
    }

    const auto expected_responses = static_cast<unsigned>(total_ranges);
    _submissions.add(submission_id, expected_responses, total_bytes);
    _responder->increment(expected_responses);

    // Not before: a submission that is returned is one that will be answered.
    if (out_submission_id != nullptr)
    {
        *out_submission_id = submission_id;
    }

    size_t next = 0;
    try
    {
        for (; next < workloads.size(); ++next)
        {
            _write_pools.push(std::move(workloads[next]));
        }
    }
    catch (...)
    {
        // The ranges that reached no worker are answered here, so that the submission completes. Their
        // bytes stay recorded as handed over, which fails a commit of their objects.
        LOG(ERROR) << "Submission " << submission_id << " failed to reach its write workers";
        for (; next < workloads.size(); ++next)
        {
            for (auto & batch : workloads[next].batches)
            {
                try { batch.handle_error(common::ResponseCode::UnknownError, Batch::Operation::Write); }
                catch (...) {}
            }
        }
        return common::ResponseCode::UnknownError;
    }

    return common::ResponseCode::Success;
}

common::ResponseCode Streamer::write_close(WriteHandle handle, bool commit, SubmissionId * out_submission_id)
{
    if (out_submission_id != nullptr)
    {
        *out_submission_id = 0;
    }

    if (!_config->write_enabled)
    {
        return common::ResponseCode::WriteDisabled;
    }

    std::string path;
    size_t total_size = 0;
    try
    {
        path = _write_sessions.path(handle);
        total_size = _write_sessions.total_size(handle);
    }
    catch (const common::Exception & e)
    {
        LOG(ERROR) << "Write handle " << handle << " is not open";
        return e.error();
    }

    const auto guard = std::unique_lock<std::mutex>(_write_order);

    const SubmissionId close_id = _submissions.generate();
    size_t accepted = 0;
    if (const auto ret = _write_sessions.close(handle, commit, close_id, &accepted); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    bool registered = false;
    try
    {
        _submissions.add(close_id, 1, 0);
        _responder->increment(1);
        registered = true;

        _write_pools.push(WriteWorkload(handle, commit ? WriteWorkload::Kind::Commit : WriteWorkload::Kind::Discard, path, total_size, close_id, accepted));
    }
    catch (...)
    {
        // The worker was not told, so the handle stays open and can be closed again. Reopened before the
        // submission is answered: the response of a close that is recorded removes its handle.
        LOG(ERROR) << "The close of write handle " << handle << " failed to reach its worker";
        _write_sessions.reopen(handle);
        if (registered)
        {
            if (out_submission_id != nullptr)
            {
                *out_submission_id = close_id;
            }
            try { _responder->push(common::Response(close_id, 0, 0, common::ResponseCode::UnknownError)); }
            catch (...) {}
        }
        return common::ResponseCode::UnknownError;
    }

    if (out_submission_id != nullptr)
    {
        *out_submission_id = close_id;
    }
    return common::ResponseCode::Success;
}

void Streamer::drain_undispatched(SubmissionId submission_id, std::vector<Workload> & workloads, size_t from)
{
    LOG(ERROR) << "Submission " << submission_id << " failed to dispatch; draining undispatched workloads as errors";

    // Only workloads[from .. end] - the failed one and the un-attempted ones. workloads[0 .. from)
    // were already moved into the pool and are intentionally not referenced.
    for (size_t i = from; i < workloads.size(); ++i)
    {
        if (workloads[i].size() > 0)
        {
            try { workloads[i].fail(common::ResponseCode::UnknownError); }
            catch (...) {} // best-effort under severe OOM
        }
    }
}

bool Streamer::consume_submission_response(SubmissionId submission_id)
{
    // SubmissionsMgr owns the registry + its mutex (a strict leaf); logging happens here, outside
    // that lock. Consuming a response for an unknown submission is an accounting bug and ASSERTs
    // inside consume() rather than returning.
    const auto result = _submissions.consume(submission_id);

    if (result.outcome == SubmissionsMgr::Result::Outcome::Completed)
    {
        LOG(INFO) << "Submission " << submission_id << " completed: " << utils::logging::human_readable_size(result.total_bytes)
                  << " in " << result.elapsed_ms << " ms, " << utils::logging::human_readable_size(result.throughput_bps) << "/s";
        return true;
    }

    return false;
}

// Every destination is now caller-supplied and really dereferenced, so unlike the previous API - where only
// dsts[0] was ever used, and so only it could be checked - every range's destination is validated here.
//
// Deliberately NOT rejected:
//   - a file with no ranges: it contributes no responses and never reaches storage
//   - a range of size zero: it is completed as Success immediately (see async_request), so the caller
//     still receives exactly one response per range
//
// Overlapping destinations are NOT verified: laying out the destination buffer is the caller's
// responsibility. Such a check is possible here if it is ever wanted - sort the ranges by destination and
// compare each against its neighbour, O(n log n) per submission.
void Streamer::verify_requests(std::vector<FileRanges> & request)
{
    for (const auto & file : request)
    {
        LOG(SPAM) << "Requested to read asynchronously " << file.ranges.size() << " ranges from " << file.path;

        for (const auto & range : file.ranges)
        {
            // a zero-sized range writes nothing, so a null destination is harmless there
            if (range.size > 0 && range.dst == nullptr)
            {
                LOG(ERROR) << "Destination buffer is null for " << file.path << " offset " << range.offset;
                throw common::Exception(common::ResponseCode::InvalidParameterError);
            }
        }
    }
}

bool Streamer::is_object_storage_submission(const std::vector<FileRanges> & request)
{
    for (const auto & file : request)
    {
        // A file with no ranges reaches no storage, so it must not decide the backend - the same rule
        // lock_object_plugin and Assigner::check_object_storage already follow.
        if (file.ranges.empty())
        {
            continue;
        }

        return try_parse_uri(file.path) != nullptr;
    }

    return false;
}

common::ResponseCode Streamer::direct_block_for(const std::vector<std::string> & paths,
                                                size_t & out_block)
{
    // Filesystem paths only: an object-storage URI names no mount, and stat'ing "s3:/" would report
    // the current directory's mount instead. A submission cannot legally mix the two, but this runs
    // before any submission is validated.
    std::vector<std::string> filesystem;
    filesystem.reserve(paths.size());

    for (const auto & path : paths)
    {
        if (try_parse_uri(path) == nullptr)
        {
            filesystem.push_back(path);
        }
    }

    return _router.direct_block_for(filesystem, out_block);
}


common::ResponseCode Streamer::lock_object_plugin(const std::vector<FileRanges> & request)
{
    // Classify every path, and reject a submission that mixes backends - either two object-storage
    // plugins, or filesystem and object storage together.
    //
    // A STREAMER serves both kinds happily: BackendPools holds one pool per kind, created lazily, so a
    // filesystem submission and an object-storage submission can follow each other on the same streamer.
    // A SUBMISSION must pick one, because the Assigner divides it with a single backend's worker count
    // and block size, and a workload must be homogeneous for BackendPools::push to route it. Without
    // this check a mixed submission is accepted or rejected depending on where the assigner's slice
    // happens to land - InvalidParameterError out of Workload::add_batch when both kinds share a
    // workload, silently accepted with the wrong block size when they do not.
    std::optional<BackendPools::Plugin> submission_plugin;
    std::optional<common::s3::ObjectPluginType> submission_type;
    bool has_filesystem = false;
    for (const auto & file : request)
    {
        // A file with no ranges reaches no storage at all (verify_requests accepts it deliberately, and it
        // yields no transfer), so it must not influence backend selection. Classifying it would let an
        // empty "s3://..." entry permanently lock the streamer's plugin - and build the object-storage
        // pool - for a submission that reads nothing, and would reject a filesystem submission that merely
        // carries an empty object-storage entry alongside it.
        if (file.ranges.empty())
        {
            continue;
        }

        auto uri = try_parse_uri(file.path);
        if (uri == nullptr)
        {
            has_filesystem = true;
            continue;   // filesystem path
        }

        const auto plugin = uri->is_gcs()   ? BackendPools::Plugin::GCS
                          : uri->is_azure() ? BackendPools::Plugin::Azure
                          :                   BackendPools::Plugin::S3;

        if (submission_plugin.has_value() && submission_plugin.value() != plugin)
        {
            LOG(ERROR) << "Submission mixes object storage plugins; rejecting";
            return common::ResponseCode::UnsupportedBackendMix;
        }
        submission_plugin = plugin;
        submission_type = common::s3::BackendContext::get_libstreamers_plugin_type(uri);
    }

    if (!submission_plugin.has_value())
    {
        return common::ResponseCode::Success;   // pure filesystem submission - nothing to lock
    }

    if (has_filesystem)
    {
        LOG(ERROR) << "Submission mixes filesystem and object storage paths; rejecting";
        return common::ResponseCode::UnsupportedBackendMix;
    }

    // The slot decides the plugin first, so a listing, a failed load or a concurrent submission cannot leave the
    // slot and the pool on different plugins; the pool is locked only for a plugin the slot holds.
    if (const auto ret = _backend_slot->bind(submission_type.value()); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    // Lock the object-storage pool to this plugin (first submission) or verify it matches; the lock lives in
    // BackendPools, alongside the ObjectStorage pool it constrains
    return _pools.lock_object_plugin(submission_plugin.value());
}

std::shared_ptr<common::s3::StorageUri> Streamer::try_parse_uri(const std::string & path)
{
    std::shared_ptr<common::s3::StorageUri> uri;
    try
    {
        uri = std::make_shared<common::s3::StorageUri>(path);
    }
    catch(const std::exception& e)
    {
    }
    return uri;
}

void Streamer::make_backend_context(const std::shared_ptr<common::s3::StorageUri> & uri)
{
    // A plugin that cannot be loaded or opened is reported when the worker builds its client, as the
    // submission's error: nothing is stored here on a failure, so the next submission tries again.
    try
    {
        _backend_slot->get_or_create(uri);
    }
    catch (const common::Exception &)
    {
    }
}

common::s3::S3ClientWrapper::Params Streamer::handle_s3(unsigned file_index, const std::string & path)
{
    auto uri = try_parse_uri(path);

    if (uri != nullptr)
    {
        // streaming-only setup (fd limit + stop), once. If the fd-limit raise throws
        // (InsufficientFdLimit) the flag stays unset, so a later submission retries.
        std::call_once(_s3_stream_init_flag, [this]()
        {
            const rlim_t required_fds = static_cast<rlim_t>(_config->s3_concurrency) * min_fds_per_read_client;
            const auto max_fds = utils::get_max_file_descriptors();
            if (max_fds < required_fds)
            {
                LOG(ERROR) << "Insufficient file descriptors hard limit " << max_fds << " for concurrency level " << _config->s3_concurrency << " ; increase it to " << read_fds(*_config) << " or higher, depending on your application fd usage";
                throw common::Exception(common::ResponseCode::InsufficientFdLimit);
            }
            _fd_limit = raise_fd_limit(read_fds(*_config));
            _s3_stop = std::make_unique<S3Stop>(_backend_slot);
        });

        // S3Cleanup: shared by list_files and streaming, created once
        std::call_once(_s3_cleanup_init_flag, [this]() { _s3 = std::make_unique<S3Cleanup>(_backend_slot); });

        make_backend_context(uri);
    }

    // Batch params carry only the URI (used by the per-read path) - no credentials. Credentials are applied
    // once, at client creation, from the streamer's credentials() (see ObjectStorageWorker::capacity).
    return common::s3::S3ClientWrapper::Params(uri, _config->s3_block_bytesize, _config->s3_concurrency);
}

std::vector<std::pair<std::string, size_t>> Streamer::list_files(
    const std::string & prefix,
    bool is_recursive,
    const std::vector<std::string> & allow_patterns,
    const std::vector<std::string> & ignore_patterns)
{
    // fnmatch(3) filtering, matching the behavior of Python fnmatch.fnmatch(path, pattern)
    auto keep = [&](const char * path) -> bool
    {
        if (!allow_patterns.empty())
        {
            bool matched = false;
            for (const auto & p : allow_patterns)
            {
                if (fnmatch(p.c_str(), path, 0) == 0) { matched = true; break; }
            }
            if (!matched) return false;
        }
        for (const auto & p : ignore_patterns)
        {
            if (fnmatch(p.c_str(), path, 0) == 0) return false;
        }
        return true;
    };

    std::vector<std::pair<std::string, size_t>> results;

    auto uri = try_parse_uri(prefix);

    if (uri != nullptr)
    {
        // Any code path that uses the S3 plugin must release its clients and the backend handle
        // when the streamer shuts down (~Streamer). stop() and the fd limit are streaming-only:
        // listing is a single synchronous call with no in-flight async reads and no threadpool
        // workers to unblock. Shares the S3Cleanup once_flag with handle_s3 so it is created once.
        std::call_once(_s3_cleanup_init_flag, [this]() { _s3 = std::make_unique<S3Cleanup>(_backend_slot); });

        // listing builds a client, so read the streamer's credentials here (a client-creation point)
        common::s3::S3ClientWrapper::Params params(uri, credentials(), _config->s3_block_bytesize,
                                                  _config->s3_concurrency);
        common::s3::S3ClientWrapper wrapper(_backend_slot->get_or_create(uri), params);

        common::backend_api::ObjectFileEntry_t * entries = nullptr;
        unsigned num_entries = 0;
        auto ret = wrapper.list_files(prefix.c_str(), is_recursive ? 1 : 0, &entries, &num_entries);
        if (ret != common::ResponseCode::Success)
        {
            throw common::Exception(ret); // entries is not allocated on error
        }

        // free_file_list is a no-op for nullptr (empty listing); ScopeGuard is
        // constructed only on the success path so it never fires on error.
        utils::ScopeGuard guard([&]{ wrapper.free_file_list(entries, num_entries); });

        for (unsigned i = 0; i < num_entries; ++i)
        {
            if (keep(entries[i].path))
            {
                results.emplace_back(entries[i].path, entries[i].size);
            }
        }
    }
    else
    {
        namespace fs = std::filesystem;
        const fs::path root(prefix);

        auto process = [&](const fs::directory_entry & entry)
        {
            if (entry.is_regular_file() && keep(entry.path().c_str()))
            {
                results.emplace_back(entry.path().string(), static_cast<size_t>(entry.file_size()));
            }
        };

        // A path that is not a directory, or a directory that cannot be read at any depth, fails the
        // whole listing: a partial list would load a model with files missing.
        try
        {
            if (!fs::exists(root))
            {
                throw common::Exception(common::ResponseCode::FileAccessError);
            }

            if (is_recursive)
            {
                for (const auto & e : fs::recursive_directory_iterator(root)) process(e);
            }
            else
            {
                for (const auto & e : fs::directory_iterator(root)) process(e);
            }
        }
        catch (const fs::filesystem_error & e)
        {
            LOG(ERROR) << "Failed listing files in '" << prefix << "': " << e.what();
            throw common::Exception(common::ResponseCode::FileAccessError);
        }
    }

    return results;
}

}; // namespace runai::llm::streamer::impl
