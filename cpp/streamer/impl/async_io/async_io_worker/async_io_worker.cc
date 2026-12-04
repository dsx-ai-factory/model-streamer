/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// O_DIRECT is a GNU extension, so this must come before any libc header.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "streamer/impl/async_io/async_io_worker/async_io_worker.h"

#include "posix_io/completion_mapper/completion_mapper.h"

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <utility>

#include "posix_io/alignment/alignment.h"
#include "common/exception/exception.h"
#include "utils/fd/fd.h"
#include "utils/env/env.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

namespace
{

// How long a wait may block before returning empty so the worker can notice `stopped`.
//
// 50 ms, a constant rather than a knob. It has no throughput role - with requests outstanding the wait
// returns on the first completion, never at the timeout - so it only bounds how long teardown takes to
// be noticed. An idle wakeup costs a syscall return, so anything from 1 ms to 200 ms is defensible;
// there is nothing here a measurement would resolve.
constexpr unsigned WaitTimeoutMs = 50;

// One pinning call per slab. The whole pool is depth x chunk - 512 MiB at depth 64 - and filling it
// takes about 135 ms at the ~3.8 GB/s the driver registers at, which is the entire first-round
// deficit measured on nscale (16 GiB round: 10.64 GB/s first against 11.82 steady).
//
// Small slabs mean more calls; large ones mean the first read waits longer for its first slab. Which
// of the two dominates is measured rather than assumed - RUNAI_STREAMER_DEVICE_SLAB_BYTESIZE exists
// so the sweep can be run without rebuilding.
size_t device_slab_bytesize()
{
    static const size_t configured =
        utils::getenv_positive<size_t>("RUNAI_STREAMER_DEVICE_SLAB_BYTESIZE", 16ul << 20);
    return configured;
}

// For the startup log. libaio ignores async_direct.
const char * direct_read_path(bool async_direct, posix_io::Strategy strategy)
{
    if (!async_direct)
    {
        return "inline";
    }
    return strategy == posix_io::Strategy::LibaioDirect ? "inline (libaio)" : "via io-wq (block device)";
}

} // namespace

size_t staging_bytesize(size_t chunk_bytesize, size_t block, bool direct)
{
    if (!direct)
    {
        return chunk_bytesize;
    }

    // The worst case is the largest head a chunk can have, and then the end rounded up to a block.
    //
    // In two steps on purpose. Folded into one expression the round-up reads as a ceiling over the
    // whole sum, and two independent readers took it for chunk + 2 * block. It is chunk + block for
    // every chunk size that is a block multiple, which the 8 MiB default is for every block we use.
    const size_t worst = chunk_bytesize + block - 1;

    return ((worst + block - 1) / block) * block;
}

bool reads_through_staging(const common::Device & destination)
{
    switch (destination.type)
    {
    case common::DeviceType::Cpu:
        return false;

    case common::DeviceType::Cuda:
        return true;
    }

    // A type the C header publishes and this rule was never taught. The build sets neither -Wall nor
    // -Werror, so nothing warns. Staging is the safe answer: reading into the caller's pointer would
    // send the router to ask congruence of memory the host may not be able to write, and the
    // synchronous reader would then pread into it.
    LOG(ERROR) << "[RunAI Streamer] no staging rule for device type "
               << static_cast<int>(destination.type) << " - reading through a staging buffer";
    return true;
}

AsyncIoWorker::AsyncIoWorker(posix_io::Strategy strategy, size_t block, unsigned node_wide_depth,
                             EngineFactory factory, std::function<void()> on_engine_dead,
                             std::shared_ptr<DeviceWriter> writer, bool register_buffers,
                             bool async_direct) :
    _writer(std::move(writer)),
    _strategy(strategy),
    _block(block != 0 ? block : posix_io::MaxProbeBlock),
    _block_measured(block != 0),
    _node_wide_depth(node_wide_depth),
    _register_buffers(register_buffers),
    _async_direct(async_direct),
    _factory(std::move(factory)),
    _on_engine_dead(std::move(on_engine_dead))
{
    ASSERT(posix_io::is_async(strategy))
        << strategy << " is served by the synchronous pool, not by an engine";
}

AsyncIoWorker::~AsyncIoWorker()
{
    // Every issued copy reports exactly once, so this cannot hang. It MUST happen before anything
    // else here: the completion lambda holds `this`, and the StreamWaiter's thread is still running.
    drain_copies(true);

    // The pool drains before joining, so this should find nothing. Closing anyway: a descriptor leaked
    // per workload would exhaust the process over a long-lived streamer, and this is the only owner.
    for (auto & [id, wl] : _inflight)
    {
        (void)id;
        for (auto & batch_fd : wl.fds)
        {
            if (batch_fd.fd >= 0)
            {
                ::close(batch_fd.fd);
            }
            for (const int extra_fd : batch_fd.extra)
            {
                ::close(extra_fd);
            }
        }
    }
}

std::size_t AsyncIoWorker::capacity(const Workload & first)
{
    // An empty workload carries no config to size anything from. The streamer skips these before
    // dispatch, so this is not a production path - throw and let the base discard it.
    if (first.batches().empty())
    {
        LOG(WARNING) << "Async io worker received an empty workload";
        throw common::Exception(common::ResponseCode::EmptyRequestError);
    }

    // Resolved HERE, not at construction: depth is divided by RUNAI_STREAMER_PROCESS_GROUP_SIZE, and
    // the window size the base wants IS the engine's depth. One moment, one place.
    _settings.emplace(*first.batches().front().config, _node_wide_depth);

    posix_io::AsyncIoConfig config;
    config.depth = _settings->depth();
    config.chunk_bytesize = _settings->chunk_bytesize();

    config.direct_block = _block;
    config.register_buffers = _register_buffers;
    config.async_direct = _async_direct;

    _engine = _factory(_strategy, config);
    if (_engine == nullptr)
    {
        // Permanent, not transient: a blocked io_uring stays blocked. Reaching this means the
        // dispatcher created an async pool for a host that cannot serve one, which is a bug in
        // strategy resolution.
        //
        // FsAsyncEngineError, not UnknownError. It IS very likely our bug, but the outcome the caller
        // needs is the same as for an engine that dies later: this mount is not read asynchronously,
        // everything else is unaffected, and the files are still readable by the synchronous pool.
        // UnknownError would tell the caller to abort everything and restart the streamer instead.
        LOG(ERROR) << "No engine for " << _strategy << " - this host cannot serve the strategy it was"
                   << " dispatched for. This mount is read by the synchronous reader from here on";

        engine_is_dead(common::ResponseCode::FsAsyncEngineError);
        throw common::Exception(common::ResponseCode::FsAsyncEngineError);
    }

    // The number every congruence test and every direct pass on this mount will use. Reported because
    // it is measured rather than fixed, so it can differ between mounts in one process and between
    // hosts - and because when direct reads quietly stop happening, a block larger than the caller's
    // padding is the first thing to check.
    if (posix_io::is_direct(_strategy))
    {
        LOG(INFO) << "Direct-I/O block for this mount: " << _block << " bytes"
                  << (_block_measured ? " (measured)"
                                      : " (provisional - no file could be probed yet; a later"
                                        " submission that can measure will replace it)");
    }

    // Beside the engine, because both are sized by the same number. The client allocates nothing
    // until a device workload actually asks for a buffer, so a host-only mount pays 160 bytes for it.
    //
    // ONE BUFFER PER CHUNK: a read is one buffer and one copy, with nothing to split or join. The
    // slab stays small and independent of the window - see DeviceWriterClient::Buffers for why a slab
    // covering the window would stall the first read.
    //
    // Sized for today's block, which can only shrink later because adoption refuses a larger one - so
    // the room a direct read needs at each end stays enough.
    DeviceWriterClient::Buffers buffers;
    buffers.buffer_bytesize = staging_bytesize(_settings->chunk_bytesize(), _block,
                                               posix_io::is_direct(_strategy));
    buffers.slab_bytesize = std::max(buffers.buffer_bytesize, device_slab_bytesize());

    // A direct read needs its BUFFER aligned to the block as well as its offset and length. Pinned
    // memory is page aligned, which is not enough for a mount whose block is larger than a page.
    buffers.alignment = posix_io::is_direct(_strategy) ? _block : 1;

    // NOT the window. The window says how many reads may be in flight; the pool must also cover the
    // chunks whose read has landed and whose copy has not, or a copy would cost a read its slot. The
    // two were one number, which meant the only way to give the copy stage room was to read harder -
    // and reading harder is measurably worse past a shallow depth.
    //
    // Zero is a meaningful setting here - the pool is then exactly the window, which is what this
    // worker did before - so the floor is 0 rather than getenv_positive's usual 1.
    _copy_depth = utils::getenv_positive<unsigned>("RUNAI_STREAMER_INTERNAL_DEVICE_COPY_DEPTH",
                                                   DefaultCopyDepth, 0u);

    _device_out = std::make_unique<DeviceWriterClient>(_writer, buffers, _engine->depth() + _copy_depth);

    LOG(INFO) << "Async io worker ready: " << _strategy << ", " << *_settings << ", direct reads "
              << direct_read_path(_async_direct, _strategy);

    // Harvest into a buffer sized once - nothing is allocated while completing.
    _completions.resize(_engine->depth());

    // One block-sized buffer per in-flight read, so a bounced pass can always get one and there is no
    // limit to enforce. At depth 512 and a 4096-byte block that is 2 MB. Only a direct strategy ever
    // bounces, so a buffered engine builds none.
    if (posix_io::is_direct(_strategy))
    {
        try
        {
            _scratch = std::make_unique<posix_io::ScratchPool>(
                _engine->depth(), _block);
        }
        catch (const common::Exception &)
        {
            // The engine came up but its scratch did not - an allocation this size failing is a
            // resource condition, not a bug of ours.
            //
            // Answered like an engine that could not be built at all, because that is what it is to
            // everyone outside: this mount is not read asynchronously, and the synchronous pool serves
            // it instead. Without this the throw would reach discard(), which reports _engine_error -
            // still UnknownError here, since the engine itself was fine.
            LOG(ERROR) << "No scratch pool for " << _strategy << " at depth " << _engine->depth()
                       << " and a block of " << _block << " bytes. This mount is read by the"
                       << " synchronous reader from here on";

            engine_is_dead(common::ResponseCode::FsAsyncEngineError);
            throw common::Exception(common::ResponseCode::FsAsyncEngineError);
        }
    }

    return _engine->depth();
}

void AsyncIoWorker::discard(Workload && workload)
{
    // The window never came up, so no chunk of this will ever be read. Its responses are already owed,
    // so finalize it here - dropping it hangs the consumer forever.
    //
    // An empty workload has no batches to report to, and it is why capacity() threw in the first
    // place, so it is reported as such rather than as an engine failure.
    const auto code = workload.batches().empty() ? common::ResponseCode::EmptyRequestError : _engine_error;

    Inflight wl;
    wl.workload = std::move(workload);
    report_workload(wl, code);
}

void AsyncIoWorker::enqueue(Workload && workload)
{
    // Nothing new is read through a dead engine - see abort_all.
    //
    // Reported rather than dropped: these responses are owed whatever state the engine is in, and
    // dropping them hangs the consumer. Reported HERE rather than through discard(), because the base
    // only calls discard() when the window failed to come up, and this window came up long ago.
    if (_engine_dead)
    {
        Inflight wl;
        wl.workload = std::move(workload);
        report_workload(wl, _engine_error);
        return;
    }

    // Adopt a measurement this worker did not have when its engine was built.
    //
    // The first submission may have been unable to probe the mount - every path missing or unreadable
    // - leaving _block provisional. A later submission that could measure carries the answer here.
    // Without this a long-lived streamer would keep the provisional block for the life of the
    // process: wrong for checkpoint restore, and merely invisible for a single model load.
    //
    // A block the scratch pool cannot serve is REFUSED, not adopted.
    //
    // The pool is sized and aligned once, in capacity(), to the block in force when the engine was
    // built. A bounced pass reads a whole block into one of its buffers, so adopting a larger block
    // would have the kernel write past the end of one - and the buffers would no longer be aligned to
    // it either, since the base was aligned to the old block.
    //
    // This used to be argued away: the provisional value is the ladder's top rung, so a measurement
    // could only shrink. That covers the ladder and not statx, which reports whatever the filesystem
    // says and is bounded by nothing here. Today no filesystem reports more than 64 KiB, which is
    // equal to the provisional value rather than below it - no margin at all.
    //
    // Keeping the smaller block is safe. Direct reads on a mount that needs more fail with EINVAL, and
    // demote_to_buffered re-stages them buffered.
    if (!_block_measured && workload.direct_block != 0)
    {
        if (_scratch != nullptr && workload.direct_block > _scratch->block())
        {
            // Once. _block_measured stays false, so this branch is re-entered on every submission and
            // a later one reporting a block this engine CAN serve is still adopted.
            if (!_block_too_large_reported)
            {
                _block_too_large_reported = true;

                LOG(WARNING) << "This mount reports a direct-I/O block of " << workload.direct_block
                             << ", larger than the " << _scratch->block() << " this engine was built"
                             << " for. Keeping the smaller one. The first direct read here will be"
                             << " refused with EINVAL and this engine then reads buffered - still"
                             << " asynchronous, but without O_DIRECT";
            }
        }
        else
        {
            LOG(INFO) << "Adopting a measured direct-I/O block of " << workload.direct_block
                      << " for this mount, replacing the provisional " << _block;

            _block = workload.direct_block;
            _block_measured = true;
        }
    }

    const auto workload_id = _next_workload_id++;

    auto [it, inserted] = _inflight.emplace(workload_id, Inflight{});
    ASSERT(inserted) << "duplicate workload id " << workload_id;

    Inflight & wl = it->second;
    wl.workload = std::move(workload);
    wl.fds.resize(wl.workload.batches().size());   // nothing is opened yet
    _primaries_reserved += wl.fds.size();

    size_t queued_chunks = 0;

    // Zero-sized ranges are answered here, before anything is queued: they appear in no chunk, so
    // nothing would ever complete for them.
    for (unsigned batch_index = 0; batch_index < wl.workload.batches().size(); ++batch_index)
    {
        auto & batch = wl.workload.batches()[batch_index];

        // Zero-size tasks appear in no chunk, so nothing will ever complete for them - but a
        // zero-sized range owes a response like any other.
        //
        // The answer depends on whether the FILE can be opened, so the file is checked first. The
        // synchronous reader opens the file for every batch before it looks at any range size, so a
        // zero-sized range in a missing file fails with the file. Both readers must agree: which one
        // served a request is meant to be invisible to the caller.
        //
        // Answering Success without looking was wrong in two ways. A batch whose ranges are ALL
        // zero-sized never opened the file at all, so a missing file reported success. A mixed batch
        // answered its zero-sized ranges Success and its other ranges FileAccessError, for one file.
        const bool has_zero_sized = std::any_of(
            batch.tasks.begin(), batch.tasks.end(),
            [](const auto & task) { return task.info.bytesize == 0; });

        if (has_zero_sized)
        {
            // Only when there IS a zero-sized range, so the usual path keeps its lazy open.
            //
            // Opened and closed rather than kept: fd_for() opens this file later and decides then
            // whether it can use O_DIRECT, which needs a chunk's offset and destination. Keeping this
            // buffered fd would take that decision away from every batch that has a zero-sized range.
            const auto code = probe_open(batch.path);

            if (code == common::ResponseCode::Success)
            {
                for (const auto & task : batch.tasks)
                {
                    if (task.info.bytesize == 0)
                    {
                        common::backend_api::Response resp(common::ResponseCode::Success);
                        batch.handle_response(resp, &task);
                    }
                }
            }
            else
            {
                // Recorded against the FILE, not answered here - the same way every other failure on
                // this path is handled (see complete_chunk). report_workload applies it to every task
                // of this file that is still unanswered when the workload finalizes.
                //
                // Not through handle_response: that THROWS on a non-Success code, because it is the
                // object-storage abort path. Answering an error through it would throw out of
                // enqueue, the workload would never finalize, and the caller would wait for a
                // response that can no longer come.
                wl.error_by_file_index.emplace(batch.file_index, code);
            }
        }

        for (const auto & chunk : batch.chunks)
        {
            const auto id = _chunks.add(chunk, workload_id, batch_index);
            const QueuedChunk queued{ id, chunk.offset, chunk.bytesize, chunk.buffer };
            if (wl.workload.file_depth > 0)
            {
                hold_back(batch.path, wl.workload.file_depth, wl.workload.file_depth_strict, queued);
            }
            else
            {
                _queue->enqueue(queued, 1);   // cost 1
            }
            ++queued_chunks;
            ++wl.fds[batch_index].pending_chunks;
        }
    }

    wl.remaining_chunks = queued_chunks;

    // Now rather than on the next pump, so the base sees chunks to submit for this workload.
    fill_from_backlog();

    // Nothing to read: every task was zero-sized and has already been answered.
    if (wl.remaining_chunks == 0)
    {
        finalize(it, common::ResponseCode::Success);
    }
}

bool AsyncIoWorker::wants_direct(size_t file_offset, const char * buffer, bool staged) const
{
    if (!posix_io::is_direct(_strategy))
    {
        return false;
    }

    // This mount already refused an aligned direct read. Opening direct again would cost one failed
    // read per file to learn the same thing - see the EINVAL branch in the completion loop.
    if (_direct_refused)
    {
        return false;
    }

    // A STAGED chunk reads into a buffer this library allocated, so the read can be placed to suit
    // the file: start at the block below the offset and keep the bytes that come back in front. The
    // question below is about a destination we may not move, and this is not one.
    if (staged)
    {
        return true;
    }

    // Congruence, not alignment. A caller can align its buffer and still be out of step with the file,
    // because the file offset is fixed by the file's own layout. When that happens no part of the
    // region can be read directly, so O_DIRECT would copy every byte on this one thread. Buffered I/O
    // copies too, and the kernel does it, and adds readahead - so buffered wins.
    const auto block = _block;

    if (!posix_io::is_congruent(file_offset, buffer, block))
    {
        LOG(DEBUG) << "Reading buffered: offset " << file_offset << " and destination are not"
                   << " congruent for block " << block << ", so no part of this file could be read"
                   << " directly";
        return false;
    }

    return true;
}

bool AsyncIoWorker::plan_direct_pass(const Chunk & pending, size_t block, bool staged, DirectPass & out)
{
    const size_t head = pending.offset % block;

    if (staged)
    {
        // The destination is ours, so there is nothing to bounce. Read the whole aligned range that
        // covers what is owed, straight into the buffer: down to the block below the cursor and up to
        // the block above the last byte. Both ends are legal by construction - the staging buffer is
        // block aligned and `pending.buffer - head` is `head` bytes before a destination that is
        // itself `head` past an aligned base.
        //
        // The extra bytes at each end are read and ignored. staging_bytesize() reserves room for them
        // and the copy to the device starts past the ones in front.
        out.offset = pending.offset - head;
        out.bytesize = ((head + pending.bytesize + block - 1) / block) * block;
        out.buffer = pending.buffer - head;
        out.scratch = nullptr;

        // No scratch, but the same translation: what the kernel reports covers the head as well, and
        // only `wanted` of it belongs to this chunk.
        out.skip = head;
        out.wanted = pending.bytesize;
        return true;
    }

    if (head != 0)
    {
        // The cursor is inside a block. Read that whole block into scratch and copy out the part that
        // was asked for - which may be the whole rest of the block, or less if the chunk ends inside
        // it.
        char * scratch = _scratch == nullptr ? nullptr : _scratch->take();
        if (scratch == nullptr)
        {
            return false;
        }

        out.offset = pending.offset - head;
        out.bytesize = block;
        out.buffer = scratch;
        out.scratch = scratch;
        out.skip = head;
        out.wanted = std::min(block - head, pending.bytesize);
        return true;
    }

    if (pending.bytesize >= block)
    {
        // On a boundary with at least a block to read: whole blocks, straight into the destination.
        // This is the case that costs nothing, and it is every chunk in the middle of a region.
        out.offset = pending.offset;
        out.bytesize = pending.bytesize - (pending.bytesize % block);
        out.buffer = pending.buffer;
        return true;
    }

    // On a boundary with less than a block left: the tail. One block into scratch, keep what is owed.
    char * scratch = _scratch == nullptr ? nullptr : _scratch->take();
    if (scratch == nullptr)
    {
        return false;
    }

    out.offset = pending.offset;
    out.bytesize = block;
    out.buffer = scratch;
    out.scratch = scratch;
    out.skip = 0;
    out.wanted = pending.bytesize;
    return true;
}

size_t AsyncIoWorker::bounced_bytes() const
{
    return _bounced_bytes.load(std::memory_order_relaxed);
}

AsyncIoCounters AsyncIoWorker::counters() const
{
    AsyncIoCounters counters;
    counters.bytes_read = _bytes_read.load(std::memory_order_relaxed);
    counters.bounced_bytes = _bounced_bytes.load(std::memory_order_relaxed);
    counters.short_read_restages = _short_read_restages.load(std::memory_order_relaxed);
    counters.transient_retries = _transient_retries.load(std::memory_order_relaxed);
    counters.achieved_depth = _achieved_depth.load(std::memory_order_relaxed);
    counters.inflight_nanos = _inflight_nanos.load(std::memory_order_relaxed);
    counters.observed_nanos = _observed_nanos.load(std::memory_order_relaxed);
    return counters;
}

size_t AsyncIoWorker::bytes_read() const
{
    return _bytes_read.load(std::memory_order_relaxed);
}

size_t AsyncIoWorker::extra_fd_budget(uint64_t soft_limit, size_t primaries, size_t extras_open)
{
    const uint64_t quota = soft_limit / 4;
    const uint64_t used = static_cast<uint64_t>(primaries) + extras_open;
    return quota > used ? static_cast<size_t>(std::min<uint64_t>(quota - used, SIZE_MAX)) : 0;
}

void AsyncIoWorker::close_extras(BatchFd & batch_fd)
{
    for (const int extra_fd : batch_fd.extra)
    {
        ::close(extra_fd);
    }

    ASSERT(_extra_fds_open >= batch_fd.extra.size()) << "closing optional descriptors never counted";
    _extra_fds_open -= batch_fd.extra.size();
    batch_fd.extra.clear();
    batch_fd.next = 0;
}

posix_io::FileRef AsyncIoWorker::file_of(const InflightChunk & entry) const
{
    // The file this request was staged against, rebuilt from what the worker already recorded. The
    // engine cannot supply it: a completion carries only the id.
    //
    // An unknown workload gives an empty FileRef. That happens when the workload was finalized while
    // this read was still out, and the result is only a slightly worse log line - the mapping falls
    // back to what a buffered fd would give.
    const auto wlit = _inflight.find(entry.workload_id);
    if (wlit == _inflight.end() || entry.batch_index >= wlit->second.fds.size())
    {
        return posix_io::FileRef{};
    }

    const auto & batch_fd = wlit->second.fds[entry.batch_index];
    return posix_io::FileRef{ batch_fd.fd, batch_fd.direct };
}

size_t AsyncIoWorker::land_bounced_pass(posix_io::RequestId id, size_t bytes_transferred)
{
    auto * entry = _chunks.find_mutable(id);
    ASSERT(entry != nullptr) << "landing a bounced pass for an unknown request " << id;

    if (entry->scratch == nullptr && entry->scratch_skip == 0 && entry->scratch_wanted == 0)
    {
        return bytes_transferred;   // read exactly as asked; the bytes are already where they belong
    }

    // What the kernel gave us minus the part we did not ask for. A short read can land inside the
    // skipped head, in which case nothing wanted arrived at all.
    //
    // A rounded read into a staging buffer has a skip and NO scratch: its bytes already landed where
    // they belong, `head` further along, so only the count has to be translated.
    const size_t useful = bytes_transferred <= entry->scratch_skip
                        ? 0
                        : std::min(entry->scratch_wanted, bytes_transferred - entry->scratch_skip);

    if (useful > 0 && entry->scratch != nullptr)
    {
        // pending() gives the destination for the cursor, which is where these bytes belong.
        const auto pending = _chunks.pending(id);
        std::memcpy(pending.buffer, entry->scratch + entry->scratch_skip, useful);

        // Counted where the copy happens, so the number is the bytes actually moved rather than an
        // estimate from the request sizes. A pass reads a whole block but copies only what was asked
        // for.
        _bounced_bytes.fetch_add(useful, std::memory_order_relaxed);
    }

    if (char * scratch = _chunks.clear_bounce(id))
    {
        _scratch->give(scratch);
    }

    return useful;
}

common::ResponseCode AsyncIoWorker::probe_open(const std::string & path)
{
    // Buffered, always. The question here is only whether the file can be opened, and O_DIRECT would
    // add a second reason to fail that has nothing to do with the file existing - some mounts refuse
    // it outright.
    const int fd = utils::Fd::open_for_read(path);
    if (fd < 0)
    {
        LOG(ERROR) << "Failed to open " << path << " : " << std::strerror(errno);
        return common::ResponseCode::FileAccessError;   // this file's failure, not the storage's
    }

    // The type check is inside open_for_read, so it has already run - which is what makes a path answer
    // the same way whether or not its ranges have bytes in them. Without it a directory would be
    // Success for a zero-sized range and FileAccessError for every other range of the same path.
    ::close(fd);
    return common::ResponseCode::Success;
}

void AsyncIoWorker::engine_is_dead(common::ResponseCode code)
{
    if (_engine_dead)
    {
        return;   // the first reason is the real one; later ones are consequences
    }

    _engine_dead = true;
    _engine_error = code;

    // Told AFTER the flag is set, so nothing can route a new workload here in between. The listener
    // only records the mount; it does not touch this worker.
    //
    // Two callers, deliberately sharing this: an engine that could never be built and one that failed
    // later are the same thing to everyone outside - this mount is no longer read asynchronously.
    if (_on_engine_dead)
    {
        _on_engine_dead();
    }
}

common::ResponseCode AsyncIoWorker::demote_to_buffered(const InflightChunk & entry)
{
    const auto wlit = _inflight.find(entry.workload_id);
    if (wlit == _inflight.end() || entry.batch_index >= wlit->second.fds.size())
    {
        // The workload was finalized while this read was out, so there is nothing left to re-stage
        // against, and nothing left to report to either. UnknownError, as before: this says our own
        // bookkeeping and the engine disagree about what is outstanding.
        return common::ResponseCode::UnknownError;
    }

    BatchFd & batch_fd = wlit->second.fds[entry.batch_index];
    const auto & path = wlit->second.workload.batches()[entry.batch_index].path;

    const int fd = utils::Fd::open_for_read(path);
    if (fd < 0)
    {
        // THIS FILE's failure, not ours.
        //
        // It is a surprise - the direct fd worked well enough to be refused for alignment - but every
        // way it happens belongs to the environment: the file was unlinked or renamed since, the
        // process or the node ran out of descriptors, NFS went stale, or the permissions changed.
        //
        // Reporting the original EINVAL instead would map it as a direct-fd alignment failure, which
        // is_internal_error calls ours, and that becomes UnknownError - a code that aborts the whole
        // submission and tells the operator to file a bug against the streamer. For a file that was
        // deleted while we read it.
        LOG(ERROR) << "Cannot reopen " << path << " buffered after a direct read was refused: "
                   << std::strerror(errno);
        return common::ResponseCode::FileAccessError;
    }

    // The old descriptor number is reused, not closed.
    //
    // Some requests of this batch may already be staged. stage() writes the fd number into the
    // submission entry. The kernel reads that number later, when the entry is submitted. So a request
    // staged a moment ago still points at this descriptor.
    //
    // That happens in this very loop. An earlier completion can re-stage its chunk, after a short read
    // or after its own demotion. Those entries wait for the next flush().
    //
    // Closing here would break them. The next flush would fail with EBADF.
    //
    // Leaving the old descriptor open is not enough either. Those requests would run direct again, on
    // a mount that just refused a direct read. Their EINVAL would arrive after batch_fd.direct is
    // false. The code below only re-stages a read that failed on a DIRECT file, so it would skip them.
    // The error would map to FileAccessError and the file would fail.
    //
    // dup2 solves both. It points this number at the buffered open, in one step. Already staged
    // requests then run buffered and land.
    //
    // Their shape is still the direct one - block aligned, and possibly bounced through scratch. A
    // buffered read of that shape is harmless, and land_bounced_pass copies the wanted part out.
    if (batch_fd.fd >= 0)
    {
        if (::dup2(fd, batch_fd.fd) < 0)
        {
            // Nothing has changed yet, so the batch still has its working direct descriptor. Report
            // the original error rather than leaving the batch in a state neither branch describes.
            LOG(ERROR) << "Cannot replace the direct descriptor for " << path << " with a buffered"
                       << " one: " << std::strerror(errno);
            ::close(fd);
            return common::ResponseCode::FileAccessError;
        }

        // batch_fd.fd now refers to the buffered open, so this one is a duplicate.
        ::close(fd);
    }
    else
    {
        batch_fd.fd = fd;
    }

    // The extra descriptors go buffered the same way and for the same reason: requests staged on
    // their numbers must run buffered too. Pointed at the one buffered open, which they may share.
    for (const int extra_fd : batch_fd.extra)
    {
        // Retried on EINTR: the primary is already buffered, so giving up on a signal would fail a
        // file that is still readable.
        int replaced;
        do
        {
            replaced = ::dup2(batch_fd.fd, extra_fd);
        } while (replaced < 0 && errno == EINTR);

        if (replaced < 0)
        {
            // A direct descriptor would remain under a batch about to be marked buffered, which no
            // completion mapping describes. Failing the file is the honest answer.
            LOG(ERROR) << "Cannot replace a direct descriptor for " << path << " with a buffered"
                       << " one: " << std::strerror(errno);
            return common::ResponseCode::FileAccessError;
        }
    }

    batch_fd.direct = false;

    // Remembered for the whole mount, not just this file - see _direct_refused. One engine per mount
    // means this worker serves exactly one, so the next file skips the direct open entirely.
    if (!_direct_refused)
    {
        _direct_refused = true;

        LOG(WARNING) << "Direct reads refused with EINVAL on " << path << " at block "
                     << _block << ". This mount needs a larger"
                     << " alignment than we assume, so this engine now reads buffered - still"
                     << " asynchronous, but without O_DIRECT";
    }

    return common::ResponseCode::Success;
}

int AsyncIoWorker::fd_for(Inflight & wl, unsigned batch_index, size_t file_offset, const char * buffer,
                          bool staged, common::ResponseCode & out_error)
{
    BatchFd & entry = wl.fds[batch_index];

    if (entry.error != common::ResponseCode::Success)
    {
        out_error = entry.error;   // already failed to open; do not try again per chunk
        return -1;
    }

    if (entry.fd >= 0)
    {
        if (entry.extra.empty())
        {
            return entry.fd;
        }

        // Dealt in turn, so reads in flight at once spread over every descriptor of the file.
        const unsigned slot = entry.next++ % (entry.extra.size() + 1);
        return slot == 0 ? entry.fd : entry.extra[slot - 1];
    }

    const auto & path = wl.workload.batches()[batch_index].path;

    if (wants_direct(file_offset, buffer, staged))
    {
        entry.fd = utils::Fd::open_for_read(path, O_DIRECT);
        if (entry.fd >= 0)
        {
            entry.direct = true;

            // Opened together with the first. All of it is optional: a failed open, a different
            // file, or no budget left only means fewer descriptors to share the reads, never a
            // wrong read or a failed one, so each of those stops here.
            const size_t wanted = wl.workload.direct_fds > 1 ? wl.workload.direct_fds - 1 : 0;
            size_t allowed = 0;
            if (wanted > 0)
            {
                struct rlimit limit{};
                const uint64_t soft = ::getrlimit(RLIMIT_NOFILE, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY
                                    ? static_cast<uint64_t>(limit.rlim_cur) : UINT64_MAX;
                allowed = std::min(wanted, extra_fd_budget(soft, _primaries_reserved, _extra_fds_open));
            }

            struct stat primary{};
            if (allowed > 0 && ::fstat(entry.fd, &primary) != 0)
            {
                allowed = 0;
            }

            // Room first, so a descriptor is never open without a place that will close it.
            entry.extra.reserve(allowed);
            for (size_t i = 0; i < allowed; ++i)
            {
                const int extra_fd = utils::Fd::open_for_read(path, O_DIRECT);
                if (extra_fd < 0)
                {
                    LOG(DEBUG) << "Reading " << path << " through " << i + 1 << " direct descriptors, not "
                               << wanted + 1 << ": " << std::strerror(errno);
                    break;
                }

                // The same file, or reads dealt to it would mix bytes of two files: the path can
                // be replaced between two opens.
                struct stat other{};
                if (::fstat(extra_fd, &other) != 0 || other.st_dev != primary.st_dev || other.st_ino != primary.st_ino)
                {
                    LOG(WARNING) << path << " changed while it was being opened; reading it through "
                                 << i + 1 << " descriptors";
                    ::close(extra_fd);
                    break;
                }

                entry.extra.push_back(extra_fd);   // reserved above, so this cannot throw
                ++_extra_fds_open;
            }

            // This read takes `fd`, so the turn starts at the first extra one.
            entry.next = 1;
            return entry.fd;
        }

        // The mount refused it. Some filesystems have no O_DIRECT at all, and tmpfs accepts the open
        // and fails later. Falling back for THIS FILE only: another file on another mount is
        // unaffected, which is the whole reason the mode is per file rather than per engine.
        LOG(WARNING) << "Cannot open " << path << " with O_DIRECT (" << std::strerror(errno)
                     << "); reading it buffered";
    }

    entry.fd = utils::Fd::open_for_read(path);
    if (entry.fd < 0)
    {
        LOG(ERROR) << "Failed to open " << path << " : " << std::strerror(errno);
        entry.error = common::ResponseCode::FileAccessError;   // this file's failure, not the storage's
        out_error = entry.error;
        return -1;
    }

    entry.direct = false;

    return entry.fd;
}

void AsyncIoWorker::stage_pending(posix_io::RequestId id)
{
    const auto * entry = _chunks.find(id);
    ASSERT(entry != nullptr) << "staging request " << id << " with no in-flight record";

    const auto wlit = _inflight.find(entry->workload_id);
    if (wlit == _inflight.end())
    {
        // Its workload was aborted while this sat in the queue. Nothing left to answer for it; give
        // back the window credit and forget it.
        free_slot(id);
        _chunks.release(id);
        return;
    }

    // A device chunk reads into pinned host memory and is copied afterwards. Done before pending() is
    // read, because pending() answers with the staging buffer once there is one.
    if (!entry->staging.valid())
    {
        const auto & batch = wlit->second.workload.batches()[entry->batch_index];
        if (reads_through_staging(batch.device))
        {
            auto error = common::ResponseCode::Success;
            switch (stage_into_device_buffer(id, batch, error))
            {
            case Staged::Yes:
                break;

            case Staged::NoBuffer:
                // Keeps its window slot, so the base admits nothing in its place. resume_waiting()
                // gives it another chance on every turn the worker takes.
                _waiting.push_back(id);
                return;

            case Staged::Failed:
                complete_chunk(id, error);
                return;
            }
        }
    }

    // pending(), not the chunk's own extent: after a short read this is the remainder, resumed where
    // the last pass stopped. On the first pass they are the same.
    //
    // Read BEFORE the open, because the open needs it: whether a direct read is possible depends on
    // this chunk's offset and destination, and the file is opened lazily on the first chunk exactly so
    // that the answer is available in time.
    const bool staged = entry->staging.valid();

    // Named rather than reused below: the skip is set between here and there, and pending() answers
    // differently once it is.
    const auto before_open = _chunks.pending(id);

    auto error = common::ResponseCode::Success;
    const int fd = fd_for(wlit->second, entry->batch_index,
                          before_open.offset, before_open.buffer, staged, error);
    if (fd < 0)
    {
        complete_chunk(id, error);
        return;
    }

    // What the file WAS opened as, not what the strategy wanted. A direct open can fall back per file.
    const bool direct = wlit->second.fds[entry->batch_index].direct;
    const posix_io::FileRef file{ fd, direct };

    // Where this chunk sits inside its staging buffer, now that the open has decided. Before pending()
    // below, because pending() places the destination using it.
    //
    // ONLY WHILE NOTHING HAS LANDED. _block can change between two passes of one chunk - a later
    // submission may adopt a measured block while this one is still in flight - and moving the skip
    // then would strand the bytes already in the buffer, to be copied from the wrong place with no
    // error anywhere. Keeping the first skip costs nothing: every block we see is a power of two, so
    // a smaller one divides the skip and the address stays aligned, and rounding to it can only
    // shrink the extent. A block that did NOT divide it would fail with EINVAL and demote to
    // buffered, which still lands the bytes where the skip says.
    if (direct && staged && entry->cursor == entry->chunk.offset)
    {
        _chunks.set_staging_skip(id, entry->chunk.offset % _block);
    }

    const auto pending = _chunks.pending(id);

    // A buffered read is issued exactly as asked. A direct one is cut to what the kernel will accept:
    // into a caller's destination that means bouncing the ragged ends through scratch, and into a
    // staging buffer it means rounding the read out to whole blocks instead.
    auto pass = DirectPass{ pending.offset, pending.bytesize, pending.buffer, nullptr, 0, 0 };

    if (direct && !plan_direct_pass(pending, _block, staged, pass))
    {
        // No scratch was free. Not expected - there is one per in-flight read - but failing the whole
        // read over it would be worse than reading a little less this pass.
        LOG(WARNING) << "No scratch buffer for a direct read at offset " << pending.offset
                     << "; the pool is sized to the window, so this should not happen";
        complete_chunk(id, common::ResponseCode::UnknownError);
        return;
    }

    // `wanted` is what says this pass asked for more of the file than the chunk owes - a bounced one
    // or a rounded one. A rounded pass at a block boundary has no skip and still over-reads at the
    // tail, so testing the skip would leave its count untranslated.
    if (pass.scratch != nullptr || pass.wanted != 0)
    {
        _chunks.set_bounce(id, pass.scratch, pass.skip, pass.wanted);
    }

    const auto ret = _engine->stage(id, file, pass.offset, pass.bytesize, pass.buffer,
                                    registration_for(entry->staging, pass));
    if (ret != common::ResponseCode::Success)
    {
        // Not staged, so no completion will arrive for it - this worker has to resolve it. Give the
        // scratch back first: nothing else will, and a leaked buffer drains the pool.
        if (char * scratch = _chunks.clear_bounce(id))
        {
            _scratch->give(scratch);
        }

        complete_chunk(id, ret);
    }
}

void AsyncIoWorker::account_inflight()
{
    // Time-weighted, so the answer is "how many reads were outstanding on average" rather than "how
    // many were outstanding at the moments we happened to look".
    //
    // Called on EVERY change to _issued, before the change is applied - each call closes the interval
    // the previous level lasted for. Missing one does not lose a sample, it mis-attributes a duration
    // to the wrong level, which is worse.
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const uint64_t now = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);

    if (_inflight_since != 0)
    {
        const uint64_t elapsed = now - _inflight_since;
        _inflight_nanos.fetch_add(_issued * elapsed, std::memory_order_relaxed);
        _observed_nanos.fetch_add(elapsed, std::memory_order_relaxed);
    }

    _inflight_since = now;
}

void AsyncIoWorker::submit(const QueuedChunk & chunk)
{
    stage_pending(chunk.id);
}

void AsyncIoWorker::drain_batch(std::atomic<bool> & stopped)
{
    if (stopped)
    {
        abort_all(common::ResponseCode::FinishedError);
        return;
    }

    // Copies that landed while this thread was elsewhere. Blocking only when no read is outstanding:
    // there is then nothing else to wait for, and without it the pool would spin on has_deferred_work.
    drain_copies(_issued == 0);

    // EVERY TURN, not only after a copy reports. A buffer also comes back when a copy could not be
    // issued at all and when a read failed - neither queues a completion - so tying this to
    // drain_copies would leave a read parked with a free buffer in the pool and nothing to wake it.
    resume_waiting();

    // Flush first: the previous pump may have left a backlog, and issuing it before waiting is what
    // stops it sitting a whole loop iteration longer than it must.
    unsigned issued = 0;
    bool deferred = false;
    const auto flushed = _engine->flush(issued, deferred);
    if (flushed != common::ResponseCode::Success)
    {
        // COUNTED EVEN THOUGH THE FLUSH FAILED. An engine can issue reads and still report an error,
        // and quiesce() waits on this count - so dropping it lets abort_all report ranges whose
        // destinations the kernel still holds.
        _issued += issued;

        LOG(ERROR) << "Failed to issue staged reads: " << flushed;
        abort_all(flushed);
        return;
    }

    // A DEFERRAL THAT NOTHING CAN CLEAR.
    //
    // Deferring means the kernel took nothing and the staged reads go out next turn. That is safe
    // while something else can still move: a read in flight will complete and free capacity. With
    // nothing in flight there is no such event, so only another flush can change anything - and if
    // the refusal repeats, this turn repeats for ever at full CPU.
    //
    // Counted rather than slept on: a turn is one submit syscall, so the whole budget is spent in
    // milliseconds and the load then fails the way it did before any of this - loudly, naming the
    // mount. Reset by any progress at all, so a burst that lets reads through never reaches it.
    if (deferred && issued == 0 && _issued == 0)
    {
        if (++_stalled_flushes > MaxStalledFlushes)
        {
            // Spent, so the next workload starts with a full budget. The engine is dead and nothing
            // reaches here again today, but a counter left at its ceiling would trip on the first
            // stalled turn if that ever changes.
            _stalled_flushes = 0;

            LOG(ERROR) << "The asynchronous reader for this mount made no progress in "
                       << MaxStalledFlushes << " attempts: every submission was refused and nothing"
                       << " is in flight to free it";
            abort_all(common::ResponseCode::FsAsyncEngineError);
            return;
        }
    }
    else
    {
        _stalled_flushes = 0;
    }
    account_inflight();
    _issued += issued;

    // The high-water mark, recorded where the count RISES - the only place it can grow. _issued
    // itself is a live count that falls again, so by the time anyone asks the peak has gone.
    if (_issued > _achieved_depth.load(std::memory_order_relaxed))
    {
        _achieved_depth.store(static_cast<unsigned>(_issued), std::memory_order_relaxed);
    }

    // Block only when the window is FULL, not merely when something is in flight.
    //
    // Two conditions, and they answer different questions. Nothing issued means there is nothing to
    // wait for at all: staged is not issued, so waiting then parks on an empty ring for a completion
    // that cannot arrive. A window that is not yet full means there IS something to wait for, but
    // waiting is still the wrong move - the queue has work and capacity for it, so the thread should
    // go back and submit rather than stop here.
    //
    // Blocking whenever anything was in flight cost exactly that: with a depth of 64 and five reads
    // outstanding, the thread stopped instead of filling the other fifty-nine. It shows up on every
    // workload's ramp-up, and on the drain between requests.
    //
    // This is what fio does on the same engine and one thread: it waits only once in-flight reaches
    // the target depth, and otherwise loops back to staging. It reaches 17 GB/s on a mount where we
    // reached 11.7.
    //
    // Non-blocking still HARVESTS whatever is ready - it just does not sleep - so nothing is delayed
    // by taking this path.
    const bool window_full = _engine != nullptr && _issued >= _engine->depth();

    // ALSO block when there is nothing left to stage, which is not the same condition.
    //
    // drain_batch is reached two ways. From execute() the queue still holds chunks, and a window
    // with room means go back and submit rather than sleep - that is what the paragraphs above
    // argue, and it is right. From ThreadPool's drain() the queue is EMPTY: the reads already
    // issued are all that is left, so 0 < _issued < depth takes the non-blocking path and this
    // thread then spins - try_pop, an empty resume_waiting, a flush that returns at once, a scan
    // of an empty completion ring - at a full core until those reads land.
    //
    // That is every workload's tail, and the gap between the ring's submissions. It costs no
    // throughput, since the spin does reap the moment a completion arrives, but on a node running
    // one process per GPU it is one busy core per process for nothing.
    //
    // Reads the engine still holds STAGED are not a reason to skip this, although they leave both
    // of these empty. A flush that left some staged was refused by the kernel, and what frees it is
    // reaping - so blocking here waits for the event that lets them go out, while flushing again
    // would ask the question that was just refused. Room in our own window does not answer it.
    const bool nothing_to_stage = _queue == nullptr || (_queue->empty() && _waiting.empty());

    const auto mode = (_issued > 0 && (window_full || nothing_to_stage))
                    ? posix_io::WaitMode::Block : posix_io::WaitMode::NonBlocking;

    unsigned count = 0;
    const auto ret = _engine->wait_for_completions(_completions.data(), _completions.size(), count, mode, WaitTimeoutMs);
    if (ret != common::ResponseCode::Success)
    {
        LOG(ERROR) << "Failed to harvest completions: " << ret;
        abort_all(ret);
        return;
    }

    for (unsigned i = 0; i < count; ++i)
    {
        const auto & completion = _completions[i];

        // Decremented HERE, before any path that might drop this completion. quiesce() waits on
        // _issued reaching zero, so a completion that is dropped without decrementing would leave
        // the count permanently high and hang teardown - the fix producing the very hang it exists
        // to prevent. Every completion counts, whether or not it can be routed.
        ASSERT(_issued > 0) << "more completions than were issued";
        account_inflight();
        --_issued;

        const auto * entry = _chunks.find(completion.id);
        if (entry == nullptr)
        {
            // Ids are never reused, so this cannot be a live request - it is a completion for
            // something already resolved or abandoned. Drop it rather than aborting everything else
            // over a stray event.
            LOG(DEBUG) << "Dropping completion for unknown request " << completion.id;
            continue;
        }

        if (completion.failed())
        {
            // Mapped HERE, not in the engine, because mapping needs the file. EINVAL means our
            // alignment rule broke on a direct fd, and means something else on a buffered one
            // (completion_mapper.h). The engine holds only the id when a completion arrives, so it
            // cannot tell the two apart. This worker can: it opened the file and recorded how.
            const auto file = file_of(*entry);

            // Give the scratch back first, whichever way this goes, or the pool drains one buffer per
            // failed read. A buffered re-stage never bounces, so clearing it is right there too.
            if (char * scratch = _chunks.clear_bounce(completion.id))
            {
                _scratch->give(scratch);
            }

            // A signal reached this read before it moved anything, so the read did not happen and the
            // same one is still right. Re-staged exactly as a short read is: the cursor has not
            // moved, the window credit is still held, and the id is reused.
            if (posix_io::is_transient(completion.res))
            {
                if (_chunks.may_retry_transient(completion.id))
                {
                    if (!_transient_reported)
                    {
                        _transient_reported = true;
                        LOG(WARNING) << "A read was interrupted by a signal (errno " << -completion.res
                                     << ") and is being issued again. This host delivers signals into"
                                     << " our reads; the count is reported with the other counters";
                    }

                    _transient_retries.fetch_add(1, std::memory_order_relaxed);
                    stage_pending(completion.id);
                    continue;
                }

                // Out of attempts, so this one really fails - and falls through to map_completion,
                // which reports the errno it kept receiving rather than a code of our own.
                //
                // ONCE, like the warning above. map_completion already logs a line per failed read,
                // so a line per chunk here would only double it; what this adds is that the failure
                // came after retrying, which is a fact about the host and not about one chunk.
                if (!_exhausted_reported)
                {
                    _exhausted_reported = true;
                    LOG(ERROR) << "A read kept being interrupted (errno " << -completion.res
                               << ") and used all its attempts. Reads that fail from here report the"
                               << " errno they hit; this host is interrupting them faster than they"
                               << " can be re-issued";
                }
            }

            // EINVAL on a DIRECT fd is the kernel refusing our alignment - the mount, or this file,
            // needs a larger block than DirectBlockSize assumes. Nothing was read, so the chunk is
            // untouched and the same bytes can be re-issued buffered.
            //
            // Re-staged rather than failed. This used to become UnknownError, which is the one code
            // that tells a caller to abort the WHOLE submission, so one misaligned range ended a
            // model load. The caller asked for bytes, not for a particular syscall.
            //
            // It is also not necessarily our bug: statx(2) defines both direct-I/O alignments per
            // FILE, so a mount that answered correctly can still be wrong for one file.
            if (file.direct && completion.res == -EINVAL)
            {
                const auto demoted = demote_to_buffered(*entry);
                if (demoted == common::ResponseCode::Success)
                {
                    stage_pending(completion.id);
                    continue;
                }

                // Answered with what the DEMOTION hit, not with the original EINVAL.
                //
                // Mapping the EINVAL here would run it through is_internal_error on a still-direct
                // file, which calls it ours and returns UnknownError - ending the whole submission
                // because one file could not be reopened. demote_to_buffered already knows whether the
                // cause was the file (FileAccessError) or our own bookkeeping (UnknownError).
                complete_chunk(completion.id, demoted);
                continue;
            }

            // Mapped HERE, not in the engine, because mapping needs the file. The engine holds only
            // the id when a completion arrives, so it cannot tell a direct EINVAL from a buffered one
            // (completion_mapper.h). This worker can: it opened the file and recorded how.
            const auto code = posix_io::map_completion(completion.res, file);

            complete_chunk(completion.id, code);
            continue;
        }

        // A bounced pass read a whole block but only part of it was asked for. Converting here, before
        // record(), is what stops the cursor advancing past bytes that never arrived.
        const size_t useful = land_bounced_pass(completion.id, completion.bytes_transferred());
        _bytes_read.fetch_add(useful, std::memory_order_relaxed);

        switch (_chunks.record(completion.id, useful))
        {
        case Progress::Complete:
            complete_chunk(completion.id, common::ResponseCode::Success);
            break;

        case Progress::Eof:
            // Zero further bytes while bytes were still owed: the file is shorter than the caller
            // asked for. Not success, however healthy the read looked.
            complete_chunk(completion.id, common::ResponseCode::EofError);
            break;

        case Progress::Partial:
            // Re-stage the remainder on the same request. The window credit is still held, so this
            // does not go back through the queue - it is the same path submit() takes, resumed.
            //
            // Counted here rather than at the chunk, so it counts PASSES: a chunk answered in three
            // pieces adds two. That is the number that says how much a short read really cost, since
            // each extra pass is another submit and another completion.
            _short_read_restages.fetch_add(1, std::memory_order_relaxed);
            stage_pending(completion.id);
            break;
        }
    }
}

posix_io::Registration AsyncIoWorker::registration_for(const StagingBuffer & staging,
                                                      const DirectPass & pass) const
{
    // Asked here and not left to the engine, so a mount that does not register pays nothing: slab_at()
    // takes the pool's lock, and producing a description only to have it discarded is a lock per read.
    //
    // A bounced pass reads into scratch, not into this buffer, so it has no region to name either.
    if (!_register_buffers || !staging.valid() || pass.scratch != nullptr || _device_out == nullptr)
    {
        return posix_io::Registration();
    }

    const auto slab = _device_out->slab_at(staging.slab);
    if (!slab.valid())
    {
        return posix_io::Registration();
    }

    posix_io::Registration registration;
    registration.base = slab.base;
    registration.bytesize = slab.bytesize;
    registration.id = staging.slab;
    return registration;
}

AsyncIoWorker::Staged AsyncIoWorker::stage_into_device_buffer(posix_io::RequestId id, const Batch & batch,
                                                              common::ResponseCode & error)
{
    StagingBuffer buffer;
    error = _device_out->take(batch.device, buffer);
    if (error != common::ResponseCode::Success)
    {
        LOG(ERROR) << "No staging buffer for " << batch.device << ": " << error;
        return Staged::Failed;
    }

    // Every buffer is out: the window's reads hold theirs, and the copy headroom is spent on chunks
    // waiting for the link. Not an error - the read waits for a copy to retire.
    if (!buffer.valid())
    {
        return Staged::NoBuffer;
    }

    _chunks.set_staging(id, buffer);
    return Staged::Yes;
}

bool AsyncIoWorker::issue_copy(posix_io::RequestId id, const InflightChunk & entry, const Batch & batch)
{
    // chunk.bytesize, not what the last pass moved: every pass landed in this buffer, so the whole
    // extent is here by the time a chunk completes.
    // staging_skip, not chunk.offset % _block. The block can change under a chunk between its read
    // and its copy, and recomputing would then disagree with where the read actually put the bytes.
    const auto code = _device_out->write(
        batch.device, entry.staging, entry.staging_skip, entry.chunk.bytesize, entry.chunk.buffer,
        [this, id](common::ResponseCode ret) { _copies.push(CopyDone{ id, ret }); });

    if (code != common::ResponseCode::Success)
    {
        LOG(ERROR) << "Failed to enqueue a copy to " << batch.device << ": " << code;
        return false;
    }

    ++_copies_issued;
    return true;
}

void AsyncIoWorker::resume_waiting()
{
    // At most one pass over what is waiting now. stage_pending() parks a read again when the pool is
    // still dry, pushing it to the BACK, so a count taken up front is what stops this looping on the
    // same read forever.
    for (size_t remaining = _waiting.size(); remaining > 0; --remaining)
    {
        const auto id = _waiting.front();
        _waiting.pop_front();
        stage_pending(id);
    }
}

bool AsyncIoWorker::drain_copies(bool wait)
{
    bool any = false;
    CopyDone done;

    while (_copies_issued > 0)
    {
        if (!_copies.try_pop(done))
        {
            // Every issued copy reports exactly once, so a blocking wait here cannot hang. Only taken
            // when there is nothing else to wait for - otherwise the engine's own wait does the
            // sleeping and this returns with whatever had already landed.
            if (!wait || !_copies.pop(done))
            {
                break;
            }
        }

        --_copies_issued;
        complete_copy(done.id, done.ret);
        any = true;
    }

    return any;
}

void AsyncIoWorker::complete_copy(posix_io::RequestId id, common::ResponseCode ret)
{
    if (ret != common::ResponseCode::Success)
    {
        LOG(ERROR) << "Copy to device failed: " << ret;
    }

    // Straight to the accounting: the copy is the last step, and the buffer is already back in the
    // pool - the waiter returns it before this is even queued. The window slot went back when the
    // read landed.
    account_chunk(id, ret, false /* slot already freed */);
}

unsigned AsyncIoWorker::staging_buffers() const
{
    return _device_out != nullptr ? _device_out->buffers() : 0;
}

unsigned AsyncIoWorker::waiting_for_a_buffer() const
{
    return static_cast<unsigned>(_waiting.size());
}

bool AsyncIoWorker::has_deferred_work() const
{
    return _copies_issued > 0 || !_waiting.empty() || !_backlog.empty();
}

void AsyncIoWorker::pre_pump()
{
    fill_from_backlog();
}

void AsyncIoWorker::hold_back(const std::string & path, unsigned depth, bool strict, const QueuedChunk & chunk)
{
    // Behind the file's earlier chunks, wherever that file sits in the backlog, so one file's chunks
    // keep their order across workloads.
    for (auto & file : _backlog)
    {
        if (file.path == path)
        {
            file.chunks.push_back(chunk);
            return;
        }
    }

    _backlog.push_back(FileBacklog{ path, depth, strict, { chunk } });
}

void AsyncIoWorker::fill_from_backlog()
{
    if (_queue == nullptr)
    {
        return;
    }

    // Room is what the window can still take. Chunks already moved to the queue count against it,
    // so the backlog never runs ahead of the window and a later file is chosen only when a slot is
    // actually free.
    while (!_backlog.empty() && _queue->inflight() + _queue->pending() < _queue->capacity())
    {
        // The oldest file still under its cap. Few files are ever queued at once, so a scan is cheap.
        auto file = _backlog.begin();
        for (; file != _backlog.end(); ++file)
        {
            if (_file_reads[file->path] < file->depth)
            {
                break;
            }
        }

        if (file == _backlog.end())
        {
            // Every queued file is at its cap. Unless the cap is strict it is a preference, not a
            // limit on the window: the slot goes to the LEAST loaded file, so the overflow is spread
            // too rather than piled on the oldest file. A window left empty cost up to 27% against a
            // server bound by latency (24 of 64 slots used on a 17-shard model).
            auto least = _backlog.end();
            for (auto other = _backlog.begin(); other != _backlog.end(); ++other)
            {
                if (!other->strict && (least == _backlog.end() || _file_reads[other->path] < _file_reads[least->path]))
                {
                    least = other;
                }
            }

            if (least == _backlog.end())
            {
                return;   // every queued file is at a strict cap; a completion will free one
            }
            file = least;
        }

        const auto chunk = file->chunks.front();
        file->chunks.pop_front();

        ++_file_reads[file->path];
        _counted_against.emplace(chunk.id, file->path);
        _queue->enqueue(chunk, 1);   // cost 1

        if (file->chunks.empty())
        {
            _backlog.erase(file);
        }
    }
}

void AsyncIoWorker::free_slot(posix_io::RequestId id)
{
    _queue->complete(1);

    const auto counted = _counted_against.find(id);
    if (counted == _counted_against.end())
    {
        return;   // not read through the backlog
    }

    const auto reads = _file_reads.find(counted->second);
    ASSERT(reads != _file_reads.end() && reads->second > 0)
        << "freeing a slot of " << counted->second << " that holds none";
    if (--reads->second == 0)
    {
        _file_reads.erase(reads);
    }
    _counted_against.erase(counted);
}

void AsyncIoWorker::complete_chunk(posix_io::RequestId id, common::ResponseCode ret)
{
    const auto * entry = _chunks.find(id);
    ASSERT(entry != nullptr) << "completing request " << id << " twice";

    // A DEVICE chunk is not done when its read lands: the bytes are in pinned host memory. Issue the
    // copy and let complete_copy() account it, so the caller is told only once the bytes are there.
    if (ret == common::ResponseCode::Success && entry->staging.valid())
    {
        const auto wlit = _inflight.find(entry->workload_id);
        if (wlit != _inflight.end())
        {
            const auto & batch = wlit->second.workload.batches()[entry->batch_index];
            const bool issued = issue_copy(id, *entry, batch);

            // Ours no longer on either path: a copy that was enqueued comes back through the waiter,
            // and a write() that failed returned the buffer itself.
            _chunks.set_staging(id, StagingBuffer{});

            if (issued)
            {
                // The read is done with its slot: the bytes are in pinned host memory and the window
                // means reads in flight. Holding it until the copy retired cost a read its place,
                // which is the whole reason the pool is no longer sized by the window.
                free_slot(id);
                return;
            }

            ret = common::ResponseCode::DeviceTransferError;
        }
    }

    account_chunk(id, ret);
}

void AsyncIoWorker::account_chunk(posix_io::RequestId id, common::ResponseCode ret, bool free_slot)
{
    const auto * entry = _chunks.find(id);
    ASSERT(entry != nullptr) << "accounting request " << id << " twice";

    // Still ours only when no copy was issued for it - a failed read, or a workload that went away.
    // A buffer lost here would shrink the pool for the life of the worker.
    if (entry->staging.valid())
    {
        _device_out->release(entry->staging);
    }

    const auto workload_id = entry->workload_id;
    const auto batch_index = entry->batch_index;
    const auto chunk = _chunks.release(id);

    // Free the window slot - once per chunk, never on a re-stage, and never twice: a chunk whose copy
    // was issued gave its slot back when the read landed.
    if (free_slot)
    {
        this->free_slot(id);
    }

    const auto wlit = _inflight.find(workload_id);
    if (wlit == _inflight.end())
    {
        return;   // aborted while this was in flight
    }

    Inflight & wl = wlit->second;
    auto & batch = wl.workload.batches()[batch_index];

    // One read carried every task in the span, so they share its outcome.
    for (unsigned i = 0; i < chunk.task_count; ++i)
    {
        const auto & task = batch.tasks[chunk.first_task + i];

        // Zero-sized tasks were answered at enqueue. They can fall inside a span, and answering one
        // twice is harmless (finished_request is idempotent), but skipping is clearer than relying on
        // that.
        if (task.info.bytesize == 0)
        {
            continue;
        }

        if (ret == common::ResponseCode::Success)
        {
            common::backend_api::Response resp(common::ResponseCode::Success);
            batch.handle_response(resp, &task);
        }
        else
        {
            wl.error_by_file_index.emplace(batch.file_index, ret);   // first error per file
        }
    }

    // This batch's last chunk: nothing staged or in flight names its descriptors any more, so the
    // optional ones go now rather than when the workload ends - a workload of many files would
    // otherwise hold every file's extras at once.
    BatchFd & batch_fd = wl.fds[batch_index];
    ASSERT(batch_fd.pending_chunks > 0) << "completing a chunk of a batch with none outstanding";
    if (--batch_fd.pending_chunks == 0)
    {
        close_extras(batch_fd);
    }

    // Once per chunk, after its tasks are answered. Counting chunks rather than tasks keeps this
    // independent of which tasks the span happened to contain.
    ASSERT(wl.remaining_chunks > 0) << "completing a chunk of a workload with none outstanding";
    if (--wl.remaining_chunks == 0)
    {
        finalize(wlit, common::ResponseCode::Success);   // wl is gone after this
    }
}

void AsyncIoWorker::report_workload(Inflight & wl, common::ResponseCode code)
{
    for (auto & batch : wl.workload.batches())
    {
        auto error = code;
        if (error == common::ResponseCode::Success)
        {
            const auto it = wl.error_by_file_index.find(batch.file_index);
            error = (it == wl.error_by_file_index.end()) ? common::ResponseCode::Success : it->second;
        }
        batch.handle_error(error);
    }
}

void AsyncIoWorker::finalize(InflightMap::iterator it, common::ResponseCode code)
{
    report_workload(it->second, code);

    // Cumulative for this worker, not for this workload: workloads overlap in one window, so bytes
    // cannot be attributed to one of them. Streamer::async_counters() sums this across workers, and is
    // engine-scoped for the same reason.
    LOG(DEBUG) << "Async io worker: " << counters();

    // The number that decides whether direct reads are worth having.
    //
    // Expected near zero: a region copies at most one partial block at each end, so about 0.1% of an
    // 8 MiB region. A large share means destinations are no longer congruent with their file offsets,
    // and then EVERY byte is copied - by this one thread - which is slower than reading buffered.
    //
    // There is no error for this. The reads all succeed. Without this line the only symptom is that
    // the model loads slowly, which is not a symptom anyone can act on.
    // Not judged before enough has been read. A region copies at most one partial block at each end,
    // so a SMALL region is legitimately a large share - a 9 KB region with a 4096 block can be half
    // copied while everything is working exactly as designed. Judging that would warn about nothing on
    // any model with many small tensors.
    //
    // 64 MiB is a few regions at the default chunk size, which is enough for the ratio to mean
    // something.
    constexpr size_t EnoughToJudge = 64ul << 20;

    if (!_warned_about_bouncing && _bytes_read >= EnoughToJudge && _bounced_bytes * 100 > _bytes_read)
    {
        _warned_about_bouncing = true;
        LOG(WARNING) << "More than 1% of bytes read are being copied through a scratch buffer ("
                     << _bounced_bytes << " of " << _bytes_read << "). Destinations are probably not"
                     << " congruent with their file offsets, which makes direct reads copy everything."
                     << " Buffered reads would be faster.";
    }

    for (auto & batch_fd : it->second.fds)
    {
        if (batch_fd.fd >= 0)
        {
            ::close(batch_fd.fd);
        }
        close_extras(batch_fd);
    }

    ASSERT(_primaries_reserved >= it->second.fds.size()) << "releasing descriptors never reserved";
    _primaries_reserved -= it->second.fds.size();

    _inflight.erase(it);
}

void AsyncIoWorker::quiesce()
{
    // Wait until the kernel holds none of our destinations.
    //
    // A response promises that nothing will write to that range again. An ISSUED read has its
    // destination inside the kernel, so reporting its range before the completion arrives hands a
    // live write target to whoever gets the buffer next - under the Python ring, the next
    // submission. Reads that were only staged, or still queued, never reached the kernel and need
    // no wait.
    //
    // UNBOUNDED, terminating only on _issued reaching zero. A timeout here would re-open the exact
    // invariant this exists to protect. A wedged mount therefore hangs its own teardown - which is
    // what one engine per mount (5.2.3) is for: it hangs that engine, not every engine.
    // A copy in flight is the same promise: cuMemcpyHtoDAsync is reading out of a staging buffer and
    // writing into the caller's device memory. Reporting its range first hands a live write target to
    // whoever gets that memory next.
    drain_copies(true);

    if (_engine == nullptr || _issued == 0)
    {
        return;
    }

    LOG(INFO) << "Waiting for " << _issued << " reads in flight before reporting";

    while (_issued > 0)
    {
        unsigned count = 0;
        const auto ret = _engine->wait_for_completions(_completions.data(), _completions.size(),
                                                       count, posix_io::WaitMode::Block,
                                                       WaitTimeoutMs);
        if (ret != common::ResponseCode::Success)
        {
            // The engine cannot tell us any more. Waiting longer cannot make it, and looping here
            // would spin - so stop, and accept that the guarantee is only as good as the engine.
            LOG(ERROR) << "Failed to drain " << _issued << " reads in flight: " << ret
                       << ". Reporting anyway; their destinations may still be written";
            break;
        }

        // Reaped, so the kernel is done with these destinations - which is the whole point. NOT
        // routed: the workload is about to be reported with the abort code, so routing would answer
        // its ranges twice, and a short read must not be re-staged or the drain never ends.
        ASSERT(_issued >= count) << "drained " << count << " completions with " << _issued << " issued";
        account_inflight();
        _issued -= count;
    }
}

void AsyncIoWorker::abort_all(common::ResponseCode code)
{
    // A mid-life failure ENDS this engine. It is never used again.
    //
    // Only two things reach here with a code other than FinishedError, and neither recovers:
    // io_uring_submit or io_getevents failing with something that is not backpressure. The ring or the
    // context is gone, and no later call can bring it back.
    //
    // Reusing it would also be unsafe rather than merely futile. Requests already staged in the engine
    // are not issued and not dropped, and they hold descriptor numbers that finalize() below is about
    // to close - numbers the next open on this worker will be handed straight back. A later flush would
    // then read a DIFFERENT file into memory the caller has since reused. Never flushing again is what
    // closes that.
    //
    // FinishedError is the shutdown path and marks nothing: the engine is being destroyed anyway, and
    // io_uring_queue_exit discards whatever is staged in it.
    if (code != common::ResponseCode::FinishedError)
    {
        LOG(ERROR) << "The asynchronous reader for this mount failed permanently (" << code << ")."
                   << " Every submission still in flight here is failed now";

        engine_is_dead(code);
    }

    // Drops pending entries and releases their credit in one step - draining through
    // try_take()/complete() would stop at the full-window boundary. First, so nothing new is staged
    // while we wait.
    if (_queue != nullptr)
    {
        _queue->clear();
    }

    // The backlog's chunks belong to the workloads finalized below, and _queue->clear() just released
    // every slot the window held, so the per-file counts go with them.
    _backlog.clear();
    _file_reads.clear();
    _counted_against.clear();

    // Then wait, and only then report. The order is the whole fix: report-then-abandon declares
    // buffers free while the kernel may still write to them.
    quiesce();

    while (!_inflight.empty())
    {
        finalize(_inflight.begin(), code);
    }

    // Every buffer still held by an abandoned pass. clear() forgets the chunks, so this must come
    // first or the pool would be empty for the rest of the streamer's life.
    if (_scratch != nullptr)
    {
        _chunks.release_all_scratch([this](char * scratch) { _scratch->give(scratch); });
    }

    if (_device_out != nullptr)
    {
        _chunks.release_all_staging([this](const StagingBuffer & buffer) { _device_out->release(buffer); });
    }

    _chunks.clear();

    // With them, or a parked read would name a record that no longer exists and resume_waiting()
    // would assert on it. They are already answered: their chunks were finalized above.
    _waiting.clear();

    account_inflight();
    _issued = 0;
}

void AsyncIoWorkers::add(const AsyncIoWorker * worker)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    _workers.push_back(worker);
}

AsyncIoCounters AsyncIoWorkers::total() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);

    AsyncIoCounters total;
    for (const auto * worker : _workers)
    {
        total += worker->counters();
    }
    return total;
}

size_t AsyncIoWorkers::size() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _workers.size();
}

}; // namespace runai::llm::streamer::impl
