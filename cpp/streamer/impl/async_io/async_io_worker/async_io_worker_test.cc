/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/async_io/async_io_worker/async_io_worker.h"
#include "common/device/device.h"
#include "device/mock/mock_device.h"

#include <gtest/gtest.h>
#include <thread>

#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <limits.h>
#include <stdlib.h>
#include <unistd.h>

#include <atomic>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "posix_io/alignment/alignment.h"
#include "posix_io/mock/mock_io_engine.h"
#include "streamer/impl/assigner/assigner.h"
#include "streamer/impl/batches/batches.h"
#include "common/exception/exception.h"

#include "utils/random/random.h"
#include "utils/temp/env/env.h"
#include "utils/temp/file/file.h"

namespace runai::llm::streamer::impl
{

namespace
{

using posix_io::MockIoEngine;
using posix_io::Strategy;
using posix_io::WaitMode;

constexpr size_t ChunkSize = 4096;

// One file's ranges, tiled contiguously into one buffer - so they coalesce to a single transfer, which
// is the layout a model read produces.
struct Fixture
{
    // `start` is the file offset the first range reads from. Non-zero puts the region out of step
    // with the block boundary, which is what makes a direct read need its edges bounced.
    //
    // `destination_alignment` places the first range's destination on a multiple of it. A plain
    // vector lands wherever the allocator put it, so a test asserting that a read fell back cannot
    // say WHY: the address might have been out of step rather than the offset. Pinning the address
    // leaves the offset as the only variable.
    explicit Fixture(const std::vector<size_t> & range_sizes, unsigned concurrency = 1, size_t start = 0,
                     unsigned long queue_depth = 1024UL, size_t destination_alignment = 0) :
        concurrency(std::string("RUNAI_STREAMER_CONCURRENCY"), static_cast<unsigned long>(concurrency)),
        chunk_bytesize(std::string("RUNAI_STREAMER_FS_CHUNK_BYTESIZE"), static_cast<unsigned long>(ChunkSize)),
        depth(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), queue_depth),
        group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 1UL),
        sizes(range_sizes),
        total(std::accumulate(range_sizes.begin(), range_sizes.end(), static_cast<size_t>(0))),
        config(std::make_shared<Config>(false /* do not force minimum */)),
        responder(std::make_shared<common::Responder>(0)),
        data(utils::random::buffer(start + (total == 0 ? 1 : total))),
        file(data),
        buffer((total == 0 ? 1 : total) + destination_alignment)
    {
        responder->increment(sizes.size());

        if (destination_alignment != 0)
        {
            pad = (-reinterpret_cast<uintptr_t>(buffer.data())) % destination_alignment;
        }

        FileRanges ranges;
        ranges.path = file.path;
        size_t offset = start;
        char * dst = buffer.data() + pad;
        for (const auto size : sizes)
        {
            ranges.ranges.push_back(ReadRange{ offset, size, dst });
            offset += size;
            dst += size;
        }
        request.push_back(ranges);
    }

    // One workload holding every batch, which is what a single async worker gets.
    //
    // `path_override` gives the batches a path that is not the temp file. The worker opens
    // batch.path, so this is how a test makes the open fail while the ranges stay valid.
    Workload workload(const std::string & path_override = "",
                      common::Device device = common::Device::host())
    {
        const std::string & batch_path = path_override.empty() ? file.path : path_override;

        Assigner assigner(request, config);
        Workload out;
        for (const auto & transfer : assigner.transfers())
        {
            Batches batches(1 /* submission */, transfer.file_index, transfer.tasks, config, responder,
                            batch_path, params, transfer.range_sizes, transfer.first_range_index, device);
            for (size_t i = 0; i < batches.size(); ++i)
            {
                out.add_batch(std::move(batches[i]));
            }
        }
        return out;
    }

    // What a fully-read range should contain: the mock fills from the absolute file offset.
    std::vector<char> expected_at(size_t offset, size_t bytesize) const
    {
        std::vector<char> out(bytesize);
        MockIoEngine::fill_expected(out.data(), offset, bytesize);
        return out;
    }

    std::vector<char> got_at(size_t offset, size_t bytesize) const
    {
        const auto first = buffer.begin() + pad + offset;
        return std::vector<char>(first, first + bytesize);
    }

    utils::temp::Env concurrency;
    utils::temp::Env chunk_bytesize;
    utils::temp::Env depth;
    utils::temp::Env group;

    std::vector<size_t> sizes;
    size_t total;
    std::shared_ptr<Config> config;
    std::shared_ptr<common::Responder> responder;
    std::vector<uint8_t> data;
    utils::temp::File file;
    std::vector<char> buffer;
    size_t pad = 0;   // bytes skipped at the front of `buffer` to reach destination_alignment
    std::vector<FileRanges> request;
    common::s3::S3ClientWrapper::Params params;   // invalid -> file system
};

// Drives a worker with a MockIoEngine the test controls.
struct Driver
{
    // `block` is what the engine advertises as its direct-read alignment. It matters because the
    // worker tests congruence against it: at 1, everything is congruent and the decision is vacuous.
    // The real engine reports 4096.
    //
    // `mount_block` is what the WORKER is told the mount measured. They are the same number in production and by default here, because the engine is
    // built from the mount's block.
    //
    // They are separated only for the adoption tests, which need the worker to start with no
    // measurement (mount_block 0 -> provisional MaxProbeBlock) while the engine still advertises a
    // usable alignment. Passing 0 for BOTH would make the engine advertise an alignment of 0, and
    // every congruence test divides by it.
    // `depth` is the node-wide queue depth the streamer resolved for this mount. It reaches the worker
    // directly, so setting RUNAI_STREAMER_FS_QUEUE_DEPTH in the fixture no longer changes it.
    explicit Driver(Strategy strategy = Strategy::IoUringBuffered, size_t block = 4096,
                    std::optional<size_t> mount_block = std::nullopt,
                    unsigned depth = Config::default_fs_async_queue_depth,
                    std::shared_ptr<DeviceWriter> writer = nullptr,
                    bool register_buffers = false) :
        worker(strategy,
               mount_block.value_or(block),
               depth,
               [this, block](Strategy, const posix_io::AsyncIoConfig & config)
               {
                   posix_io::Limits limits;
                   limits.max_read_bytesize = posix_io::max_read_bytesize();
                   limits.offset_alignment = block;
                   limits.buffer_alignment = block;

                   auto owned = std::make_unique<MockIoEngine>(config.depth, limits);
                   engine = owned.get();
                   return owned;
               },
               {} /* on_engine_dead */,
               std::move(writer),
               register_buffers)
    {}

    // execute() stages everything, since the window is larger than the chunk count. Staged is not
    // issued: the worker flushes in drain(), and it counts what IT issued - so a test must never call
    // flush() itself, or the worker sees completions for reads it does not believe are outstanding.
    void execute(Workload && w) { worker.execute(std::move(w), stopped); }

    // Issues the staged reads. Nothing is ready yet, so this harvests nothing.
    void issue() { worker.drain(stopped); }

    // Harvests and routes whatever the test completed.
    void route() { worker.drain(stopped); }

    std::vector<posix_io::RequestId> in_flight() { return engine->in_flight(); }

    size_t worker_bounced_bytes() const { return worker.bounced_bytes(); }
    size_t worker_bytes_read() const { return worker.bytes_read(); }

    std::atomic<bool> stopped{ false };
    AsyncIoWorker worker;
    MockIoEngine * engine = nullptr;   // owned by the worker
};

// Every response, in arrival order.
//
// Bounded, never pop(): the failure this suite is most likely to catch is a range that is never
// answered, and an unbounded pop turns that into a hung test rather than a failed one.
std::vector<common::Response> drain_responses(common::Responder & responder, unsigned count)
{
    std::vector<common::Response> out;
    for (unsigned i = 0; i < count; ++i)
    {
        auto response = responder.pop(5000 /* ms */);
        EXPECT_NE(response.ret, common::ResponseCode::TimedOut)
            << "only " << i << " of " << count << " ranges were answered";
        out.push_back(response);
    }
    return out;
}

// How many descriptors this process holds open on `path`. The fd lifetime is not observable from the
// worker's interface, and it is exactly what a leak would break, so it is read from /proc.
unsigned open_fds_on(const std::string & path)
{
    // The temp file's path is relative ("./name"); /proc reports the absolute one.
    char resolved[PATH_MAX];
    EXPECT_NE(::realpath(path.c_str(), resolved), nullptr);
    const std::string absolute = resolved;

    unsigned count = 0;
    DIR * dir = ::opendir("/proc/self/fd");
    EXPECT_NE(dir, nullptr);
    if (dir == nullptr)
    {
        return 0;
    }

    while (const struct dirent * entry = ::readdir(dir))
    {
        char link[PATH_MAX];
        const std::string full = std::string("/proc/self/fd/") + entry->d_name;
        const auto len = ::readlink(full.c_str(), link, sizeof(link) - 1);
        if (len > 0)
        {
            link[len] = '\0';
            if (absolute == link)
            {
                ++count;
            }
        }
    }

    ::closedir(dir);
    return count;
}

} // namespace

// A file smaller than one chunk: one read, one response per range, and the bytes land where they
// belong.
TEST(AsyncIoWorker, Reads_And_Answers_Every_Range)
{
    Fixture fixture({ 100, 200, 300 });
    Driver driver;

    driver.execute(fixture.workload());

    ASSERT_NE(driver.engine, nullptr);
    ASSERT_EQ(driver.engine->staged_count(), 1u) << "three small ranges pack into one chunk";

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 3);

    std::set<unsigned> seen;
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
        EXPECT_TRUE(seen.insert(r.index).second) << "range " << r.index << " answered twice";
    }
    EXPECT_EQ(seen, (std::set<unsigned>{ 0, 1, 2 }));

    // The data, not just the codes: a chunk staged against the wrong destination completes just as
    // cleanly. Offsets are checked where there is more than one chunk to get wrong.
    EXPECT_EQ(fixture.got_at(0, 600), fixture.expected_at(0, 600));
}

// The reason MockIoEngine exists: a later chunk landing first must not let a range be answered before
// its own bytes have arrived.
TEST(AsyncIoWorker, Out_Of_Order_Completion)
{
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize });   // one chunk each
    Driver driver;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 3u);

    driver.issue();

    const auto in_flight = driver.in_flight();
    ASSERT_EQ(in_flight.size(), 3u);

    // Last, first, middle.
    driver.engine->complete(in_flight[2]);
    driver.route();
    driver.engine->complete(in_flight[0]);
    driver.engine->complete(in_flight[1]);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 3);

    std::set<unsigned> seen;
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
        seen.insert(r.index);
    }
    EXPECT_EQ(seen, (std::set<unsigned>{ 0, 1, 2 }));

    for (unsigned i = 0; i < 3; ++i)
    {
        EXPECT_EQ(fixture.got_at(i * ChunkSize, ChunkSize), fixture.expected_at(i * ChunkSize, ChunkSize))
            << "chunk " << i << " landed in the wrong place";
    }
}

// A short read is re-staged on the SAME request, resuming where it stopped - not reported as success,
// and not re-queued.
TEST(AsyncIoWorker, Short_Read_Is_Restaged)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    driver.issue();
    const auto id = driver.in_flight().front();

    driver.engine->complete_short(id, 1000);
    driver.route();

    // Nothing answered yet - the range is not complete. A short read must never be reported as
    // success, which is the whole reason bytes_transferred is checked.
    EXPECT_EQ(fixture.responder->pop(10 /* ms */).ret, common::ResponseCode::TimedOut);

    // The remainder was staged again, on the same id, resumed at the right offset.
    ASSERT_EQ(driver.engine->staged_count(), 1u);
    const auto & restaged = driver.engine->request(id);
    EXPECT_EQ(restaged.offset, 1000u);
    EXPECT_EQ(restaged.bytesize, ChunkSize - 1000);

    driver.issue();
    driver.engine->complete(id);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);
    EXPECT_EQ(fixture.got_at(0, ChunkSize), fixture.expected_at(0, ChunkSize));
}

// Zero further bytes while bytes are still owed: the file is shorter than the caller asked for.
TEST(AsyncIoWorker, Eof_Is_Reported)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    driver.issue();
    const auto id = driver.in_flight().front();

    driver.engine->complete_short(id, 0);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::EofError);
}

// The worker turns the kernel's errno into a ResponseCode, and the engine no longer does.
//
// The engine passes the raw result through because mapping needs the file: EINVAL means our alignment
// rule broke on a direct fd, and something else on a buffered one. Only the worker knows how the file
// was opened.
//
// EIO is used here because it maps to a code of its own. It shows the mapping really happens, which a
// value that maps to UnknownError could not - almost everything maps to UnknownError.
TEST(AsyncIoWorker, Kernel_Errno_Is_Mapped_By_The_Worker)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    driver.issue();
    const auto id = driver.in_flight().front();

    driver.engine->fail(id, EIO);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);

    // FileAccessError, so an operator is sent to the storage. Reporting this as UnknownError would
    // hide a real disk problem.
    EXPECT_EQ(responses.front().ret, common::ResponseCode::FileAccessError);
}

// A failure that is OUR fault must never be reported as a storage fault. EFAULT means we handed the
// kernel a bad address, and the storage had no part in it.
TEST(AsyncIoWorker, Our_Own_Errors_Are_Not_Reported_As_Storage_Faults)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    driver.issue();
    const auto id = driver.in_flight().front();

    driver.engine->fail(id, EFAULT);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);

    EXPECT_EQ(responses.front().ret, common::ResponseCode::UnknownError);
    EXPECT_NE(responses.front().ret, common::ResponseCode::FileAccessError)
        << "this would send an operator to investigate storage that is working correctly";
}

// A zero-sized range in a file that cannot be opened fails WITH the file.
//
// It reads nothing, so no chunk is ever made for it, and the file used to be opened only when a chunk
// was staged. A workload whose ranges are all zero-sized therefore never opened the file, never
// noticed it was missing, and answered Success.
//
// The synchronous reader opens the file for every batch before it looks at any range size, so it has
// always reported FileAccessError here. Which reader served a request is meant to be invisible to the
// caller, so they must agree.
//
// Found by running the Python suite against the REAL library. The mock library used by `make test`
// stubs this path, so nothing in the normal suite covered it - which is why this test is here.
TEST(AsyncIoWorker, Zero_Sized_Ranges_On_An_Unopenable_File_Fail_With_The_File)
{
    Fixture fixture({ 0, 0 });
    Driver driver;

    driver.execute(fixture.workload("/nonexistent-directory/definitely-missing.bin"));

    const auto responses = drain_responses(*fixture.responder, 2);
    ASSERT_EQ(responses.size(), 2u) << "every range owes a response, even one of zero bytes";

    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::FileAccessError)
            << "the file does not exist, so the caller must be told";
    }
}

// One file, one answer. A batch that mixes zero-sized and real ranges must not report success for the
// empty ones and failure for the rest - they all failed for the same reason, that the file is missing.
TEST(AsyncIoWorker, Mixed_Ranges_On_An_Unopenable_File_All_Fail)
{
    Fixture fixture({ 0, ChunkSize });
    Driver driver;

    driver.execute(fixture.workload("/nonexistent-directory/definitely-missing.bin"));
    driver.issue();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 2);
    ASSERT_EQ(responses.size(), 2u);

    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::FileAccessError)
            << "a zero-sized range must not report success while its neighbours fail";
    }
}

// open(O_RDONLY) SUCCEEDS on a directory, so nothing before the read notices. Each reader then finds
// out somewhere different - measured: libaio refuses the whole io_submit with EINVAL, io_uring
// completes the read with -EINVAL, and pread returns EISDIR. The worker answers it at open instead, so
// all three say the same thing.
//
// FileAccessError, not UnknownError: this is one bad path, and the other files of the submission are
// fine. It also removes a dependency on an accident - a directory cannot be opened with O_DIRECT, so
// its fd is always buffered, and EINVAL on a DIRECT fd maps to UnknownError and aborts everything.
TEST(AsyncIoWorker, A_Directory_Is_Not_A_File)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload("/tmp"));
    driver.issue();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses[0].ret, common::ResponseCode::FileAccessError);
}

// The same answer whether or not the ranges have bytes in them. A zero-sized range never reaches the
// read, so without the check at open it would report Success for a path that cannot be read at all.
TEST(AsyncIoWorker, A_Directory_Fails_Its_Zero_Sized_Ranges_Too)
{
    Fixture fixture({ 0, 0 });
    Driver driver;

    driver.execute(fixture.workload("/tmp"));

    const auto responses = drain_responses(*fixture.responder, 2);
    ASSERT_EQ(responses.size(), 2u);

    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::FileAccessError)
            << "a directory must not answer Success just because the range was empty";
    }
}

// A zero-sized range reads nothing but owes a response like any other - answered at enqueue, since no
// completion will ever arrive for it.
TEST(AsyncIoWorker, Zero_Sized_Range_Is_Answered)
{
    Fixture fixture({ 100, 0, 100 });
    Driver driver;

    driver.execute(fixture.workload());

    // Answered before any I/O completes.
    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().index, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto rest = drain_responses(*fixture.responder, 2);
    for (const auto & r : rest)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
    }
}

// Stopping mid-flight still owes a response for every range. Staged-but-unissued chunks are the trap:
// they hold window credit and no completion will ever arrive for them, so a teardown that walks only
// the in-flight set leaves the caller waiting forever.
TEST(AsyncIoWorker, Stop_Answers_Every_Range)
{
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 3u) << "staged, and deliberately never issued";

    driver.stopped = true;
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::FinishedError);
    }
}

// Whether a file is opened with O_DIRECT is decided per file, from congruence - the address and the
// file offset having the same remainder. Aligning the buffer alone is not enough, and this is the
// case that proves it: the same aligned buffer, shifted by one byte, must fall back to buffered.
//
// The mock records what each request was staged with, which is the only way to see the decision: both
// modes return the same bytes.
// EINVAL on a direct read is re-staged buffered, not failed.
//
// It used to become UnknownError - the one code that tells a caller to abort the WHOLE submission -
// so a single mount needing a larger block than DirectBlockSize ended a model load. Nothing was read
// when the kernel refuses for alignment, so the same bytes can simply be re-issued without O_DIRECT.
TEST(AsyncIoWorker, Direct_Refused_For_Alignment_Is_Retried_Buffered)
{
    std::vector<char> raw(2 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    Fixture fixture({ ChunkSize });
    Driver driver(Strategy::IoUringDirect);

    fixture.request[0].ranges[0].dst = aligned;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    const auto first = driver.engine->staged().front();
    ASSERT_TRUE(driver.engine->request(first).file.direct) << "the setup must produce a DIRECT read";

    // Issued before it can be completed - the mock refuses to complete what was never given to it.
    driver.issue();

    // The kernel refusing our alignment. Positive errno, as a real engine reports it.
    driver.engine->fail(first, EINVAL);
    driver.route();

    // Re-staged rather than answered. staged() empties on issue, so a request sitting there now is
    // the retry; history() holds both, which is what proves there were two.
    ASSERT_EQ(driver.engine->staged_count(), 1u) << "the chunk must be re-issued, not failed";
    ASSERT_EQ(driver.engine->history().size(), 2u) << "exactly one retry, not a loop";

    const auto second = driver.engine->staged().back();
    EXPECT_FALSE(driver.engine->request(second).file.direct)
        << "the retry must drop O_DIRECT, or it would be refused again";
    EXPECT_EQ(driver.engine->request(second).offset, driver.engine->request(first).offset)
        << "nothing was read, so the retry must start where the direct read did";

    // And it completes normally.
    driver.issue();
    driver.engine->complete(second);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u) << "a range refused for alignment must still be answered";
    EXPECT_EQ(responses[0].ret, common::ResponseCode::Success)
        << "the buffered retry succeeded, so the caller asked for bytes and got them";
}

// --- interrupted reads ---------------------------------------------------------------------------

// errno 512 is ERESTARTSYS: a signal arrived and NOTHING was read. The same read is still right, so
// the chunk is issued again rather than failed. A real load died of this, because the default branch
// called it a storage failure and the caller is fail-fast.
TEST(AsyncIoWorker, An_Interrupted_Read_Is_Issued_Again)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    driver.issue();
    const auto first = driver.engine->in_flight().front();

    driver.engine->fail(first, 512 /* ERESTARTSYS */);
    driver.route();

    ASSERT_EQ(driver.engine->staged_count(), 1u) << "the chunk must be re-issued, not failed";
    ASSERT_EQ(driver.engine->history().size(), 2u) << "exactly one retry, not a loop";

    // Nothing landed, so the retry must ask for the same bytes - not for what a partial read would
    // have left.
    const auto second = driver.engine->staged().back();
    EXPECT_EQ(driver.engine->request(second).offset, driver.engine->request(first).offset);
    EXPECT_EQ(driver.engine->request(second).bytesize, driver.engine->request(first).bytesize);

    driver.issue();
    driver.engine->complete(second);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses[0].ret, common::ResponseCode::Success)
        << "the caller asked for bytes and got them; the signal was ours to absorb";

    EXPECT_EQ(driver.worker.counters().transient_retries, 1u) << "the retry must be visible";
}

// EINTR means the same thing and arrives the same way.
TEST(AsyncIoWorker, Eintr_Is_Issued_Again_Too)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    driver.issue();

    driver.engine->fail(driver.engine->in_flight().front(), EINTR);
    driver.route();

    EXPECT_EQ(driver.engine->history().size(), 2u) << "EINTR must be retried like the restart codes";
}

// THE BOUND. A signal can arrive again and again, and a retry without a limit turns a load that
// fails loudly into one that never finishes - the worse failure. The chunk must give up and report
// the errno it kept receiving, not a code of our own.
TEST(AsyncIoWorker, An_Endlessly_Interrupted_Read_Gives_Up_And_Reports_The_Errno)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    unsigned issued = 0;
    for (; issued < 5000; ++issued)
    {
        driver.issue();
        if (driver.engine->in_flight().empty())
        {
            break;   // the worker gave up and answered
        }

        driver.engine->fail(driver.engine->in_flight().front(), 512 /* ERESTARTSYS */);
        driver.route();
    }

    EXPECT_LT(issued, 5000u) << "the retry never stopped";

    // It must have RETRIED before giving up. Without this the test passes on a build that never
    // retries at all: the first failure answers the chunk, the ring is empty on the next turn, and
    // the loop breaks with the same FileAccessError this asserts below.
    EXPECT_GT(driver.worker.counters().transient_retries, 1u) << "the chunk was never re-issued";
    EXPECT_EQ(driver.worker.counters().transient_retries, issued - 1)
        << "every attempt but the last must have been a retry";

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u) << "a chunk out of attempts must still be answered";
    EXPECT_EQ(responses[0].ret, common::ResponseCode::FileAccessError)
        << "reported as the failure it kept hitting, not as UnknownError, which would end the"
           " whole submission";
}

// A failure that is NOT transient must still fail on the first attempt. Retrying a real storage
// error would turn one bad file into a long wait before the same answer.
TEST(AsyncIoWorker, A_Storage_Failure_Is_Not_Retried)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    driver.issue();

    driver.engine->fail(driver.engine->in_flight().front(), EIO);
    driver.route();

    EXPECT_EQ(driver.engine->history().size(), 1u) << "EIO was retried";

    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::FileAccessError);
    EXPECT_EQ(driver.worker.counters().transient_retries, 0u);
}

// A SHORT READ AND A SIGNAL ON THE SAME CHUNK. Both re-stage it, and each must resume where the
// bytes stopped. A retry that asked for the original range again would read the head twice and put
// those bytes where the remainder belongs.
TEST(AsyncIoWorker, An_Interrupted_Read_Resumes_After_A_Short_One)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    driver.issue();
    const auto id = driver.in_flight().front();

    constexpr size_t Landed = 1000;
    driver.engine->complete_short(id, Landed);
    driver.route();

    ASSERT_EQ(driver.engine->request(id).offset, Landed) << "the short read must leave a remainder";

    driver.issue();
    driver.engine->fail(id, 512 /* ERESTARTSYS */);
    driver.route();

    // THE POINT. The signal took nothing, so the retry asks for what the short read left - not for
    // the whole chunk, which is what a cursor reset to the caller's range would produce.
    const auto & retried = driver.engine->request(id);
    EXPECT_EQ(retried.offset, Landed);
    EXPECT_EQ(retried.bytesize, ChunkSize - Landed);

    driver.issue();
    driver.engine->complete(id);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);

    // The bytes, not only the request. The mock fills from the file offset, so a retry at the wrong
    // one lands the wrong pattern and this is where it shows.
    EXPECT_EQ(fixture.got_at(0, ChunkSize), fixture.expected_at(0, ChunkSize));

    EXPECT_EQ(driver.worker.counters().transient_retries, 1u);
    EXPECT_EQ(driver.worker.counters().short_read_restages, 1u);
}

// A SIGNAL ON A DIRECT READ IS NOT AN ALIGNMENT FAULT. The two live side by side: EINVAL on a direct
// fd means our alignment rule broke and the file is reopened buffered, while a restart code means a
// signal arrived and the same direct read is still right. Reading one as the other would give up
// O_DIRECT for the rest of the load on a host that merely delivers signals.
TEST(AsyncIoWorker, An_Interrupted_Direct_Read_Is_Not_Demoted)
{
    std::vector<char> raw(ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    Fixture fixture({ ChunkSize });
    Driver driver(Strategy::IoUringDirect);

    fixture.request[0].ranges[0].dst = aligned;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    const auto id = driver.engine->staged().front();
    ASSERT_TRUE(driver.engine->request(id).file.direct) << "the setup must produce a DIRECT read";

    driver.issue();
    driver.engine->fail(id, 512 /* ERESTARTSYS */);
    driver.route();

    ASSERT_EQ(driver.engine->staged_count(), 1u) << "the interrupted read must be issued again";

    const auto & retried = driver.engine->request(id);
    EXPECT_TRUE(retried.file.direct) << "the signal was taken for an alignment fault";

    // The descriptor itself, which is what a demotion reopens. The flag above is what the worker
    // believes; this is what the kernel holds.
    const int flags = ::fcntl(retried.file.fd, F_GETFL);
    ASSERT_NE(flags, -1);
    EXPECT_NE(flags & O_DIRECT, 0) << "the file was reopened buffered for the rest of the load";

    driver.issue();
    driver.engine->complete(id);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);
    EXPECT_EQ(driver.worker.counters().transient_retries, 1u);
}

// --- spread NFS reads: several direct descriptors per file (RUNAI_STREAMER_FS_DIRECT_FDS) -------

namespace
{

// Four chunks of one file, each destination congruent with its file offset, so every read is direct.
struct PuntFixture
{
    std::vector<char> raw = std::vector<char>(4 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);
    Fixture fixture{ { ChunkSize, ChunkSize, ChunkSize, ChunkSize } };

    PuntFixture()
    {
        for (size_t i = 0; i < 4; ++i)
        {
            fixture.request[0].ranges[i].dst = aligned + i * ChunkSize;
        }
    }

    Workload workload(bool /* spread */, unsigned direct_fds)
    {
        auto w = fixture.workload();
        w.direct_fds = direct_fds;
        return w;
    }
};

} // namespace

// On a spread mount the reads of one file are dealt over
// that many descriptors - each its own open, still direct.
TEST(AsyncIoWorker, Punted_Direct_Reads_Are_Spread_Over_Descriptors)
{
    PuntFixture punt;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(punt.workload(true, 4));
    ASSERT_EQ(driver.engine->staged_count(), 4u);

    std::set<int> fds;
    for (const auto id : driver.engine->staged())
    {
        const auto & file = driver.engine->request(id).file;
        EXPECT_TRUE(file.direct) << "the setup must produce DIRECT reads";
        fds.insert(file.fd);
    }
    EXPECT_EQ(fds.size(), 4u) << "four reads in flight at once, four descriptors";

    for (const int fd : fds)
    {
        const int flags = ::fcntl(fd, F_GETFL);
        ASSERT_NE(flags, -1);
        EXPECT_NE(flags & O_DIRECT, 0) << "every descriptor is opened direct";
    }

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto responses = drain_responses(*punt.fixture.responder, 4);
    ASSERT_EQ(responses.size(), 4u);
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// Anywhere else nothing changes: one descriptor.
TEST(AsyncIoWorker, Unlisted_Mount_Reads_Inline_Through_One_Descriptor)
{
    PuntFixture punt;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(punt.workload(false, 1));
    ASSERT_EQ(driver.engine->staged_count(), 4u);

    std::set<int> fds;
    for (const auto id : driver.engine->staged())
    {
        const auto & file = driver.engine->request(id).file;
        EXPECT_TRUE(file.direct);
        fds.insert(file.fd);
    }
    EXPECT_EQ(fds.size(), 1u);

    driver.issue();
    driver.engine->complete_all();
    driver.route();
    EXPECT_EQ(drain_responses(*punt.fixture.responder, 4).size(), 4u);
}

// A refused direct read demotes the WHOLE file, extra descriptors included: requests already staged
// on their numbers must run buffered too, or their EINVAL would arrive on a file marked buffered.
TEST(AsyncIoWorker, Demotion_Covers_Every_Descriptor_Of_The_File)
{
    PuntFixture punt;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(punt.workload(true, 4));
    const auto staged = driver.engine->staged();
    ASSERT_EQ(staged.size(), 4u);

    std::set<int> fds;
    for (const auto id : staged)
    {
        fds.insert(driver.engine->request(id).file.fd);
    }
    ASSERT_EQ(fds.size(), 4u);

    driver.issue();
    driver.engine->fail(staged.front(), EINVAL);
    driver.route();

    ASSERT_EQ(driver.engine->staged_count(), 1u) << "the refused chunk is re-issued buffered";
    const auto & retry = driver.engine->request(driver.engine->staged().back());
    EXPECT_FALSE(retry.file.direct);

    for (const int fd : fds)
    {
        const int flags = ::fcntl(fd, F_GETFL);
        ASSERT_NE(flags, -1) << "a descriptor still in use was closed";
        EXPECT_EQ(flags & O_DIRECT, 0) << "descriptor " << fd << " was left direct";
    }

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto responses = drain_responses(*punt.fixture.responder, 4);
    ASSERT_EQ(responses.size(), 4u);
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// A quarter of the soft limit is for optional descriptors, less one for every batch in flight and
// those already open; never negative.
TEST(AsyncIoWorker, Extra_Fd_Budget_Leaves_Room_For_Required_Opens)
{
    EXPECT_EQ(AsyncIoWorker::extra_fd_budget(1024, 0, 0), 256u);
    EXPECT_EQ(AsyncIoWorker::extra_fd_budget(1024, 200, 0), 56u) << "200 files still each get a primary";
    EXPECT_EQ(AsyncIoWorker::extra_fd_budget(1024, 200, 50), 6u);
    EXPECT_EQ(AsyncIoWorker::extra_fd_budget(1024, 300, 0), 0u) << "past the quarter, no extras at all";
    EXPECT_EQ(AsyncIoWorker::extra_fd_budget(1024, 0, 400), 0u);
    EXPECT_GT(AsyncIoWorker::extra_fd_budget(UINT64_MAX, 1000, 1000), 1000000u) << "an unlimited soft limit";
}

namespace
{

ino_t inode_of(int fd)
{
    struct stat st{};
    return ::fstat(fd, &st) == 0 ? st.st_ino : 0;
}

bool is_open(int fd)
{
    return ::fcntl(fd, F_GETFD) != -1;
}

// One workload reading two files, each through the given number of direct descriptors.
Workload two_files(PuntFixture & a, PuntFixture & b, unsigned direct_fds)
{
    auto w = a.workload(true, direct_fds);
    auto second = b.workload(true, direct_fds);
    for (auto & batch : second.batches())
    {
        EXPECT_EQ(w.add_batch(std::move(batch)), common::ResponseCode::Success);
    }
    return w;
}

} // namespace

// A file's optional descriptors close when its own reads are done, not when the whole workload is:
// a workload of many files would otherwise hold every file's extras at once.
TEST(AsyncIoWorker, Extras_Close_When_Their_File_Is_Done)
{
    PuntFixture a;
    PuntFixture b;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(two_files(a, b, 4));
    const auto staged = driver.engine->staged();
    ASSERT_EQ(staged.size(), 8u);

    const ino_t file_a = inode_of(driver.engine->request(staged.front()).file.fd);
    std::set<int> fds_a;
    std::set<int> fds_b;
    for (const auto id : staged)
    {
        const int fd = driver.engine->request(id).file.fd;
        (inode_of(fd) == file_a ? fds_a : fds_b).insert(fd);
    }
    ASSERT_EQ(fds_a.size(), 4u);
    ASSERT_EQ(fds_b.size(), 4u);

    driver.issue();
    for (const auto id : staged)
    {
        if (fds_a.count(driver.engine->request(id).file.fd) != 0)
        {
            driver.engine->complete(id);
        }
    }
    driver.route();

    size_t closed_a = 0;
    for (const int fd : fds_a)
    {
        closed_a += is_open(fd) ? 0 : 1;
    }
    EXPECT_EQ(closed_a, 3u) << "file A's three extras close; its primary stays with the workload";
    for (const int fd : fds_b)
    {
        EXPECT_TRUE(is_open(fd)) << "file B is still being read";
    }

    driver.engine->complete_all();
    driver.route();

    EXPECT_EQ(drain_responses(*a.fixture.responder, 4).size(), 4u);
    EXPECT_EQ(drain_responses(*b.fixture.responder, 4).size(), 4u);
}

// Under a low descriptor limit the extras shrink to what the budget allows, and every read still
// succeeds: the optional descriptors never cost a required open.
TEST(AsyncIoWorker, Extras_Stay_Within_The_Descriptor_Budget)
{
    struct rlimit original{};
    ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &original), 0);

    // Open now, plus room for both primaries, a few extras and the test's own needs.
    size_t open_now = 0;
    if (DIR * dir = ::opendir("/proc/self/fd"))
    {
        while (::readdir(dir) != nullptr)
        {
            ++open_now;
        }
        ::closedir(dir);
    }
    const rlim_t soft = static_cast<rlim_t>(open_now + 16);
    const size_t budget = AsyncIoWorker::extra_fd_budget(soft, 2, 0);
    if (budget >= 6 || soft > original.rlim_max)
    {
        GTEST_SKIP() << "too many descriptors open already to make the budget bind (" << open_now << ")";
    }

    PuntFixture a;
    PuntFixture b;

    struct rlimit lowered = original;
    lowered.rlim_cur = soft;
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &lowered), 0);

    std::set<int> fds;
    std::vector<common::Response> responses_a;
    std::vector<common::Response> responses_b;
    {
        Driver driver(Strategy::IoUringDirect);
        driver.execute(two_files(a, b, 4));
        for (const auto id : driver.engine->staged())
        {
            fds.insert(driver.engine->request(id).file.fd);
        }
        driver.issue();
        driver.engine->complete_all();
        driver.route();
        responses_a = drain_responses(*a.fixture.responder, 4);
        responses_b = drain_responses(*b.fixture.responder, 4);
    }
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &original), 0);

    EXPECT_LE(fds.size(), 2u + budget) << "two primaries plus at most the budget";
    ASSERT_EQ(responses_a.size(), 4u);
    ASSERT_EQ(responses_b.size(), 4u);
    for (const auto & response : responses_a)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
    for (const auto & response : responses_b)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// --- reads per file (RUNAI_STREAMER_FS_DIRECT_FILE_DEPTH) ------------------------------------

namespace
{

Workload capped(PuntFixture & fixture, unsigned file_depth, bool strict = true)
{
    auto w = fixture.workload(true, 1);
    w.file_depth = file_depth;
    w.file_depth_strict = strict;
    return w;
}

// How many of the engine's staged and in-flight reads are on each file, by inode.
std::map<ino_t, unsigned> reads_per_file(MockIoEngine & engine)
{
    std::map<ino_t, unsigned> out;
    for (const auto id : engine.staged())
    {
        ++out[inode_of(engine.request(id).file.fd)];
    }
    for (const auto id : engine.in_flight())
    {
        ++out[inode_of(engine.request(id).file.fd)];
    }
    return out;
}

} // namespace

// A strictly capped file takes no more than its share of the window, and the rest goes to the next
// file - the oldest file first.
TEST(AsyncIoWorker, Reads_Per_File_Are_Capped_And_The_Window_Spreads)
{
    PuntFixture a;
    PuntFixture b;
    Driver driver(Strategy::IoUringDirect);

    auto w = two_files(a, b, 1);
    w.file_depth = 2;
    w.file_depth_strict = true;
    driver.execute(std::move(w));

    const auto staged = driver.engine->staged();
    ASSERT_EQ(staged.size(), 4u) << "two reads of each file, not four of the first";

    const ino_t file_a = inode_of(driver.engine->request(staged[0]).file.fd);
    EXPECT_EQ(inode_of(driver.engine->request(staged[1]).file.fd), file_a) << "the older file goes first";
    for (const auto & [inode, count] : reads_per_file(*driver.engine))
    {
        EXPECT_EQ(count, 2u) << "file " << inode;
    }

    // A slot freed by file A goes back to file A: it is the oldest file with room again.
    driver.issue();
    driver.engine->complete(staged[0]);
    driver.route();
    driver.issue();

    auto per_file = reads_per_file(*driver.engine);
    EXPECT_EQ(per_file[file_a], 2u);
    for (const auto & [inode, count] : per_file)
    {
        EXPECT_LE(count, 2u) << "file " << inode << " went over its cap";
    }

    // Everything else, a completion at a time, never over the cap.
    for (unsigned turns = 0; turns < 64 && !driver.engine->in_flight().empty(); ++turns)
    {
        driver.engine->complete(driver.engine->in_flight().front());
        driver.route();
        driver.issue();
        for (const auto & [inode, count] : reads_per_file(*driver.engine))
        {
            EXPECT_LE(count, 2u) << "file " << inode << " went over its cap";
        }
    }

    for (const auto & response : drain_responses(*a.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
    for (const auto & response : drain_responses(*b.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
    EXPECT_TRUE(driver.worker.idle());
}

// The spreading reaches across workloads: once the first workload's file is at its strict cap, the
// worker returns for the next one instead of waiting on the first.
TEST(AsyncIoWorker, A_Capped_Workload_Leaves_Room_For_The_Next)
{
    PuntFixture a;
    PuntFixture b;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(capped(a, 2));
    EXPECT_EQ(driver.engine->staged_count(), 2u);
    EXPECT_FALSE(driver.worker.idle()) << "two of the first file's reads are still held back";

    driver.execute(capped(b, 2));
    EXPECT_EQ(driver.engine->staged_count(), 4u) << "the second file fills the window beside the first";

    for (unsigned turns = 0; turns < 64 && !driver.worker.idle(); ++turns)
    {
        driver.issue();
        for (const auto id : driver.engine->in_flight())
        {
            driver.engine->complete(id);
        }
        driver.route();
    }
    EXPECT_TRUE(driver.worker.idle());

    for (const auto & response : drain_responses(*a.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
    for (const auto & response : drain_responses(*b.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// BY DEFAULT THE CAP IS A PREFERENCE. Once every file is at its cap, a free slot still goes to a
// file - the least loaded one - instead of staying empty. A window of 6 over two files capped at 2
// holds 3 of each: 2 + 2 under the cap, then the overflow alternates.
TEST(AsyncIoWorker, A_Soft_Cap_Fills_The_Window_From_The_Least_Loaded_File)
{
    PuntFixture a;
    PuntFixture b;
    Driver driver(Strategy::IoUringDirect, 4096, std::nullopt, 6 /* depth */);

    auto w = two_files(a, b, 1);
    w.file_depth = 2;
    driver.execute(std::move(w));
    driver.issue();

    EXPECT_EQ(driver.engine->staged_count() + driver.engine->in_flight_count(), 6u) << "no slot is left empty";
    const auto per_file = reads_per_file(*driver.engine);
    ASSERT_EQ(per_file.size(), 2u);
    for (const auto & [inode, count] : per_file)
    {
        EXPECT_EQ(count, 3u) << "file " << inode << ": the overflow is spread, not piled on one file";
    }

    for (unsigned turns = 0; turns < 64 && !driver.worker.idle(); ++turns)
    {
        driver.issue();
        for (const auto id : driver.engine->in_flight())
        {
            driver.engine->complete(id);
        }
        driver.route();
    }
    EXPECT_TRUE(driver.worker.idle());

    for (const auto & response : drain_responses(*a.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
    for (const auto & response : drain_responses(*b.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// A soft cap still prefers a file under its cap: the overflow only goes to a file at its cap when no
// other file has room. A single soft-capped workload is not held back at all.
TEST(AsyncIoWorker, A_Soft_Cap_Does_Not_Hold_A_Lone_File_Back)
{
    PuntFixture a;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(capped(a, 1, false /* strict */));
    EXPECT_EQ(driver.engine->staged_count(), 4u) << "every chunk fits the window";

    for (unsigned turns = 0; turns < 64 && !driver.worker.idle(); ++turns)
    {
        driver.issue();
        for (const auto id : driver.engine->in_flight())
        {
            driver.engine->complete(id);
        }
        driver.route();
    }
    EXPECT_TRUE(driver.worker.idle());
    for (const auto & response : drain_responses(*a.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }
}

// Stopping answers the chunks still held back as well as those in flight.
TEST(AsyncIoWorker, Stop_Answers_Chunks_Still_Held_Back)
{
    PuntFixture a;
    Driver driver(Strategy::IoUringDirect);

    driver.execute(capped(a, 1));
    driver.issue();
    ASSERT_EQ(driver.engine->in_flight_count(), 1u);

    driver.engine->set_auto_complete_on_wait(1);
    driver.stopped = true;
    driver.route();

    EXPECT_EQ(driver.engine->in_flight_count(), 0u);
    for (const auto & response : drain_responses(*a.fixture.responder, 4))
    {
        EXPECT_EQ(response.ret, common::ResponseCode::FinishedError);
    }
    EXPECT_TRUE(driver.worker.idle());
}

// THE SPIN THAT A DEFERRAL USED TO CAUSE. An engine that refuses everything, with nothing in flight
// to free it, left execute() looping at full CPU for ever - proven before the bound existed.
//
// set_flush_stalled models exactly that, and its own comment names the hazard: "reaping frees
// nothing and a retry loop livelocks".
TEST(AsyncIoWorker, A_Flush_That_Never_Issues_Gives_Up_Instead_Of_Spinning)
{
    Driver driver(Strategy::IoUringBuffered, 4096, std::nullopt, 3 /* depth */);

    Fixture warmup({ ChunkSize });
    driver.execute(warmup.workload());          // builds the engine
    driver.issue();
    driver.engine->complete_all();
    driver.route();
    drain_responses(*warmup.responder, 1);

    driver.engine->set_flush_stalled(true);     // every flush from here takes nothing

    // MORE CHUNKS THAN THE WINDOW, which is what keeps execute() looping: its condition is that the
    // QUEUE is empty, and with everything staged in one pump it would return without ever spinning.
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize, ChunkSize, ChunkSize, ChunkSize });

    std::atomic<bool> returned{ false };
    std::thread runner([&]()
    {
        driver.worker.execute(fixture.workload(), driver.stopped);
        returned.store(true);
    });

    for (unsigned i = 0; i < 300 && !returned.load(); ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(returned.load()) << "execute() never returned - the deferral is still unbounded";

    // Released before joining, so a REGRESSION fails this test instead of hanging the whole target:
    // execute() then leaves through its stopped branch rather than spinning for ever in join().
    driver.stopped.store(true);
    runner.join();

    // Answered, not silently dropped: the ranges owe a response however the engine failed.
    const auto responses = drain_responses(*fixture.responder, 6);
    ASSERT_EQ(responses.size(), 6u);

    // THE CODE MATTERS. abort_all only marks the engine dead when the code is not FinishedError, and
    // a dead engine is what stops the next request repeating the whole 1024-turn stall.
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::FsAsyncEngineError);
    }

    // And the mount is not tried again: a second request fails at once rather than stalling afresh.
    // No need to clear `stopped`: enqueue() answers a dead engine before anything reads it.
    Fixture second({ ChunkSize });
    driver.execute(second.workload());

    const auto after = drain_responses(*second.responder, 1);
    EXPECT_EQ(after.front().ret, common::ResponseCode::FsAsyncEngineError)
        << "the dead engine was used again";
}

// THE OTHER HALF OF THE BOUND: a refusal that clears must not cost the workload anything. The budget
// is a count of CONSECUTIVE stalled turns, and progress resets it - so two stalls that each spend
// most of the budget still leave it whole.
//
// Without that reset this test aborts: the two stalls below add up to more turns than the budget
// holds, and the engine would be marked dead between them.
TEST(AsyncIoWorker, A_Stall_That_Clears_Costs_The_Workload_Nothing)
{
    Driver driver;

    Fixture fixture({ ChunkSize, ChunkSize });
    driver.execute(fixture.workload());

    // One read per flush, so the second chunk is still STAGED while the first is answered. A stalled
    // turn is only counted with nothing in flight, which is the state this keeps the worker in.
    driver.engine->set_flush_limit(1);

    // Each stall is most of MaxStalledFlushes. Two of them exceed it.
    constexpr unsigned Turns = 600;

    driver.engine->set_flush_stalled(true);
    for (unsigned turn = 0; turn < Turns; ++turn)
    {
        driver.issue();
    }

    driver.engine->set_flush_stalled(false);
    driver.issue();
    ASSERT_EQ(driver.engine->in_flight().size(), 1u) << "the cleared stall issued nothing";
    driver.engine->complete(driver.engine->in_flight().front());

    // Stalled again BEFORE the harvest, so the second chunk stays staged rather than going out on
    // the same turn that answers the first.
    driver.engine->set_flush_stalled(true);
    driver.route();

    for (unsigned turn = 0; turn < Turns; ++turn)
    {
        driver.issue();
    }

    driver.engine->set_flush_stalled(false);
    driver.issue();
    ASSERT_EQ(driver.engine->in_flight().size(), 1u) << "the budget was spent by the first stall";
    driver.engine->complete(driver.engine->in_flight().front());
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 2);
    ASSERT_EQ(responses.size(), 2u);
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success) << "a refusal that cleared failed a read";
    }
}

// A demotion must not break requests of the same file that are already staged against the old
// descriptor.
//
// stage() writes the fd into the submission entry, and the kernel only reads it at submit time. So a
// request staged earlier in the SAME completion loop - by a short read, or by an earlier demotion -
// carries the old descriptor and is issued on the next flush. Two ways to get that wrong:
//
//   - closing the descriptor: the read fails with EBADF, and on libaio io_submit refuses the whole
//     batch, which aborts the submission;
//   - keeping it open but unchanged: the read is issued DIRECT again on a mount that just refused a
//     direct read, and its EINVAL arrives after batch_fd.direct is false - so the re-stage branch is
//     skipped and it maps to FileAccessError, failing the file.
//
// Both are checked here, on the descriptor the staged request actually holds.
TEST(AsyncIoWorker, Demotion_Keeps_Already_Staged_Requests_Working)
{
    std::vector<char> raw(3 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    // Two chunks of one file, so they share a batch and therefore a descriptor.
    Fixture fixture({ ChunkSize, ChunkSize });
    Driver driver(Strategy::IoUringDirect);

    fixture.request[0].ranges[0].dst = aligned;
    fixture.request[0].ranges[1].dst = aligned + ChunkSize;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 2u) << "two chunks, one per range";

    const auto staged = driver.engine->staged();
    const auto first = staged.front();
    const auto second = staged.back();

    ASSERT_TRUE(driver.engine->request(first).file.direct) << "the setup must produce DIRECT reads";
    ASSERT_TRUE(driver.engine->request(second).file.direct);
    ASSERT_EQ(driver.engine->request(first).file.fd, driver.engine->request(second).file.fd)
        << "both chunks are the same file, so they must share one descriptor";

    driver.issue();

    // Ordered on purpose. The short read re-stages `first` while the file is still direct, and only
    // then does `second` demote it - which is exactly the case where a staged request is left holding
    // a descriptor someone else is about to replace.
    driver.engine->complete_short(first, ChunkSize / 2);
    driver.engine->fail(second, EINVAL);
    driver.route();

    ASSERT_EQ(driver.engine->staged_count(), 2u) << "the short read and the refused read both re-stage";

    // The descriptor the re-staged remainder of `first` will be issued against.
    const int fd = driver.engine->request(driver.engine->staged().front()).file.fd;

    const int flags = ::fcntl(fd, F_GETFL);
    ASSERT_NE(flags, -1) << "the descriptor a staged request holds was closed by the demotion,"
                         << " so its next flush would fail with EBADF";
    EXPECT_EQ(flags & O_DIRECT, 0)
        << "the descriptor is still direct, so this read would be refused for alignment again -"
        << " and by then the file is marked buffered, so it would fail rather than re-stage";

    // And the whole thing still answers.
    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 2);
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }

    // Read from `aligned`, not fixture.buffer: the destinations were redirected there above.
    const std::vector<char> got(aligned, aligned + 2 * ChunkSize);
    EXPECT_EQ(got, fixture.expected_at(0, 2 * ChunkSize))
        << "every byte must still land, whichever descriptor carried it";
}

TEST(AsyncIoWorker, Direct_Only_When_Congruent)
{
    // The destination must be page aligned AND in step with the file offset. Reading from offset 0
    // into an aligned address gives both.
    std::vector<char> raw(2 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    {
        Fixture fixture({ ChunkSize });
        Driver driver(Strategy::IoUringDirect);

        // Point the range at the aligned address, reading from file offset 0.
        fixture.request[0].ranges[0].dst = aligned;

        driver.execute(fixture.workload());
        ASSERT_EQ(driver.engine->staged_count(), 1u);

        const auto id = driver.engine->staged().front();
        EXPECT_TRUE(driver.engine->request(id).file.direct)
            << "offset 0 into an aligned address is congruent, so this must be direct";
    }

    {
        Fixture fixture({ ChunkSize });
        Driver driver(Strategy::IoUringDirect);

        // One byte along. Still a perfectly good address, and now out of step with the file.
        fixture.request[0].ranges[0].dst = aligned + 1;

        driver.execute(fixture.workload());
        ASSERT_EQ(driver.engine->staged_count(), 1u);

        const auto id = driver.engine->staged().front();
        EXPECT_FALSE(driver.engine->request(id).file.direct)
            << "not congruent, so no part of the file could be read directly - buffered instead";
    }
}

// A buffered strategy never opens direct, whatever the addresses happen to be.
TEST(AsyncIoWorker, Buffered_Strategy_Never_Opens_Direct)
{
    std::vector<char> raw(2 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    Fixture fixture({ ChunkSize });
    Driver driver(Strategy::IoUringBuffered);

    fixture.request[0].ranges[0].dst = aligned;   // congruent, and still must be buffered

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    const auto id = driver.engine->staged().front();
    EXPECT_FALSE(driver.engine->request(id).file.direct);
}

// The case edge bouncing exists for: a region that does not start on a block boundary.
//
// The first pass cannot be issued as asked - its offset is not a block multiple - so it reads the
// whole block into scratch and copies out the part that was wanted. The mock fills from the ABSOLUTE
// file offset, so the bytes prove the copy came from the right place.
TEST(AsyncIoWorker, Direct_Bounces_A_Partial_Head)
{
    constexpr size_t Block = 4096;
    constexpr size_t Start = 1000;   // 1000 bytes into a block

    // A destination whose remainder matches the file offset - congruent, so direct is possible.
    std::vector<char> raw(4 * ChunkSize + 2 * Block);
    char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);
    char * const dst = base + Start;

    Fixture fixture({ ChunkSize }, 1, Start);
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    // Two chunks, because this fixture's chunk size equals the block: the range crosses a chunk
    // boundary at 4096. The FIRST is the one with the partial head.
    ASSERT_EQ(driver.engine->staged_count(), 2u);
    const auto id = driver.engine->staged().front();

    // What the kernel was actually asked for: rounded down, one whole block, into scratch.
    const auto & staged = driver.engine->request(id);
    EXPECT_TRUE(staged.file.direct);
    EXPECT_EQ(staged.offset, 0u) << "rounded down to the block below 1000";
    EXPECT_EQ(staged.bytesize, Block);
    EXPECT_NE(staged.buffer, dst) << "a bounced pass must not read into the destination";
    EXPECT_EQ(reinterpret_cast<uintptr_t>(staged.buffer) % Block, 0u) << "scratch must be aligned";

    // Walk it to completion. A partial region takes at most three passes - head, middle, tail - and
    // extra rounds are harmless because nothing is left staged.
    for (int round = 0; round < 4; ++round)
    {
        driver.issue();
        driver.engine->complete_all();
        driver.route();
    }

    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);

    // The bytes the caller asked for, from the offset it asked for.
    const std::vector<char> got(dst, dst + ChunkSize);
    EXPECT_EQ(got, fixture.expected_at(Start, ChunkSize));
}

// A head pass that does NOT finish the chunk. This is what separates recording the WANTED bytes from
// recording what the kernel returned.
//
// With a 512-byte block, a chunk starting 1000 bytes in has only 24 useful bytes in its first block.
// The kernel returns 512. Recording 512 would move the cursor 488 bytes too far, and those bytes would
// never be read - no error anywhere, just wrong data.
TEST(AsyncIoWorker, Bounced_Head_Advances_By_The_Wanted_Bytes)
{
    constexpr size_t Block = 512;
    constexpr size_t Start = 1000;

    std::vector<char> raw(4 * ChunkSize + 2 * Block);
    char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);
    char * const dst = base + (Start % Block);   // congruent for THIS block size

    Fixture fixture({ ChunkSize }, 1, Start);
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    const auto first = driver.engine->staged().front();
    const auto & staged = driver.engine->request(first);
    EXPECT_EQ(staged.bytesize, Block) << "one block, however much of it is wanted";
    EXPECT_EQ(staged.offset, Start - (Start % Block));

    // Several passes: the head yields 24 bytes, then whole blocks, then a tail.
    for (int round = 0; round < 12; ++round)
    {
        driver.issue();
        driver.engine->complete_all();
        driver.route();
    }

    EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);

    // Every byte, from the right place. A cursor that ran ahead would leave a hole here.
    EXPECT_EQ(std::vector<char>(dst, dst + ChunkSize), fixture.expected_at(Start, ChunkSize));
}

// A pass that starts on a block boundary with at least a block to read goes STRAIGHT into the
// destination. This is every chunk in the middle of a region, and it is why the cost is 0.1% rather
// than everything.
TEST(AsyncIoWorker, Direct_Middle_Is_Not_Bounced)
{
    constexpr size_t Block = 4096;

    std::vector<char> raw(4 * ChunkSize + Block);
    char * const dst = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);

    Fixture fixture({ ChunkSize }, 1, 0);   // starts on a boundary, and ChunkSize is a block multiple
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    ASSERT_EQ(driver.engine->staged_count(), 1u);
    const auto id = driver.engine->staged().front();
    const auto & staged = driver.engine->request(id);

    EXPECT_TRUE(staged.file.direct);
    EXPECT_EQ(staged.buffer, dst) << "nothing to bounce, so read into the destination itself";
    EXPECT_EQ(staged.offset, 0u);
    EXPECT_EQ(staged.bytesize, ChunkSize);

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);
    EXPECT_EQ(std::vector<char>(dst, dst + ChunkSize), fixture.expected_at(0, ChunkSize));
}

// Scratch buffers must come back. A leak drains the pool, and every later read silently loses the
// direct path - a slowdown with no error anywhere.
TEST(AsyncIoWorker, Scratch_Is_Returned)
{
    constexpr size_t Block = 4096;
    constexpr size_t Start = 500;

    std::vector<char> raw(4 * ChunkSize + 2 * Block);
    char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);

    // The pool holds one buffer per in-flight read, so it is sized to the queue depth. A DEPTH OF 2
    // makes a leak show up almost at once: lose one buffer per region and the third region has none,
    // and a read with no scratch is failed rather than silently made buffered. The depth reaches the
    // worker through the Driver - the environment variable the fixture sets does not.
    Driver driver(Strategy::IoUringDirect, Block, std::nullopt, 2 /* depth, so 2 scratch buffers */);

    for (int i = 0; i < 8; ++i)
    {
        Fixture fixture({ ChunkSize }, 1, Start);
        fixture.request[0].ranges[0].dst = base + Start;

        driver.execute(fixture.workload());

        for (int round = 0; round < 8; ++round)
        {
            driver.issue();
            driver.engine->complete_all();
            driver.route();
        }

        EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success)
            << "region " << i << " failed - the pool has probably been drained by a leak";
    }
}

// A region of consecutive ranges bounces AT MOST TWICE, however long it is: once for the partial
// block at the start, once for the partial block at the end. Everything between starts and ends on a
// block boundary, so it is read straight into the destination.
//
// This is the whole cost argument. If it were one bounce per chunk, a 40 GB model would copy several
// percent of itself instead of about 0.1%.
TEST(AsyncIoWorker, A_Region_Bounces_At_Most_Twice)
{
    constexpr size_t Block = 4096;
    constexpr size_t Start = 1000;          // partial block at the start
    constexpr size_t Size = 3 * ChunkSize + 1096;   // and a partial block at the end

    std::vector<char> raw(Size + 4 * Block);
    char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);
    char * const dst = base + Start;        // congruent with the file offset

    Fixture fixture({ Size }, 1, Start);
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    for (int round = 0; round < 10; ++round)
    {
        driver.issue();
        driver.engine->complete_all();
        driver.route();
    }

    EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);

    // BYTES COPIED, not passes. A pass that copies 24 bytes and one that copies 4096 are not the same
    // cost, and the cost is what the design's "about 0.1%" claims.
    //
    // The bound is per REGION, not per chunk: at most one partial block at each end, so at most two
    // blocks whatever the region's length. A region twice as long copies exactly the same amount.
    EXPECT_LE(driver.worker_bounced_bytes(), 2 * Block)
        << "a region must copy at most one partial block at each end";
    EXPECT_GT(driver.worker_bounced_bytes(), 0u) << "this region has partial blocks, so it must copy some";

    // And the middle really did go straight to the destination, rather than being copied cheaply.
    unsigned direct_into_destination = 0;
    for (const auto & request : driver.engine->history())
    {
        if (request.buffer >= dst && request.buffer < dst + Size)
        {
            ++direct_into_destination;
        }
    }
    EXPECT_GT(direct_into_destination, 0u) << "the middle must go straight into the destination";

    // And the data is still right, which is what makes the count worth having.
    EXPECT_EQ(std::vector<char>(dst, dst + Size), fixture.expected_at(Start, Size));
}

// The bound is per REGION, so a longer region copies the SAME amount, not more. That is the whole
// claim behind "about 0.1%": the cost is fixed per region while the bytes read grow.
TEST(AsyncIoWorker, Copied_Bytes_Do_Not_Grow_With_The_Region)
{
    constexpr size_t Block = 4096;
    constexpr size_t Start = 1000;

    const auto copied_for = [](size_t size, size_t start) -> size_t
    {
        std::vector<char> raw(size + 4 * Block);
        char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);
        char * const dst = base + start;

        Fixture fixture({ size }, 1, start);
        fixture.request[0].ranges[0].dst = dst;

        Driver driver(Strategy::IoUringDirect, Block);
        driver.execute(fixture.workload());

        for (int round = 0; round < 40; ++round)
        {
            driver.issue();
            driver.engine->complete_all();
            driver.route();
        }

        EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);
        EXPECT_EQ(std::vector<char>(dst, dst + size), fixture.expected_at(start, size));

        return driver.worker_bounced_bytes();
    };

    const size_t small = copied_for(2 * ChunkSize + 1096, Start);
    const size_t large = copied_for(16 * ChunkSize + 1096, Start);

    EXPECT_EQ(small, large) << "eight times the bytes read, and the same bytes copied";
    EXPECT_LE(large, 2 * Block);
}

// The warning fires when direct reads have stopped paying. There is no error for that case - the
// reads all succeed - so this line is the only signal, and a test should prove it appears.
//
// A non-congruent destination is refused direct and read buffered, so it copies nothing. To reach the
// warning the reads must be direct AND copying a lot, which is what a tiny block plus a region full of
// partial edges produces.
TEST(AsyncIoWorker, Bouncing_Is_Counted_Against_Bytes_Read)
{
    constexpr size_t Block = 4096;
    constexpr size_t Start = 1000;
    constexpr size_t Size = 2 * ChunkSize + 1096;

    std::vector<char> raw(Size + 4 * Block);
    char * const base = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);
    char * const dst = base + Start;

    Fixture fixture({ Size }, 1, Start);
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    for (int round = 0; round < 12; ++round)
    {
        driver.issue();
        driver.engine->complete_all();
        driver.route();
    }

    EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);

    // Both numbers are needed to judge anything. Copied bytes alone cannot say whether that is a lot.
    EXPECT_EQ(driver.worker_bytes_read(), Size) << "every byte the caller asked for was delivered";
    EXPECT_LE(driver.worker_bounced_bytes(), 2 * Block);
    EXPECT_LT(driver.worker_bounced_bytes(), driver.worker_bytes_read())
        << "copying more than was read would mean something is counted twice";
}

// A region that starts AND ends on a block boundary bounces not at all.
TEST(AsyncIoWorker, An_Aligned_Region_Never_Bounces)
{
    constexpr size_t Block = 4096;
    constexpr size_t Size = 3 * ChunkSize;

    std::vector<char> raw(Size + Block);
    char * const dst = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Block);

    Fixture fixture({ Size }, 1, 0);
    fixture.request[0].ranges[0].dst = dst;

    Driver driver(Strategy::IoUringDirect, Block);
    driver.execute(fixture.workload());

    for (int round = 0; round < 10; ++round)
    {
        driver.issue();
        driver.engine->complete_all();
        driver.route();
    }

    EXPECT_EQ(drain_responses(*fixture.responder, 1).front().ret, common::ResponseCode::Success);

    EXPECT_EQ(driver.worker_bounced_bytes(), 0u)
        << "an aligned region has no partial block, so not one byte should be copied";

    EXPECT_EQ(std::vector<char>(dst, dst + Size), fixture.expected_at(0, Size));
}

// Teardown must not report a range while the kernel still holds its destination: a response promises
// nothing will write there again, and under the Python ring that buffer goes straight to the next
// submission. So stopping with reads ISSUED has to wait for them, not abandon them.
TEST(AsyncIoWorker, Stop_Waits_For_Reads_In_Flight)
{
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    driver.issue();
    ASSERT_EQ(driver.engine->in_flight_count(), 3u) << "three reads the kernel now owns";

    // One completion per wait, as a kernel would hand them over - so the drain has to go round more
    // than once and cannot succeed by accident.
    driver.engine->set_auto_complete_on_wait(1);

    driver.stopped = true;
    driver.route();

    // The assertion that matters. Reporting with reads outstanding would leave these non-zero.
    EXPECT_EQ(driver.engine->in_flight_count(), 0u)
        << "teardown returned while the kernel still held destinations";

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::FinishedError);
    }
}

// One descriptor per batch however many chunks it has, released when the workload ends.
TEST(AsyncIoWorker, Fd_Opened_Once_And_Closed_At_Finalize)
{
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize });   // three chunks, one file
    Driver driver;

    const auto before = open_fds_on(fixture.file.path);

    driver.execute(fixture.workload());
    EXPECT_EQ(open_fds_on(fixture.file.path), before + 1) << "three chunks must share one descriptor";

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    drain_responses(*fixture.responder, 3);
    EXPECT_EQ(open_fds_on(fixture.file.path), before) << "descriptor leaked past the last response";
}

// Waiting with nothing issued waits on an empty ring for a completion that will never arrive. Staged
// is not issued, so the count that decides this is the issued one.
TEST(AsyncIoWorker, Does_Not_Block_With_Nothing_Issued)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());

    // Staged but never flushed - so nothing is in flight.
    driver.engine->set_flush_stalled(true);
    driver.issue();

    ASSERT_GT(driver.engine->waits(), 0u);
    EXPECT_EQ(driver.engine->last_wait_mode(), WaitMode::NonBlocking)
        << "blocking here waits for a completion that cannot come";
}

// Having reads in flight is not a reason to stop. A window with room still has work to give, so the
// thread should go back and submit rather than sleep on io_getevents.
//
// Blocking whenever anything was outstanding cost exactly that: with a depth of 64 and five reads
// issued, the thread parked instead of filling the other fifty-nine. It happens on every workload's
// ramp-up. fio, on the same engine and one thread, waits only once in-flight reaches the target
// depth - and reaches 17 GB/s on a mount where we reached 11.7.
//
// Pinned because nothing else would notice it regressing: the same reads are issued and the same
// bytes arrive either way, and the cost is only a slower run.
TEST(AsyncIoWorker, Blocks_Once_Nothing_Is_Left_To_Stage)
{
    // One chunk against a depth of 3 (the floor): the read is issued, the window still has room,
    // and the queue is now EMPTY. There is nothing to go back and submit, so the only thing left is
    // the completion - and waiting for it is what this thread should do.
    //
    // Not blocking here was a busy loop: try_pop, an empty resume_waiting, a flush that returns at
    // once and a scan of an empty completion ring, at a full core until the read landed. It cost no
    // throughput, because the spin reaps the moment the completion arrives, but it burned a core on
    // every workload's tail - once per process on a node running one process per GPU.
    //
    // The window having room is NOT the question. What matters is whether anything can be staged.
    Fixture fixture({ ChunkSize });
    Driver driver(Strategy::IoUringBuffered, 4096, std::nullopt, 1 /* depth -> floors at 3 */);

    driver.execute(fixture.workload());
    driver.issue();

    ASSERT_EQ(driver.engine->depth(), 3u) << "this test needs room left in the window";
    EXPECT_EQ(driver.engine->last_wait_mode(), WaitMode::Block)
        << "nothing left to stage and a read outstanding - waiting is all there is to do";
}

// And once the window IS full there is nothing else to do, so blocking is right - and bounded, or a
// stopped worker would never notice.
TEST(AsyncIoWorker, Blocks_Once_The_Window_Is_Full)
{
    Fixture fixture({ ChunkSize, ChunkSize, ChunkSize });
    Driver driver(Strategy::IoUringBuffered, 4096, std::nullopt, 1 /* depth -> floors at 3 */);

    driver.execute(fixture.workload());
    driver.issue();

    ASSERT_EQ(driver.engine->depth(), 3u);
    EXPECT_EQ(driver.engine->last_wait_mode(), WaitMode::Block)
        << "with the window full there is no more to submit, so waiting is the only move";
    EXPECT_GT(driver.engine->last_wait_timeout_ms(), 0u) << "an unbounded wait has no way to notice stopped";
}

// A worker that started with no measurement adopts one a later submission carries.
//
// The case is a long-lived streamer - checkpoint restore - whose first submission could probe nothing,
// because every path was missing or unreadable. Without adoption it would keep the provisional block
// for the life of the process.
//
// The destination is congruent at 4096 and NOT at the provisional MaxProbeBlock, so the two answers
// differ: refused direct before adoption, read direct after it.
TEST(AsyncIoWorker, A_Measured_Block_Is_Adopted_When_The_Engine_Can_Serve_It)
{
    std::vector<char> raw(3 * posix_io::MaxProbeBlock);
    char * const at_block = raw.data()
                          + ((-reinterpret_cast<uintptr_t>(raw.data())) % posix_io::MaxProbeBlock)
                          + ChunkSize;   // 4096-aligned, deliberately NOT MaxProbeBlock-aligned

    Fixture fixture({ ChunkSize });
    // No mount measurement, so the worker starts provisional; the engine still advertises 4096.
    Driver driver(Strategy::IoUringDirect, ChunkSize, 0);

    fixture.request[0].ranges[0].dst = at_block;

    auto workload = fixture.workload();
    workload.direct_block = ChunkSize;   // what a later submission measured

    driver.execute(std::move(workload));
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    const auto staged = driver.engine->staged().front();
    EXPECT_TRUE(driver.engine->request(staged).file.direct)
        << "after adopting 4096 this destination is congruent, so the read must be direct";
}

// A measured block LARGER than the engine was built for is refused.
//
// The scratch pool is sized and aligned once, in capacity(), to the block in force then. A bounced
// pass reads a whole block into one of its buffers, so adopting a larger block would have the kernel
// write past the end of one.
//
// The old code adopted it unconditionally, arguing that the provisional value is the ladder's top rung
// so a measurement could only shrink. That covers the ladder and not statx, which reports whatever the
// filesystem says.
TEST(AsyncIoWorker, A_Block_Larger_Than_The_Scratch_Buffers_Is_Refused)
{
    constexpr size_t Reported = 2 * posix_io::MaxProbeBlock;

    // Aligned to the REPORTED block, not just the provisional one. Reading from offset 0, that makes
    // the destination congruent either way - so if the larger block were adopted, the pass really
    // would be planned at it and really would read into a scratch buffer half its size. Aligning only
    // to MaxProbeBlock would break congruence at the larger block and send the file to a buffered
    // read, which passes this test without ever demonstrating the overflow.
    std::vector<char> raw(3 * Reported);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % Reported);

    Fixture fixture({ ChunkSize });
    // Provisional at MaxProbeBlock, which is also what the engine advertises - so the setup agrees
    // with itself and the only variable is the block the workload reports.
    Driver driver(Strategy::IoUringDirect, posix_io::MaxProbeBlock, 0);

    fixture.request[0].ranges[0].dst = aligned;

    auto workload = fixture.workload();
    workload.direct_block = Reported;   // more than the scratch buffers hold

    driver.execute(std::move(workload));
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    // The chunk is smaller than a block, so this is the tail case: one whole block into scratch. Its
    // size is the block actually in force, which is what makes the refusal observable - and the size
    // the kernel would have written into a buffer of MaxProbeBlock bytes.
    const auto staged = driver.engine->staged().front();
    EXPECT_TRUE(driver.engine->request(staged).file.direct)
        << "the setup must produce a DIRECT read, or the bounce never happens and this proves nothing";
    EXPECT_EQ(driver.engine->request(staged).bytesize, posix_io::MaxProbeBlock)
        << "the pass was planned at the reported block, which is larger than the scratch buffer it"
        << " reads into";
}

// An engine that failed mid-run is never used again, and later submissions are answered rather than
// staged into it.
//
// io_uring_submit and io_getevents failing with something that is not backpressure are the only ways
// here, and neither recovers. Retrying would also be unsafe: requests staged before the failure are
// neither issued nor dropped, and they hold descriptor numbers finalize() has since closed - which the
// next open takes straight back.
TEST(AsyncIoWorker, A_Dead_Engine_Is_Not_Reused)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    // The engine's ring is gone. Nothing staged in it will ever be issued.
    driver.engine->set_flush_result(common::ResponseCode::FsAsyncEngineError);
    driver.issue();

    const auto first = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(first.size(), 1u);
    EXPECT_EQ(first[0].ret, common::ResponseCode::FsAsyncEngineError)
        << "the in-flight submission is failed with the engine's own code, not UnknownError";

    // A second submission arrives after the failure. It must be answered, and it must not reach the
    // engine - staging into a ring that is never flushed again would leave it holding the caller's
    // buffers for good.
    const auto staged_before = driver.engine->history().size();

    Fixture second({ ChunkSize });
    driver.execute(second.workload());

    EXPECT_EQ(driver.engine->history().size(), staged_before)
        << "a workload was staged into an engine that has already failed";

    const auto answers = drain_responses(*second.responder, 1);
    ASSERT_EQ(answers.size(), 1u) << "a submission after the failure must still be answered";
    EXPECT_EQ(answers[0].ret, common::ResponseCode::FsAsyncEngineError);
}

// Shutdown is not a failure, so it must not mark the engine dead - there is nothing left to protect,
// and the code the caller sees has to stay FinishedError.
TEST(AsyncIoWorker, Stopping_Reports_Finished_Rather_Than_An_Engine_Failure)
{
    Fixture fixture({ ChunkSize });
    Driver driver;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    driver.stopped = true;
    driver.issue();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses[0].ret, common::ResponseCode::FinishedError);
}

// A failed reopen fails the FILE, not the whole submission.
//
// The kernel refuses a direct read, so the worker reopens the file buffered - and that open can fail
// for reasons that are entirely the environment's: the file was unlinked since, descriptors ran out,
// NFS went stale, permissions changed.
//
// It used to fall through and map the original EINVAL against a still-direct file. is_internal_error
// calls that ours, so it became UnknownError - the one code that tells a caller to abort everything
// and treat it as a bug in the streamer. For a file somebody deleted mid-read.
TEST(AsyncIoWorker, A_Failed_Reopen_Fails_Only_That_File)
{
    std::vector<char> raw(2 * ChunkSize + 4096);
    char * const aligned = raw.data() + ((-reinterpret_cast<uintptr_t>(raw.data())) % 4096);

    Fixture fixture({ ChunkSize });
    Driver driver(Strategy::IoUringDirect);

    fixture.request[0].ranges[0].dst = aligned;

    driver.execute(fixture.workload());
    ASSERT_EQ(driver.engine->staged_count(), 1u);

    const auto first = driver.engine->staged().front();
    ASSERT_TRUE(driver.engine->request(first).file.direct) << "the setup must produce a DIRECT read";

    driver.issue();

    // The file disappears between the direct open and the completion, so the buffered reopen cannot
    // succeed. This is the case the old code called an internal error.
    ASSERT_EQ(::unlink(fixture.file.path.c_str()), 0);

    driver.engine->fail(first, EINVAL);
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u);
    EXPECT_EQ(responses[0].ret, common::ResponseCode::FileAccessError)
        << "a file that vanished is this file's failure; UnknownError would end the whole submission";
}

// An engine that could never be built is reported like one that died later, not as an internal error.
//
// The two are the same thing to a caller: this mount is not read asynchronously, and the synchronous
// pool serves it. UnknownError would say something else entirely - abort every submission and restart
// the streamer - for a condition with a working fallback.
TEST(AsyncIoWorker, An_Engine_That_Cannot_Be_Built_Is_Not_An_Internal_Error)
{
    Fixture fixture({ ChunkSize });

    bool told = false;
    AsyncIoWorker worker(Strategy::IoUringBuffered, 4096, Config::default_fs_async_queue_depth,
                         [](Strategy, const posix_io::AsyncIoConfig &) -> std::unique_ptr<posix_io::IoEngine>
                         {
                             return nullptr;   // this host cannot serve the strategy it was given
                         },
                         [&told]() { told = true; });

    std::atomic<bool> stopped{ false };
    worker.execute(fixture.workload(), stopped);

    const auto responses = drain_responses(*fixture.responder, 1);
    ASSERT_EQ(responses.size(), 1u) << "a workload that never got a window must still be answered";
    EXPECT_EQ(responses[0].ret, common::ResponseCode::FsAsyncEngineError);

    EXPECT_TRUE(told) << "the streamer must learn the mount is dead, or it keeps routing here";
}

// --- staging buffer sizing -------------------------------------------------------------------------

// THE PROPERTY, not the formula: whatever offset the file gives us, the rounded read must fit.
//
// A direct read starts at the block below the chunk's offset and ends at the block above its last
// byte. The head can be anything from 0 to block - 1, and the tail then rounds up from there, so the
// two together are what the buffer has to cover. Asserting `chunk + 2 * block` instead would only
// restate the implementation and would pass if both were wrong in the same way.
//
// A chunk size that is NOT a block multiple, so the tail rounds as well as the head.
TEST(StagingBytesize, Holds_The_Rounded_Read_At_Every_Head)
{
    constexpr size_t Block = 4096;
    constexpr size_t Chunk = 8 * Block + 123;

    const size_t capacity = staging_bytesize(Chunk, Block, true /* direct */);

    for (size_t head = 0; head < Block; ++head)
    {
        const size_t rounded = ((head + Chunk + Block - 1) / Block) * Block;

        // ASSERT, so a buffer that is short stops at the first head it fails on. EXPECT would print
        // one line per head below the block size, which is thousands of them for one mistake.
        ASSERT_LE(rounded, capacity)
            << "a chunk at head " << head << " would read " << rounded << " bytes into a buffer of "
            << capacity;
    }
}

// A buffered read is issued exactly as asked, so padding it would pin memory nothing can use.
TEST(StagingBytesize, A_Buffered_Read_Needs_No_Room)
{
    EXPECT_EQ(staging_bytesize(8192, 4096, false /* direct */), 8192u);
}

// The block is a per-mount measurement, so the room has to follow it rather than a fixed number.
TEST(StagingBytesize, The_Room_Follows_The_Block)
{
    const size_t small = staging_bytesize(8192, 512, true /* direct */);
    const size_t large = staging_bytesize(8192, 65536, true /* direct */);

    EXPECT_GT(large, small) << "a mount with a larger block needs more room, not the same";
}

// --- reads_through_staging -----------------------------------------------------------------------

// The caller's own memory, so the read goes there and the router must ask whether it is congruent.
TEST(ReadsThroughStaging, A_Host_Destination_Is_Read_Into_Directly)
{
    EXPECT_FALSE(reads_through_staging(common::Device::host()));
}

// Pinned host memory of ours, copied to the device afterwards. The pointer in the request is device
// memory this read never touches, so congruence must NOT be asked of it.
TEST(ReadsThroughStaging, A_Cuda_Destination_Is_Staged)
{
    EXPECT_TRUE(reads_through_staging(common::Device::cuda(0)));
    EXPECT_TRUE(reads_through_staging(common::Device::cuda(3)));
}

// A type the C header publishes and this rule was never taught. Nothing in the build warns about it
// (no -Wall), so the only protection is the answer it gives.
//
// Staging is the safe one. Reading directly would make the router ask congruence of a pointer the
// host may not be able to write, and the synchronous reader would then pread into it.
TEST(ReadsThroughStaging, An_Unknown_Type_Is_Staged)
{
    const auto unknown = static_cast<common::DeviceType>(4242);

    EXPECT_TRUE(reads_through_staging(common::Device{ unknown, 0 }));
}

// --- device destinations -------------------------------------------------------------------------

namespace
{

// A worker with a real DeviceWriter over a MockDevice, so the copy path runs without a driver.
struct DeviceDriver : Driver
{
    // `strategy` is last so the positional calls above it keep working. It defaults to buffered
    // because most of these tests are about the copy, not the read - the direct ones name it.
    explicit DeviceDriver(std::shared_ptr<device::MockBackend> mock,
                          unsigned depth = Config::default_fs_async_queue_depth,
                          bool register_buffers = false,
                          Strategy strategy = Strategy::IoUringBuffered,
                          std::optional<size_t> mount_block = std::nullopt) :
        Driver(strategy, 4096, mount_block, depth,
               std::make_shared<DeviceWriter>([mock](common::DeviceType) -> DeviceWriter::BackendFactory { return [mock]() { return mock; }; }),
               register_buffers),
        backend(std::move(mock))
    {}

    // A copy lands on the StreamWaiter's thread, so the worker needs another turn to account it. The
    // pool gives it one because idle() is false while a copy is outstanding; here that loop is
    // explicit, and bounded so a missing completion fails rather than hangs.
    void settle()
    {
        for (unsigned i = 0; i < 500 && !worker.idle(); ++i)
        {
            worker.drain(stopped);
        }
        EXPECT_TRUE(worker.idle()) << "a copy was never accounted";
    }

    std::shared_ptr<device::MockBackend> backend;
};

} // namespace

// A HOST READ OFFERS NO REGISTRATION, even from a worker that is fully able to register.
//
// This is the CPU-caller guarantee: registration belongs to the device path, where the buffer offered
// is a staging slab. A host read has none, so registration_for() returns a default Registration, the
// engine short-circuits on it and uses the ordinary read opcode.
//
// DRIVEN THROUGH DeviceDriver, with registration ON, and both matter. A plain Driver has no
// DeviceWriter, so registration_for() returns early on `_device_out == nullptr`; with registration off
// it returns earlier still. Either way this would assert nothing at all.
TEST(AsyncIoWorkerDevice, A_Host_Read_Offers_No_Registration)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, true /* register_buffers */);

    driver.execute(fixture.workload());   // host destination

    ASSERT_GT(driver.engine->staged_count(), 0u) << "nothing was staged, so nothing was offered";

    EXPECT_FALSE(driver.engine->last_registration().valid())
        << "a host destination offered a registration - the CPU read path must stay unregistered";

    driver.issue();
    driver.engine->complete_all();
    driver.route();
}

// THE COUNTERPART to A_Host_Read_Offers_No_Registration. Without this one that test could pass simply
// because nothing ever records a registration, which would make it prove nothing.
TEST(AsyncIoWorkerDevice, A_Device_Read_Offers_Its_Staging_Slab)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, true /* register_buffers */);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    ASSERT_GT(driver.engine->staged_count(), 0u) << "nothing was staged, so nothing was offered";

    const auto registration = driver.engine->last_registration();
    EXPECT_TRUE(registration.valid()) << "a device read staged without offering its slab";
    EXPECT_GT(registration.bytesize, 0u);

    driver.issue();
    driver.engine->complete_all();
    driver.route();
    driver.settle();
}

// A DEVICE READ IS RETRIED LIKE A HOST ONE, and the pool does not grow while it happens.
//
// WHAT THIS DOES NOT PROVE: that the retry keeps the same pinned buffer rather than returning it and
// taking another. It cannot. stage_pending() runs on this same thread immediately after, so nothing
// can take a returned buffer in between - the copy thread only gives them back. A release and a
// retake are indistinguishable from holding, and staging_buffers() counts what the pool has
// ALLOCATED, which never shrinks either way.
//
// The code does hold it, via `if (!entry->staging.valid())` in stage_pending, and that is where to
// look. This test pins the part that is observable: the chunk keeps being re-issued, the counter
// follows, and the ranges still arrive.
TEST(AsyncIoWorkerDevice, A_Device_Read_Is_Retried_And_Still_Answered)
{
    constexpr unsigned Window = 2;
    constexpr unsigned Interruptions = 32;

    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock, Window);

    driver.execute(fixture.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto pool = driver.worker.staging_buffers();
    ASSERT_GT(pool, 0u) << "a device read must have taken a staging buffer";

    // Many more interruptions than the pool holds buffers.
    for (unsigned i = 0; i < Interruptions; ++i)
    {
        ASSERT_FALSE(driver.engine->in_flight().empty())
            << "the chunk stopped being re-issued after " << i << " interruptions";
        driver.engine->fail(driver.engine->in_flight().front(), 512 /* ERESTARTSYS */);
        driver.route();
        driver.issue();
    }

    EXPECT_EQ(driver.worker.staging_buffers(), pool) << "the pool grew while one chunk was retrying";

    driver.engine->complete_all();
    driver.route();
    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 3);
    ASSERT_EQ(responses.size(), 3u) << "the ranges must still be answered after the retries";
    for (const auto & response : responses)
    {
        EXPECT_EQ(response.ret, common::ResponseCode::Success);
    }

    EXPECT_EQ(driver.worker.counters().transient_retries, Interruptions);
}

// The whole point of the step: a device range is read into pinned host memory and copied from there,
// and the caller is answered only once the copy has landed.
TEST(AsyncIoWorkerDevice, Reads_Into_A_Staging_Buffer_And_Copies)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    ASSERT_EQ(driver.engine->staged_count(), 1u) << "three small ranges pack into one chunk";

    driver.issue();
    driver.engine->complete_all();
    driver.route();
    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
    }

    const auto device = mock->opened(0);
    ASSERT_NE(device, nullptr);
    EXPECT_EQ(device->copies, 1u) << "one chunk, one copy";
    EXPECT_EQ(device->host_allocs, 1u) << "one slab, pinned on the first take";

    // The bytes went through the staging buffer and arrived, in the right order.
    EXPECT_EQ(fixture.got_at(0, 600), fixture.expected_at(0, 600));
}

// A DEVICE READ MUST STAY DIRECT AT AN OFFSET THAT IS NOT A BLOCK MULTIPLE.
//
// The destination here is OURS - a pinned staging buffer the library allocates, reuses across files
// and never hands to the caller. So the read can be placed to suit the file: start at the block
// below the offset and keep the extra bytes, which is what makes the read legal.
//
// The congruence rule the worker applies was written for a destination the CALLER owns, where no
// such placement is allowed. Applied to a staging buffer it refuses every offset that is not a block
// multiple - which is nearly all of them - and the file is read buffered instead.
//
// 1000 is the offset: inside the first block, so every range of this fixture sits in one chunk whose
// head is ragged.
TEST(AsyncIoWorkerDevice, A_Device_Read_At_An_Unaligned_Offset_Is_Still_Direct)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 }, 1 /* concurrency */, 1000 /* start */);
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    const auto ids = driver.engine->staged();
    ASSERT_FALSE(ids.empty()) << "nothing was staged, so there is no read to judge";

    for (const auto id : ids)
    {
        EXPECT_TRUE(driver.engine->request(id).file.direct)
            << "the read fell back to buffered because the file offset is not a block multiple,"
            << " although the destination is a staging buffer we place ourselves";
    }

    driver.issue();
    driver.engine->complete_all();
    driver.route();
    driver.settle();
}

// THE COUNTERPART, and the one that would catch a fix that reads the right bytes into the wrong
// place - or copies the padding to the device instead of the payload.
//
// Reading from the block below the offset puts `offset % block` bytes of padding at the front of the
// staging buffer. The copy to the device must skip exactly those and move only what was asked for.
// Copying from the buffer's base instead would deliver every range shifted by the head: no error,
// no short read, just the wrong bytes - and only for files whose offsets are not block multiples.
TEST(AsyncIoWorkerDevice, A_Device_Read_At_An_Unaligned_Offset_Delivers_The_Right_Bytes)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 }, 1 /* concurrency */, 1000 /* start */);
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    driver.issue();
    driver.engine->complete_all();
    driver.route();
    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
    }

    // got_at indexes the DESTINATION, expected_at builds the pattern for a FILE offset, and the
    // first range reads from 1000 - so these two differ by exactly the head.
    EXPECT_EQ(fixture.got_at(0, 600), fixture.expected_at(1000, 600));
}

// A ROUNDED READ MUST NOT COUNT THE BYTES NOBODY ASKED FOR.
//
// bytes_read() is what the caller was delivered, and it is read beside bounced_bytes() to tell
// whether direct reads are working. A rounded read asks the kernel for whole blocks, so the number it
// reports covers padding at the tail as well.
//
// The offset here is a block boundary, so there is no head and no skip - which is the case that slips
// through a guard written around the skip. It is also the common one: chunk offsets are multiples of
// the chunk size, so only the FIRST chunk of a transfer has a head, while the LAST has a ragged tail.
TEST(AsyncIoWorkerDevice, A_Rounded_Read_Counts_Only_What_Was_Asked_For)
{
    constexpr size_t Asked = 600;   // not a block multiple, so the tail is rounded up to 4096

    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ Asked }, 1 /* concurrency */, 0 /* start - a block boundary */);
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    driver.issue();
    driver.engine->complete_all();   // the mock reports the full length it was asked for
    driver.route();
    driver.settle();

    EXPECT_EQ(driver.worker_bytes_read(), Asked)
        << "the padding the rounded read brought back was counted as bytes delivered";
}

// A CHUNK MUST NOT MOVE INSIDE ITS STAGING BUFFER WHEN THE BLOCK CHANGES UNDER IT.
//
// `_block` is not fixed. A worker that could not measure its mount starts at the provisional
// MaxProbeBlock, and a later submission carrying a measurement lowers it - while chunks of the
// previous submission are still in flight, because execute() returns once the queue is submitted
// rather than once it has landed.
//
// The skip says where this chunk sits inside its buffer. Recomputing it from the live `_block` on a
// resumed pass moves the chunk, strands the bytes the first pass already delivered, and the copy then
// takes whatever was in the buffer instead. Nothing reports it: the read stays legal either way.
//
// THE INVARIANT ASSERTED: the staging buffer mirrors the file one byte for one byte, so between two
// passes the destination must advance by exactly as much as the file offset does. That holds whatever
// the block is, so the test does not depend on working out either skip by hand.
//
// 70000 is the offset because 70000 % 65536 (4464) and 70000 % 4096 (1424) differ - at a smaller
// offset both blocks would give the same skip and the bug would be invisible.
TEST(AsyncIoWorkerDevice, A_Block_Adopted_Mid_Chunk_Does_Not_Move_The_Chunk)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 600 }, 1 /* concurrency */, 70000 /* start */);

    // No mount measurement, so the worker starts at the provisional block; the engine still
    // advertises 4096, which a read aligned to the larger one also satisfies.
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect, 0 /* mount_block */);

    driver.execute(fixture.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto id = driver.in_flight().front();
    const auto first = driver.engine->request(id);
    ASSERT_TRUE(first.file.direct) << "nothing is being tested if the read was not direct";

    // Short, so the chunk has to be re-staged and the second pass must agree with the first.
    // NOT routed yet: in execute() the adoption in enqueue() runs BEFORE drain_batch picks up an
    // outstanding completion, so that is the order the bug needs.
    driver.engine->complete_short(id, 5000);

    // What a later submission measured, lower than the provisional block in force so far.
    auto next = fixture.workload("", common::Device::cuda(0));
    next.direct_block = 4096;
    driver.execute(std::move(next));

    driver.route();

    const auto second = driver.engine->request(id);
    ASSERT_GT(second.offset, first.offset) << "the second pass did not resume further into the file";

    EXPECT_EQ(static_cast<size_t>(second.buffer - first.buffer), second.offset - first.offset)
        << "the chunk moved inside its staging buffer when the block changed, so the bytes the first"
        << " pass delivered are stranded and the copy would read past them";
}

// THE SAME BUG, CHECKED ON THE BYTES RATHER THAN ON THE ADDRESSES.
//
// A_Block_Adopted_Mid_Chunk_Does_Not_Move_The_Chunk asserts that the destination advances with the
// file offset. That is the mechanism. This one asserts what the caller actually receives, so it holds
// whatever the mechanism turns out to be - and silent wrong data is the failure this whole area
// exists to prevent, so it is worth paying for twice.
//
// The second submission reads a DIFFERENT file into a DIFFERENT destination. Its only job is to carry
// the measurement that lowers the block. Reusing the first fixture would re-read the same range into
// the same place and could repair the damage being tested for.
//
// FAILS UNTIL THE COPY SKIPS THE PADDING - the step that makes the host-to-device copy start at
// staging.data + staging_skip. Written now because this is the test that would have caught the
// corruption, and it should be in place before the code it judges.
TEST(AsyncIoWorkerDevice, A_Chunk_Spanning_A_Block_Change_Delivers_The_Right_Bytes)
{
    constexpr size_t Start = 70000;   // 70000 % 65536 and 70000 % 4096 differ
    constexpr size_t Asked = 600;

    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ Asked }, 1 /* concurrency */, Start);
    Fixture carrier({ 100 }, 1 /* concurrency */, 0 /* start */);

    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect, 0 /* mount_block */);

    driver.execute(fixture.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto id = driver.in_flight().front();
    ASSERT_TRUE(driver.engine->request(id).file.direct);

    // Short, so the rest of this chunk is read under whatever block is in force by then.
    driver.engine->complete_short(id, 5000);

    auto next = carrier.workload("", common::Device::cuda(0));
    next.direct_block = 4096;
    driver.execute(std::move(next));

    // Bounded, so a chunk that never finishes fails here rather than hanging.
    for (unsigned turn = 0; turn < 50; ++turn)
    {
        driver.issue();
        if (driver.in_flight().empty())
        {
            break;
        }
        driver.engine->complete_all();
        driver.route();
    }

    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 1);
    EXPECT_EQ(responses.front().ret, common::ResponseCode::Success);

    EXPECT_EQ(fixture.got_at(0, Asked), fixture.expected_at(Start, Asked))
        << "the chunk was assembled from two passes planned under different blocks";
}

// THE SCOPE OF THE RULE: a HOST destination at the same offset must still fall back.
//
// Here the destination is the caller's. We may not read a byte before it or after it, so the read
// cannot be moved onto a block boundary and the file offset decides: 1000 is not a multiple of 4096,
// and no aligned read lands where the caller's bytes have to go.
//
// The destination is aligned ON PURPOSE. With a plain vector this test would pass whatever the fix
// did, because an address that is itself out of step also refuses - and once in every 4096 runs it
// would be congruent by luck and assert the opposite. Aligning it leaves the offset as the only
// reason, which is the reason the test is about.
TEST(AsyncIoWorkerDevice, A_Host_Read_At_An_Unaligned_Offset_Falls_Back)
{
    Fixture fixture({ 100, 200, 300 }, 1 /* concurrency */, 1000 /* start */, 1024UL /* queue depth */,
                    4096 /* destination alignment */);
    Driver driver(Strategy::IoUringDirect, 4096);

    driver.execute(fixture.workload());   // host destination

    const auto ids = driver.engine->staged();
    ASSERT_FALSE(ids.empty()) << "nothing was staged, so there is no read to judge";

    for (const auto id : ids)
    {
        EXPECT_FALSE(driver.engine->request(id).file.direct)
            << "a caller-owned destination was read directly at an offset no aligned read can serve";
    }

    driver.issue();
    driver.engine->complete_all();
    driver.route();

    EXPECT_EQ(fixture.got_at(0, 600), fixture.expected_at(1000, 600));
}

// A ROUNDED READ RUNS PAST THE END OF THE FILE, and the short return that follows is normal.
//
// Reading from the block below the offset also means reading to the block above the end. On the last
// chunk of a file that asks for bytes the file does not have, and the kernel returns only what it
// has. That is NOT the Eof the worker means - "zero further bytes while bytes were still owed" -
// because everything owed did arrive. Only the padding was missing, and nobody wanted it.
//
// Getting this wrong reports a truncated file for a read that completed, so it fails as a missing
// tensor rather than as a bug here.
//
// The mock reports whatever length it was asked for, so the kernel's bound has to be applied by the
// test: no completion may report more bytes than the file holds past its offset.
TEST(AsyncIoWorkerDevice, A_Rounded_Read_Past_The_End_Of_The_File_Still_Succeeds)
{
    constexpr size_t Start = 1000;
    constexpr size_t Total = 600;
    constexpr size_t FileSize = Start + Total;   // what Fixture writes

    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 }, 1 /* concurrency */, Start);
    DeviceDriver driver(mock, Config::default_fs_async_queue_depth, false /* register_buffers */,
                        Strategy::IoUringDirect);

    driver.execute(fixture.workload("", common::Device::cuda(0)));

    // Bounded, so a chunk that never finishes fails here rather than hanging the suite.
    for (unsigned turn = 0; turn < 50; ++turn)
    {
        driver.issue();

        const auto ids = driver.in_flight();
        if (ids.empty())
        {
            break;
        }

        for (const auto id : ids)
        {
            const auto & request = driver.engine->request(id);
            const size_t available = FileSize > request.offset ? FileSize - request.offset : 0;

            if (available >= request.bytesize)
            {
                driver.engine->complete(id);
            }
            else
            {
                driver.engine->complete_short(id, available);
            }
        }

        driver.route();
    }

    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success)
            << "a read that delivered every owed byte was reported as a short file";
    }

    EXPECT_EQ(fixture.got_at(0, Total), fixture.expected_at(Start, Total));
}


// A read that cannot have a buffer WAITS. It used to fail the chunk with UnknownError, because the
// pool was the window and a free window slot therefore promised a free buffer. It no longer does:
// the slot goes back when the read lands, while the buffer stays out until the copy retires. So the
// pool runs dry exactly when the link falls behind storage, and the read must wait for it - not lose
// its ranges over it.
TEST(AsyncIoWorkerDevice, A_Read_Waits_For_A_Buffer_Rather_Than_Failing)
{
    constexpr unsigned Window = 4;
    constexpr unsigned Copies = 1;   // ceiling five, so held copies can starve the reads

    const utils::temp::Env copy_depth("RUNAI_STREAMER_INTERNAL_DEVICE_COPY_DEPTH", static_cast<int>(Copies));

    auto mock = std::make_shared<device::MockBackend>();
    DeviceDriver driver(mock, Window);

    Fixture first({ ChunkSize, ChunkSize, ChunkSize, ChunkSize });
    driver.execute(first.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto ids = driver.in_flight();
    ASSERT_EQ(ids.size(), Window);

    // From here every copy stays in flight, holding its staging buffer.
    mock->opened(0)->hold_copies();

    // All but one read lands. ONE IS LEFT IN FLIGHT ON PURPOSE: with nothing outstanding the worker
    // blocks waiting for a copy to report, which is right against a driver and a deadlock against a
    // mock that is holding them.
    for (unsigned i = 0; i + 1 < ids.size(); ++i)
    {
        driver.engine->complete(ids[i]);
    }
    driver.route();

    // Three buffers are inside copies, one is inside the read still in flight. The pool carves whole
    // slabs, so it may hold up to its ceiling.
    ASSERT_LE(driver.worker.staging_buffers(), Window + Copies);

    // A second submission arrives with almost every buffer held. Three chunks, and at most one buffer
    // to be had.
    Fixture second({ ChunkSize, ChunkSize, ChunkSize });
    driver.execute(second.workload("", common::Device::cuda(0)));

    EXPECT_LE(driver.worker.staging_buffers(), Window + Copies) << "the pool grew past its ceiling";
    EXPECT_GT(driver.worker.waiting_for_a_buffer(), 0u) << "a read with no buffer was not parked";
    EXPECT_FALSE(driver.worker.idle()) << "a parked read must keep the worker busy";

    // And they are parked, not failed: nothing has been answered for them.
    EXPECT_EQ(second.responder->pop(50 /* ms */).ret, common::ResponseCode::TimedOut);

    // The link catches up. Each retiring copy returns a buffer, and each returned buffer takes one
    // parked read off the list.
    mock->opened(0)->release_copies();

    // Bounded, not one turn: a copy reports from the StreamWaiter's thread, so the worker needs as
    // many turns as it takes for those to arrive. drain_copies() then takes one parked read off the
    // list for each buffer that comes back.
    for (unsigned i = 0; i < 500 && driver.worker.waiting_for_a_buffer() > 0; ++i)
    {
        driver.route();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    EXPECT_EQ(driver.worker.waiting_for_a_buffer(), 0u) << "a parked read was never resumed";

    // The resumed reads are staged, not issued - the worker flushes on its next turn. Only now can
    // the worker be expected to settle: until the test completes them, it rightly has work.
    driver.issue();
    driver.engine->complete_all();
    driver.route();
    driver.settle();

    for (const auto & r : drain_responses(*first.responder, 4))
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success) << "first submission";
    }
    for (const auto & r : drain_responses(*second.responder, 3))
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success) << "second submission, the one that waited";
    }

    EXPECT_EQ(second.got_at(0, 3 * ChunkSize), second.expected_at(0, 3 * ChunkSize))
        << "a read that waited for a buffer landed the wrong bytes";
}


// A parked read must be woken by a buffer coming back, HOWEVER it comes back.
//
// A copy that fails still reports, so it wakes one. A copy that cannot be ISSUED does not: write()
// gives the buffer straight back and no completion is ever queued. Waking only on a completion left
// the read parked with a free buffer in the pool and nothing to wake it - and a parked read keeps
// the worker busy, so the pool calls it forever. Not a slow load: a live-lock.
TEST(AsyncIoWorkerDevice, A_Copy_That_Cannot_Be_Issued_Still_Wakes_A_Parked_Read)
{
    constexpr unsigned Window = 4;
    constexpr unsigned Copies = 1;

    const utils::temp::Env copy_depth("RUNAI_STREAMER_INTERNAL_DEVICE_COPY_DEPTH", static_cast<int>(Copies));

    auto mock = std::make_shared<device::MockBackend>();
    DeviceDriver driver(mock, Window);

    Fixture first({ ChunkSize, ChunkSize, ChunkSize, ChunkSize });
    driver.execute(first.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto ids = driver.in_flight();
    ASSERT_EQ(ids.size(), Window);

    // Held copies keep their buffers, which is what empties the pool.
    mock->opened(0)->hold_copies();

    driver.engine->complete(ids[0]);
    driver.engine->complete(ids[1]);
    driver.route();

    // A second submission with the pool nearly empty: some of it has to wait.
    //
    // TWO chunks, because two window slots are free - the two reads that landed. A third would leave
    // execute() looping for a completion that only the test can produce.
    Fixture second({ ChunkSize, ChunkSize });
    driver.execute(second.workload("", common::Device::cuda(0)));

    const auto parked = driver.worker.waiting_for_a_buffer();
    ASSERT_GT(parked, 0u) << "no read was parked, so there is nothing to wake";

    // From here no copy can be issued: it needs an event, and the held copies hold theirs. The next
    // read to land therefore returns its buffer WITHOUT ever queuing a completion.
    mock->opened(0)->fail_event_create_from = 1;

    driver.engine->complete(ids[2]);   // ids[3] stays in flight, so the worker never blocks on a copy

    // Bounded: if nothing wakes the parked reads this ends and FAILS rather than hanging.
    for (unsigned i = 0; i < 200 && driver.worker.waiting_for_a_buffer() >= parked; ++i)
    {
        driver.route();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    EXPECT_LT(driver.worker.waiting_for_a_buffer(), parked)
        << "a buffer came back with no completion behind it, and woke nobody";

    // Let go of everything before the worker is destroyed: a held copy would leave the StreamWaiter
    // asleep inside event_synchronize, and its thread is joined in the destructor.
    mock->opened(0)->fail_event_create_from = 0;
    mock->opened(0)->release_copies();

    for (unsigned i = 0; i < 200; ++i)
    {
        driver.route();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}


// An abort drops every in-flight record, so nothing may be left naming one. A parked read does: it
// holds a request id whose record abort_all() is about to forget, and the worker stays busy while it
// is parked - so the pool calls it again and the retry asserts on a record that is gone.
TEST(AsyncIoWorkerDevice, An_Abort_Leaves_No_Parked_Read_Behind)
{
    constexpr unsigned Window = 4;
    constexpr unsigned Copies = 1;

    const utils::temp::Env copy_depth("RUNAI_STREAMER_INTERNAL_DEVICE_COPY_DEPTH", static_cast<int>(Copies));

    auto mock = std::make_shared<device::MockBackend>();
    DeviceDriver driver(mock, Window);

    Fixture first({ ChunkSize, ChunkSize, ChunkSize, ChunkSize });
    driver.execute(first.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto ids = driver.in_flight();
    ASSERT_EQ(ids.size(), Window);

    mock->opened(0)->hold_copies();

    driver.engine->complete(ids[0]);
    driver.engine->complete(ids[1]);
    driver.route();

    Fixture second({ ChunkSize, ChunkSize });
    driver.execute(second.workload("", common::Device::cuda(0)));

    ASSERT_GT(driver.worker.waiting_for_a_buffer(), 0u) << "no read was parked, so there is nothing to abort";

    // Teardown with a read still parked. The reads in flight are completed first and the copies let
    // go, because abort_all() waits for the kernel to be done with every destination before it
    // reports - unbounded, by design.
    mock->opened(0)->release_copies();
    driver.engine->complete_all();

    // stopped BEFORE the next turn, so the parked reads are still parked when the abort runs: that
    // is the state this is about.
    driver.stopped = true;
    driver.route();

    EXPECT_EQ(driver.worker.waiting_for_a_buffer(), 0u)
        << "a parked read outlived the record it names, and the next turn would assert on it";

    // The next turn is the one that used to die. It must be ordinary.
    EXPECT_NO_THROW(driver.route());

    for (const auto & r : drain_responses(*first.responder, 4))
    {
        EXPECT_NE(r.ret, common::ResponseCode::TimedOut) << "a range was never answered";
    }
    for (const auto & r : drain_responses(*second.responder, 2))
    {
        EXPECT_NE(r.ret, common::ResponseCode::TimedOut) << "a parked range was never answered";
    }
}

// A read that never lands must still answer its ranges, and must give its staging buffer back -
// one lost would shrink the pool for the life of the worker.
TEST(AsyncIoWorkerDevice, A_Failed_Read_Returns_Its_Staging_Buffer)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ ChunkSize, ChunkSize });
    DeviceDriver driver(mock);

    driver.execute(fixture.workload("", common::Device::cuda(0)));
    driver.issue();

    const auto ids = driver.in_flight();
    ASSERT_EQ(ids.size(), 2u);
    driver.engine->fail(ids[0], EIO);
    driver.engine->complete(ids[1]);
    driver.route();
    driver.settle();

    const auto responses = drain_responses(*fixture.responder, 2);
    unsigned failed = 0;
    for (const auto & r : responses)
    {
        failed += (r.ret != common::ResponseCode::Success) ? 1 : 0;
    }
    EXPECT_GT(failed, 0u) << "the failed read was reported";

    const auto device = mock->opened(0);
    EXPECT_EQ(device->copies, 1u) << "only the chunk that landed was copied";

    // Both buffers are back: the pool never grew past the one slab it started with.
    EXPECT_EQ(device->host_allocs, 1u);
}

// A device this host cannot open fails every range of the workload, and nothing is left pinned.
TEST(AsyncIoWorkerDevice, An_Unreachable_Device_Fails_Every_Range)
{
    auto mock = std::make_shared<device::MockBackend>();
    mock->fail_open_device_at = 1;

    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock);

    driver.execute(fixture.workload("", common::Device::cuda(0)));
    driver.issue();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::InvalidDevice);
    }
}

// A host workload must not touch the device path at all - no driver, no pinned memory, no stream.
TEST(AsyncIoWorkerDevice, A_Host_Workload_Touches_No_Device)
{
    auto mock = std::make_shared<device::MockBackend>();
    Fixture fixture({ 100, 200, 300 });
    DeviceDriver driver(mock);

    driver.execute(fixture.workload());
    driver.issue();
    driver.engine->complete_all();
    driver.route();

    const auto responses = drain_responses(*fixture.responder, 3);
    for (const auto & r : responses)
    {
        EXPECT_EQ(r.ret, common::ResponseCode::Success);
    }

    EXPECT_EQ(mock->opens, 0u) << "no device was opened for a host read";
    EXPECT_EQ(fixture.got_at(0, 600), fixture.expected_at(0, 600));
}

}; // namespace runai::llm::streamer::impl
