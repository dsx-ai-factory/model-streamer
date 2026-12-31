/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/pools/backend_pools.h"

#include "streamer/impl/async_io/async_io_settings/async_io_settings.h"

#include <gtest/gtest.h>

#include <sys/sysmacros.h>   // makedev

#include <algorithm>
#include <atomic>
#include <mutex>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "common/response_code/response_code.h"
#include "streamer/impl/config/config/config.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl
{

using Pool = BackendPools::Pool;

namespace
{
// Empty workloads (size() == 0) are a no-op in execute(), so this filesystem worker just exercises lazy
// pool creation/reuse without needing the full batch/reader machinery.
struct RunWorker : utils::Worker<Workload>
{
    void execute(Workload && workload, std::atomic<bool> & stopped) override { workload.execute(stopped); }
    void drain(std::atomic<bool> &) override {}
    bool idle() const override { return true; }
};

std::unique_ptr<utils::Worker<Workload>> run()
{
    return std::make_unique<RunWorker>();
}

// The object-storage pool is a per-worker pool; these tests exercise pool lifecycle, not worker behavior,
// so its factory builds a trivial no-op worker (a real ObjectStorageWorker would build a plugin client from
// the first workload's params). This lets the tests push an empty Workload{} harmlessly.
struct NoopWorker : utils::Worker<Workload>
{
    void execute(Workload &&, std::atomic<bool> &) override {}
    void drain(std::atomic<bool> &) override {}
    bool idle() const override { return true; }
};

// Two factories, because the two are no longer the same type: the filesystem async factory takes the
// mount's measured block, the object-storage one takes nothing.
std::unique_ptr<utils::Worker<Workload>> noop_async_factory(dev_t /* device */, size_t /* block */,
                                                           unsigned /* depth */, bool /* register */,
                                                           bool /* async direct */)
{
    return std::make_unique<NoopWorker>();
}

std::unique_ptr<utils::Worker<Workload>> noop_factory()
{
    return std::make_unique<NoopWorker>();
}
} // namespace

// One mount gets the default number of readers unless asked otherwise - each a thread, a ring and a
// staging pool, sharing the mount's queue depth.
TEST(BackendPools, DefaultWorkersPerMountByDefault)
{
    utils::temp::UnsetEnv workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"));

    std::atomic<unsigned> built{0};
    auto counting = [&](dev_t, size_t, unsigned, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        ++built;
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, counting, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 512, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(built.load(), Config::default_fs_workers_per_process);
}

// RUNAI_STREAMER_FS_WORKERS_PER_MOUNT gives ONE mount several readers. ThreadPool calls the factory
// once per thread, so the count of factory calls IS the worker count - and each of those workers
// owns its own engine, thread and staging pool.
//
// Three, not two: two is also what a second mount would produce, so it cannot tell a second worker
// from a second engine.
TEST(BackendPools, WorkersPerMountBuildsThatManyWorkersForOneMount)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 3UL);

    std::atomic<unsigned> built{0};
    auto counting = [&](dev_t, size_t, unsigned, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        ++built;
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, counting, noop_factory, 2, 3);

    // ONE mount, pushed once. Everything built here belongs to it.
    pools.push_async(makedev(8, 1), 0 /* block */, 512, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(built.load(), 3u) << "one mount must get the configured number of workers";
}

// Each reader budgets its optional descriptors alone against one per-process limit, so a workload
// must carry how many readers its engine runs (AsyncIoWorker::extra_fd_budget divides by it).
TEST(BackendPools, AWorkloadCarriesItsEnginesReaderCount)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 3UL);

    struct RecordingWorker : utils::Worker<Workload>
    {
        explicit RecordingWorker(std::atomic<unsigned> & seen) : seen(seen) {}
        void execute(Workload && w, std::atomic<bool> &) override { seen = w.readers; }
        void drain(std::atomic<bool> &) override {}
        bool idle() const override { return true; }
        std::atomic<unsigned> & seen;
    };

    std::atomic<unsigned> seen{0};
    auto recording = [&](dev_t, size_t, unsigned, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    { return std::make_unique<RecordingWorker>(seen); };

    BackendPools pools(run, recording, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 512, true /* register buffers */, true /* async direct */, Workload{});

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (seen.load() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(seen.load(), 3u) << "three readers share the descriptor budget";
}

// THE DEPTH IS A BUDGET FOR THE MOUNT, SHARED BETWEEN ITS READERS. Handing each the full number
// would multiply the node's in-flight requests by the reader count, which is the one thing the
// node-wide promise rules out.
TEST(BackendPools, TheMountsDepthIsSharedBetweenItsReaders)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);

    std::vector<unsigned> depths;
    std::mutex seen;
    auto recording = [&](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        const auto guard = std::unique_lock<std::mutex>(seen);
        depths.push_back(depth);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 64, true /* register buffers */, true /* async direct */, Workload{});

    ASSERT_EQ(depths.size(), 4u);
    for (const auto depth : depths)
    {
        EXPECT_EQ(depth, 16u) << "64 shared between 4 readers is 16 each, not 64 each";
    }
}

// A GROUP IS NOT A RING. The cap counts groups, and a group now runs one reader per setting - each
// with its own ring and thread, so the number of engines is the groups times their readers.
TEST(BackendPools, ReadersAreCountedSeparatelyFromEngineGroups)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 64, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(pools.async_engines(), 1u) << "one mount, one group";
    EXPECT_EQ(pools.async_readers(), 4u) << "that group runs four readers, each with a ring";
}

// Two mounts at the same depth above the cap share a group, so the groups do not grow but the
// readers do not either - the sharers read through the same four.
TEST(BackendPools, SharedGroupsDoNotAddReaders)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 64, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block */, 64, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(pools.async_engines(), 1u);
    EXPECT_EQ(pools.async_readers(), 4u) << "the second mount shares the first group's readers";
}

// A reader must always have a request it may issue, however many readers share a shallow budget.
TEST(BackendPools, MoreReadersThanTheBudgetFeedsAreReducedToIt)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    std::vector<unsigned> depths;
    std::mutex seen;
    auto recording = [&](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        const auto guard = std::unique_lock<std::mutex>(seen);
        depths.push_back(depth);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);
    pools.push_async(makedev(8, 1), 0 /* block */, 4, true /* register buffers */, true /* async direct */, Workload{});

    // Eight readers on a depth of four would each be raised to MinDepth and put 24 requests in
    // flight where the mount allows 4. The reader count comes down instead.
    ASSERT_EQ(depths.size(), 1u) << "the budget feeds one reader at the engine's minimum, not eight";
    EXPECT_EQ(depths.front(), 4u) << "and that reader gets the whole budget";
}

// The budget a reader is held to is the PROCESS's share, not the node's. Measured against the
// node-wide figure instead, every process would be allowed the whole budget and a node at TP=8
// would issue eight times what the setting names.
TEST(BackendPools, TheBudgetIsDividedBetweenTheProcessesOnTheNode)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 64UL);
    utils::temp::Env processes(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 8UL);

    std::vector<unsigned> depths;
    std::mutex seen;
    auto recording = [&](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        const auto guard = std::unique_lock<std::mutex>(seen);
        depths.push_back(depth);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);
    pools.push_async(makedev(8, 3), 0 /* block */, 64, true /* register buffers */, true /* async direct */, Workload{});

    // 64 asked over 8 processes is 8 each, but this process's share of the depth is 64/8 = 8, which
    // feeds only 8/3 = 2 readers.
    EXPECT_EQ(depths.size(), 2u) << "the node-wide depth must not be read as this process's budget";

    // What the budget actually promises. The recorded value is node wide, so it reaches an engine
    // divided by the same count and floored at MinDepth - which is where the overshoot would appear.
    unsigned in_flight = 0;
    for (const auto depth : depths)
    {
        in_flight += std::max(depth / 8u, AsyncIoSettings::MinDepth);
    }
    EXPECT_LE(in_flight, 64u / 8u) << "this process must not exceed its share of the node-wide budget";
}

// A depth below the engine's minimum cannot be divided at all, and the share still never reaches
// zero - the reader would then have no request it may issue.
TEST(BackendPools, ADepthOfOneStillLeavesAReaderOneRequest)
{
    utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    std::vector<unsigned> depths;
    std::mutex seen;
    auto recording = [&](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        const auto guard = std::unique_lock<std::mutex>(seen);
        depths.push_back(depth);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);
    pools.push_async(makedev(8, 2), 0 /* block */, 1, true /* register buffers */, true /* async direct */, Workload{});

    ASSERT_EQ(depths.size(), 1u);
    EXPECT_EQ(depths.front(), 1u) << "never zero, however small the budget";
}

// The setting is read per ENGINE, not once per process, so a second streamer sees the value it was
// given rather than the first streamer's. A static would make this test depend on which test ran
// first, and would hand a long-lived process a stale answer.
TEST(BackendPools, WorkersPerMountIsReadAgainForEachStreamer)
{
    std::atomic<unsigned> first{0};
    std::atomic<unsigned> second{0};
    auto counting = [](std::atomic<unsigned> & into)
    {
        return [&into](dev_t, size_t, unsigned, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
        {
            ++into;
            return std::make_unique<NoopWorker>();
        };
    };

    {
        utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 2UL);
        BackendPools pools(run, counting(first), noop_factory, 2, 3);
        pools.push_async(makedev(8, 1), 0 /* block */, 512, true, true /* async direct */, Workload{});
    }
    {
        utils::temp::Env workers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);
        BackendPools pools(run, counting(second), noop_factory, 2, 3);
        pools.push_async(makedev(8, 1), 0 /* block */, 512, true, true /* async direct */, Workload{});
    }

    EXPECT_EQ(first.load(), 2u);
    EXPECT_EQ(second.load(), 4u) << "the second streamer read a stale value";
}

// The default is ONE engine per queue depth: the throughput case for splitting is unmeasured, and
// io_uring itself is off by default for the same reason. So a streamer that reads three mounts at one
// depth still builds one engine unless someone raises the variable.
TEST(BackendPools, DefaultsToOneEngineForAllMounts)
{
    utils::temp::UnsetEnv max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"));

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(259, 0), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(pools.async_engines(), 1u) << "the default cap is 1";
}

// The case the per-depth cap exists for: RUNAI_STREAMER_FS_QUEUE_DEPTH="512,nfs=64" with the default
// cap of 1, on a submission that meets two ext4 mounts before the NFS one.
//
// With a single process-wide cap the two ext4 mounts consume every engine and NFS shares one built at
// 512 - the configured 64 never applies, and only the discovery order decides that. Per depth, NFS has
// its own bucket, so it always gets an engine at 64 and the ext4 mounts share with each other, which
// costs them nothing they configured.
TEST(BackendPools, AConfiguredDepthSurvivesTheDiscoveryOrder)
{
    utils::temp::UnsetEnv max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"));
    // These count engines and their binding, so they ask for one reader per mount.
    utils::temp::Env one_reader(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    std::vector<unsigned> built;
    auto recording = [&built](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        built.push_back(depth);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* ext4 */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* ext4 */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(0, 42), 0 /* block: not probed in this test */, 64 /* nfs */, true /* register buffers */, true /* async direct */, Workload{});

    EXPECT_EQ(pools.async_engines(), 2u) << "one engine per depth, not one per process";
    EXPECT_EQ(pools.shared_engine_mounts(), 1u) << "the second ext4 mount shares, the NFS one does not";

    EXPECT_EQ(built, (std::vector<unsigned>{ 512u, 64u }))
        << "an engine must be built at the depth NFS resolved, and only one at 512";
}

// Mounts that disagree about registered buffers must not share an engine, even at the default cap of
// one. Registration is bound into an engine when it is built, so a shared engine would let whichever
// mount arrived first decide for the other - and it pays on some file systems and costs on others, so
// either way round is wrong for somebody.
//
// Reachable with the DEFAULT configuration: a plain RUNAI_STREAMER_FS_QUEUE_DEPTH gives every mount the
// same depth, which before this was the only thing keeping them apart.
TEST(BackendPools, MountsThatDisagreeAboutRegistrationDoNotShareAnEngine)
{
    utils::temp::UnsetEnv max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"));
    // These count engines and their binding, so they ask for one reader per mount.
    utils::temp::Env one_reader(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    std::vector<bool> built;
    auto recording = [&built](dev_t, size_t, unsigned, bool registers, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        built.push_back(registers);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0, 512 /* same depth */, true /* ext4 */, true /* block device */, Workload{});
    pools.push_async(makedev(0, 42), 0, 512 /* same depth */, false /* nfs */, false /* no block device */, Workload{});

    EXPECT_EQ(pools.async_engines(), 2u) << "one engine each, though the depth is the same";
    EXPECT_EQ(built, (std::vector<bool>{ true, false })) << "each engine kept its own mount's answer";
}

// The same for io-wq, which is bound into an engine: mounts that agree on depth and registration but
// not on io-wq must not share one, or the first to arrive would decide for both.
TEST(BackendPools, MountsThatDisagreeAboutIoWqDoNotShareAnEngine)
{
    utils::temp::UnsetEnv max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"));
    // These count engines and their binding, so they ask for one reader per mount.
    utils::temp::Env one_reader(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    std::vector<bool> built;
    auto recording = [&built](dev_t, size_t, unsigned, bool, bool async_direct) -> std::unique_ptr<utils::Worker<Workload>>
    {
        built.push_back(async_direct);
        return std::make_unique<NoopWorker>();
    };

    BackendPools pools(run, recording, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0, 512 /* same depth */, false /* same */, true /* block device */, Workload{});
    pools.push_async(makedev(0, 42), 0, 512 /* same depth */, false /* same */, false /* lustre */, Workload{});
    pools.push_async(makedev(8, 2), 0, 512 /* same depth */, false /* same */, true /* block device */, Workload{});

    EXPECT_EQ(pools.async_engines(), 2u) << "one engine per answer, though depth and registration agree";
    EXPECT_EQ(pools.shared_engine_mounts(), 1u) << "the second block device shares with the first";
    EXPECT_EQ(built, (std::vector<bool>{ true, false })) << "each engine kept its own mount's answer";
}

// The engine count alone would still pass if the workloads went to the wrong engine, so this follows
// the work itself: each engine counts what it ran, and the NFS workload must land on the 64 one.
TEST(BackendPools, WorkloadsRunOnTheEngineOfTheirDepth)
{
    utils::temp::UnsetEnv max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"));
    // These count engines and their binding, so they ask for one reader per mount.
    utils::temp::Env one_reader(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    struct CountingWorker : utils::Worker<Workload>
    {
        explicit CountingWorker(std::atomic<unsigned> & ran) : _ran(ran) {}
        void execute(Workload &&, std::atomic<bool> &) override { ++_ran; }
        void drain(std::atomic<bool> &) override {}
        bool idle() const override { return true; }
        std::atomic<unsigned> & _ran;
    };

    std::atomic<unsigned> ran_at_512{0};
    std::atomic<unsigned> ran_at_64{0};

    auto counting = [&](dev_t, size_t, unsigned depth, bool, bool) -> std::unique_ptr<utils::Worker<Workload>>
    {
        return std::make_unique<CountingWorker>(depth == 64 ? ran_at_64 : ran_at_512);
    };

    BackendPools pools(run, counting, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* ext4 */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* ext4 */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(0, 42), 0 /* block: not probed in this test */, 64 /* nfs */, true /* register buffers */, true /* async direct */, Workload{});

    for (int i = 0; i < 500 && (ran_at_512.load() + ran_at_64.load()) < 3; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_EQ(ran_at_64.load(), 1u) << "the NFS workload must run on the engine built at its depth";
    EXPECT_EQ(ran_at_512.load(), 2u);
}

// The cap bounds each depth separately, so two depths at a cap of 2 may reach four engines. That is
// the cost of the guarantee: the worst case is the cap times the number of distinct depths.
TEST(BackendPools, TheCapIsPerDepth)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 2UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 3), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 2u) << "the third mount at 512 shares";

    pools.push_async(makedev(0, 42), 0 /* block: not probed in this test */, 64 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(0, 43), 0 /* block: not probed in this test */, 64 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(0, 44), 0 /* block: not probed in this test */, 64 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 4u) << "the 64 bucket has its own two, and its third mount shares";

    EXPECT_EQ(pools.shared_engine_mounts(), 2u);
}

// Raised, each mount gets its own engine - which is the isolation the split exists for.
TEST(BackendPools, EnginePerMountUpToTheCap)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 4UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 1u);

    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 2u);

    pools.push_async(makedev(259, 0), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 3u);
}

// A cap too large for `unsigned` must not wrap to zero. A zero cap is not a small one: no engine is
// ever built, so every mount takes the sharing branch and least_loaded_async asserts on an empty
// bucket - fatal in every build.
//
// 2^32 exactly, because that is the smallest value that truncates to zero rather than to something
// merely wrong.
TEST(BackendPools, AnOversizedEngineCapDoesNotWrapToZero)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 4294967296UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 1u) << "an engine must still be created";
}

// An engine costs a thread and a ring, so the limit takes the same ceiling as the concurrencies -
// and it applies per depth, so an unbounded value would be multiplied by the depths configured.
// Capped through Config::to_concurrency, which is also what warns; env-vars.md promises that warning.
TEST(BackendPools, TheEngineCapIsBounded)
{
    {
        utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 100000UL);
        BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);
        EXPECT_EQ(pools.max_async_engines(), Config::max_concurrency);
    }

    {
        utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 4UL);
        BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);
        EXPECT_EQ(pools.max_async_engines(), 4u) << "a value below the ceiling is untouched";
    }
}

// The same mount keeps the same engine however often it is pushed to - assignment is stable, because
// completion routing and window credit live with the engine.
TEST(BackendPools, SameMountReusesItsEngine)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 4UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    for (int i = 0; i < 5; ++i)
    {
        pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    }

    EXPECT_EQ(pools.async_engines(), 1u) << "one mount must never build a second engine";
}

// Past the cap, mounts SHARE rather than queueing for a free engine - queueing would put a second
// head-of-line problem at the assignment layer.
TEST(BackendPools, PastTheCapMountsShare)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 2UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 2), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 2u);

    // The third and fourth mounts must not create engines, and must not be refused either.
    pools.push_async(makedev(8, 3), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    pools.push_async(makedev(8, 4), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 2u) << "the cap must bound engines, not reject work";
}

// Engines are lazy like the synchronous pool: a streamer that never reads a mount never builds a ring
// or a thread for it.
TEST(BackendPools, AsyncEnginesAreLazy)
{
    utils::temp::Env max_engines(std::string("RUNAI_STREAMER_FS_MAX_ENGINES"), 4UL);

    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    EXPECT_EQ(pools.async_engines(), 0u);
    EXPECT_EQ(pools.pools_created(), 0u);

    pools.push_async(makedev(8, 1), 0 /* block: not probed in this test */, 512 /* depth */, true /* register buffers */, true /* async direct */, Workload{});
    EXPECT_EQ(pools.async_engines(), 1u);
    EXPECT_EQ(pools.pools_created(), 1u) << "and it counts among the pools";
}

TEST(BackendPools, FilesystemPoolCreatedLazilyOnPush)
{
    BackendPools pools(run, noop_async_factory, noop_factory, /*filesystem_size=*/2, /*object_storage_size=*/3);

    EXPECT_EQ(pools.pools_created(), 0u);

    pools.push(Pool::FileSystem, Workload{});
    EXPECT_EQ(pools.pools_created(), 1u);

    // reusing the filesystem pool does not create another
    pools.push(Pool::FileSystem, Workload{});
    EXPECT_EQ(pools.pools_created(), 1u);
}

TEST(BackendPools, ObjectStoragePoolCreatedByPluginLock)
{
    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    EXPECT_EQ(pools.pools_created(), 0u);

    // locking the plugin builds the object-storage pool
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::S3), common::ResponseCode::Success);
    EXPECT_EQ(pools.pools_created(), 1u);

    // a repeated lock of the same plugin does not create another, and the pool now accepts workloads
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::S3), common::ResponseCode::Success);
    pools.push(Pool::ObjectStorage, Workload{});
    EXPECT_EQ(pools.pools_created(), 1u);
}

TEST(BackendPools, BothKindsCreateTwoPools)
{
    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    pools.push(Pool::FileSystem, Workload{});
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::Azure), common::ResponseCode::Success);
    EXPECT_EQ(pools.pools_created(), 2u);
}

TEST(BackendPools, ObjectPluginLockedToOne)
{
    BackendPools pools(run, noop_async_factory, noop_factory, 2, 3);

    // first object-storage plugin wins; the same plugin is accepted; a different one is rejected
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::GCS), common::ResponseCode::Success);
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::GCS), common::ResponseCode::Success);
    EXPECT_EQ(pools.lock_object_plugin(BackendPools::Plugin::S3), common::ResponseCode::UnsupportedBackendMix);

    // the rejected plugin did not create a second pool
    EXPECT_EQ(pools.pools_created(), 1u);
}


// Every plugin builds one worker per unit of concurrency, each owning its own client.
TEST(BackendPools, ObjectStoragePoolRunsAWorkerPerUnit)
{
    for (const auto plugin : { BackendPools::Plugin::S3, BackendPools::Plugin::GCS, BackendPools::Plugin::Azure })
    {
        std::atomic<unsigned> built{0};
        auto counting = [&built]() -> std::unique_ptr<utils::Worker<Workload>>
        {
            ++built;
            return std::make_unique<NoopWorker>();
        };

        BackendPools pools(run, noop_async_factory, counting, 2, /*object_storage_size=*/3);
        ASSERT_EQ(pools.lock_object_plugin(plugin), common::ResponseCode::Success);

        EXPECT_EQ(built.load(), 3u);
    }
}

}; // namespace runai::llm::streamer::impl
