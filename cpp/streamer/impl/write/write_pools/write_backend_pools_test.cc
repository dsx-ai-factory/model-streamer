/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/write_pools/write_backend_pools.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "utils/fail_allocation/fail_allocation.h"

namespace runai::llm::streamer::impl
{

namespace
{

// What the workers of a test saw, by worker.
struct Seen
{
    std::mutex mutex;
    std::vector<std::vector<WriteHandle>> by_worker;
    std::atomic<unsigned> executed{0};

    void wait_for(unsigned count)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (executed < count && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(executed, count);
    }
};

struct RecordingWorker : utils::Worker<WriteWorkload>
{
    RecordingWorker(std::shared_ptr<Seen> seen, std::shared_ptr<WriteSignal> signal) :
        seen(std::move(seen)),
        signal(std::move(signal))
    {
        const auto guard = std::unique_lock<std::mutex>(this->seen->mutex);
        index = this->seen->by_worker.size();
        this->seen->by_worker.emplace_back();
    }

    void execute(WriteWorkload && workload, std::atomic<bool> &) override
    {
        const auto guard = std::unique_lock<std::mutex>(seen->mutex);
        seen->by_worker[index].push_back(workload.handle);
        ++seen->executed;
    }

    void drain(std::atomic<bool> &) override {}
    bool idle() const override { return true; }

    std::shared_ptr<Seen> seen;
    std::shared_ptr<WriteSignal> signal;
    size_t index = 0;
};

// Stays busy until every worker of the test was told to stop, or a deadline passes.
struct Stopping
{
    explicit Stopping(unsigned workers) : workers(workers) {}

    const unsigned workers;
    std::atomic<unsigned> executed{0};
    std::atomic<unsigned> told{0};
    std::atomic<unsigned> together{0};
};

struct StoppingWorker : utils::Worker<WriteWorkload>
{
    explicit StoppingWorker(std::shared_ptr<Stopping> stopping) : stopping(std::move(stopping)) {}

    void execute(WriteWorkload &&, std::atomic<bool> &) override
    {
        busy = true;
        ++stopping->executed;
    }

    void drain(std::atomic<bool> & stopped) override
    {
        if (!stopped)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return;
        }

        ++stopping->told;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (stopping->told < stopping->workers && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (stopping->told == stopping->workers)
        {
            ++stopping->together;
        }
        busy = false;
    }

    bool idle() const override { return !busy; }

    std::shared_ptr<Stopping> stopping;
    bool busy = false;
};

WriteBackendPools::WorkerFactory factory(std::shared_ptr<Seen> seen)
{
    return [seen](std::shared_ptr<WriteSignal> signal) { return std::make_unique<RecordingWorker>(seen, std::move(signal)); };
}

TEST(WriteBackendPools, NoPoolUntilAHandleIsAssigned)
{
    auto seen = std::make_shared<Seen>();
    WriteBackendPools pools(factory(seen));
    EXPECT_EQ(pools.pools_created(), 0u);
    EXPECT_EQ(pools.pools_assigned(), 0u);
}

TEST(WriteBackendPools, EveryWorkloadOfAHandleReachesTheSameWorker)
{
    auto seen = std::make_shared<Seen>();
    WriteBackendPools pools(factory(seen));

    pools.assign(1);
    pools.assign(2);
    EXPECT_EQ(pools.pools_created(), 2u);

    for (unsigned i = 0; i < 20; ++i)
    {
        pools.push(WriteWorkload(1 + i % 2, WriteWorkload::Kind::Write, "s3://bucket/key", 0));
    }
    seen->wait_for(20);

    const auto guard = std::unique_lock<std::mutex>(seen->mutex);
    ASSERT_EQ(seen->by_worker.size(), 2u);
    EXPECT_EQ(seen->by_worker[0], std::vector<WriteHandle>(10, 1));
    EXPECT_EQ(seen->by_worker[1], std::vector<WriteHandle>(10, 2));
}

TEST(WriteBackendPools, ReleasedPoolServesTheNextHandle)
{
    auto seen = std::make_shared<Seen>();
    WriteBackendPools pools(factory(seen));

    pools.assign(1);
    pools.assign(2);
    pools.release(1);
    EXPECT_EQ(pools.pools_assigned(), 1u);

    pools.assign(3);
    EXPECT_EQ(pools.pools_created(), 2u);
    EXPECT_EQ(pools.pools_assigned(), 2u);

    pools.push(WriteWorkload(3, WriteWorkload::Kind::Commit, "s3://bucket/key", 0, 7));
    seen->wait_for(1);
    {
        const auto guard = std::unique_lock<std::mutex>(seen->mutex);
        EXPECT_EQ(seen->by_worker[0], std::vector<WriteHandle>{3});
    }

    // both busy: a third handle gets a pool of its own
    pools.assign(4);
    EXPECT_EQ(pools.pools_created(), 3u);

    // releasing a handle that has no pool does nothing
    pools.release(99);
    EXPECT_EQ(pools.pools_assigned(), 3u);
}

TEST(WriteBackendPools, ReturningAPoolNeedsNoMemory)
{
    auto seen = std::make_shared<Seen>();
    WriteBackendPools pools(factory(seen));

    pools.assign(1);
    pools.assign(2);
    pools.assign(3);

    bool failed = false;
    utils::fail_allocation(1);
    try
    {
        pools.release(1);
        pools.release(2);
        pools.release(3);
    }
    catch (const std::bad_alloc &)
    {
        failed = true;
    }
    utils::fail_allocation(0);

    EXPECT_FALSE(failed);
    EXPECT_EQ(pools.pools_assigned(), 0u);

    pools.assign(4);
    EXPECT_EQ(pools.pools_created(), 3u);
}

TEST(WriteBackendPools, FailedAssignLeavesNoPool)
{
    auto seen = std::make_shared<Seen>();
    auto fail = std::make_shared<std::atomic<bool>>(true);
    WriteBackendPools pools([seen, fail](std::shared_ptr<WriteSignal> signal) -> std::unique_ptr<utils::Worker<WriteWorkload>>
    {
        if (*fail)
        {
            throw std::runtime_error("no worker");
        }
        return std::make_unique<RecordingWorker>(seen, std::move(signal));
    });

    EXPECT_THROW(pools.assign(1), std::runtime_error);
    EXPECT_EQ(pools.pools_created(), 0u);
    EXPECT_EQ(pools.pools_assigned(), 0u);

    *fail = false;
    pools.assign(1);
    pools.push(WriteWorkload(1, WriteWorkload::Kind::Write, "s3://bucket/key", 0));
    seen->wait_for(1);
    EXPECT_EQ(pools.pools_created(), 1u);
}

TEST(WriteSignal, NotificationBeforeTheWaitIsKept)
{
    WriteSignal signal;
    signal.notify();
    const auto started = std::chrono::steady_clock::now();
    signal.wait(10000);
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(5));

    // and it is consumed by that wait
    const auto again = std::chrono::steady_clock::now();
    signal.wait(50);
    EXPECT_GE(std::chrono::steady_clock::now() - again, std::chrono::milliseconds(40));
}

TEST(WriteBackendPools, EveryPoolIsToldToEndBeforeAnyIsJoined)
{
    const unsigned handles = 4;
    auto stopping = std::make_shared<Stopping>(handles);
    {
        WriteBackendPools pools([stopping](std::shared_ptr<WriteSignal>) { return std::make_unique<StoppingWorker>(stopping); });
        for (WriteHandle handle = 1; handle <= handles; ++handle)
        {
            pools.assign(handle);
            pools.push(WriteWorkload(handle, WriteWorkload::Kind::Write, "s3://bucket/object", 0));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (stopping->executed < handles && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_EQ(stopping->executed, handles);
    }
    EXPECT_EQ(stopping->together, handles);
}

} // namespace

}; // namespace runai::llm::streamer::impl
