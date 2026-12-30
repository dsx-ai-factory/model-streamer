/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/object_storage_write_worker/object_storage_write_worker.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/backend_api/object_storage/object_storage.h"
#include "common/device/device.h"
#include "streamer/impl/request/request.h"
#include "utils/random/random.h"

namespace
{

// Set on a thread to make its next allocation fail.
thread_local bool fail_next_allocation = false;
std::atomic<unsigned> failed_allocations{0};

} // namespace

// Replaces the allocation of the whole test, to fail one allocation of a worker.
void * operator new(size_t size)
{
    if (fail_next_allocation)
    {
        fail_next_allocation = false;
        ++failed_allocations;
        throw std::bad_alloc();
    }
    if (void * const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void * memory) noexcept
{
    std::free(memory);
}

void operator delete(void * memory, size_t) noexcept
{
    std::free(memory);
}

namespace runai::llm::streamer::impl
{

namespace
{

using Code = common::ResponseCode;
using Ranges = std::vector<std::pair<size_t, size_t>>;

constexpr unsigned RESPONSE_TIMEOUT_MS = 30000;

// An object store inside the test: each upload runs on a thread of its own, which reads the object through
// the source callback as a plugin does. No plugin library is loaded, so the test also runs under --config=tsan.
struct Store
{
    ~Store()
    {
        hold(false);
        hold_end(false);
        join();
    }

    Code start(const std::string & path, size_t total_size,
               common::backend_api::ObjectWriteSource_t source, void * source_context,
               common::backend_api::ObjectWriteDone_t done, void * done_context)
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        if (refuse != Code::Success)
        {
            return refuse;
        }
        _threads.emplace_back([this, path, total_size, source, source_context, done, done_context]()
        {
            run(path, total_size, source, source_context, done, done_context);
        });
        return Code::Success;
    }

    // While held, an upload reads nothing more.
    void hold(bool held)
    {
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            _held = held;
        }
        _released.notify_all();
    }

    // While held, an upload that has read its whole object does not end.
    void hold_end(bool held)
    {
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            _end_held = held;
        }
        _released.notify_all();
    }

    // Returns when an upload has read from its source.
    void wait_for_a_read()
    {
        auto guard = std::unique_lock<std::mutex>(_mutex);
        _released.wait(guard, [this]() { return _reads != 0; });
    }

    // Returns when an upload has read its whole object and is held before its end.
    void wait_for_held_end()
    {
        auto guard = std::unique_lock<std::mutex>(_mutex);
        _released.wait(guard, [this]() { return _at_end != 0; });
    }

    void join()
    {
        std::vector<std::thread> threads;
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            threads.swap(_threads);
        }
        for (auto & thread : threads)
        {
            thread.join();
        }
    }

    std::optional<std::vector<uint8_t>> stored(const std::string & path)
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        const auto found = _objects.find(path);
        return found == _objects.end() ? std::nullopt : std::make_optional(found->second);
    }

    // Set before the first upload.
    size_t part_size = 64;
    Code refuse = Code::Success;
    Code failure = Code::Success;   // the upload fails with it once failure_after bytes were read
    size_t failure_after = 0;

    std::chrono::milliseconds read_delay{0};   // waited before every read of the source

    // The first allocation of this workload of a worker fails, counted from 1; 0 fails none.
    std::atomic<int> fail_allocation_of_workload{0};

 private:
    void run(const std::string & path, size_t total_size,
             common::backend_api::ObjectWriteSource_t source, void * source_context,
             common::backend_api::ObjectWriteDone_t done, void * done_context)
    {
        std::vector<uint8_t> object;
        auto result = Code::Success;
        bool ended = false;
        while (!ended)
        {
            if (failure != Code::Success && object.size() >= failure_after)
            {
                result = failure;
                break;
            }

            {
                auto guard = std::unique_lock<std::mutex>(_mutex);
                _released.wait(guard, [this]() { return !_held; });
            }

            const size_t left = total_size == 0 ? part_size : std::min(part_size, total_size - object.size());
            if (left == 0)
            {
                break;
            }

            if (read_delay.count() != 0)
            {
                std::this_thread::sleep_for(read_delay);
            }

            const size_t offset = object.size();
            object.resize(offset + left);
            const size_t copied = source(source_context, reinterpret_cast<char *>(&object[offset]), left);
            {
                const auto guard = std::unique_lock<std::mutex>(_mutex);
                ++_reads;
            }
            _released.notify_all();
            if (copied == common::backend_api::OBJECT_WRITE_FAILED || copied > left)
            {
                result = Code::FileAccessError;
                break;
            }
            object.resize(offset + copied);
            ended = copied < left;
        }

        if (result == Code::Success && total_size != 0 && object.size() != total_size)
        {
            result = Code::FileAccessError;
        }
        if (result == Code::Success)
        {
            auto guard = std::unique_lock<std::mutex>(_mutex);
            ++_at_end;
            _released.notify_all();
            _released.wait(guard, [this]() { return !_end_held; });
            _objects[path] = std::move(object);
        }
        done(done_context, result);
    }

    std::mutex _mutex;
    std::condition_variable _released;
    bool _held = false;
    bool _end_held = false;
    unsigned _at_end = 0;
    unsigned _reads = 0;
    std::vector<std::thread> _threads;
    std::map<std::string, std::vector<uint8_t>> _objects;
};

struct StoreWorker : ObjectStorageWriteWorker
{
    StoreWorker(std::shared_ptr<Store> store, std::shared_ptr<common::Responder> responder, std::shared_ptr<const Config> config,
                std::shared_ptr<WriteSignal> signal) :
        ObjectStorageWriteWorker(nullptr, nullptr, std::move(responder), std::move(config), std::move(signal)),
        _store(std::move(store))
    {}

    void execute(WriteWorkload && workload, std::atomic<bool> & stopped) override
    {
        fail_next_allocation = _store->fail_allocation_of_workload > 0 && --_store->fail_allocation_of_workload == 0;
        ObjectStorageWriteWorker::execute(std::move(workload), stopped);
        fail_next_allocation = false;
    }

 protected:
    common::ResponseCode upload_start(const std::string & path, size_t total_size) override
    {
        return _store->start(path, total_size, source_callback, this, done_callback, this);
    }

 private:
    std::shared_ptr<Store> _store;
};

// The worker on the thread of a real pool, against the store above.
struct WriteWorkerTest : ::testing::Test
{
    using Answers = std::map<std::pair<SubmissionId, unsigned>, Code>;

    static std::string new_path()
    {
        return "s3://bucket/" + utils::random::string();
    }

    // One write call: the ranges are (offset, size) pairs of `data`, answered under `id`.
    void write(WriteHandle handle, const std::string & path, size_t total_size, SubmissionId id,
               const std::vector<uint8_t> & data, const Ranges & ranges)
    {
        WriteWorkload workload(handle, WriteWorkload::Kind::Write, path, total_size);
        const common::s3::S3ClientWrapper::Params params(std::make_shared<common::s3::StorageUri>(path), 1024, 1);

        Tasks tasks;
        const auto add_batch = [&]()
        {
            workload.batches.emplace_back(id, 0, 0, path, params, std::move(tasks), responder, config,
                                          std::numeric_limits<size_t>::max(), common::Device::host());
            tasks = Tasks();
        };

        for (unsigned index = 0; index < ranges.size(); ++index)
        {
            const size_t offset = ranges[index].first;
            const size_t size = ranges[index].second;
            if (!tasks.empty() && tasks.back().info.end != offset)
            {
                add_batch();
            }
            char * const src = const_cast<char *>(reinterpret_cast<const char *>(data.data())) + offset;
            tasks.emplace_back(std::make_shared<Request>(offset, 0, index, 1, size, src), offset, size, 0);
        }
        add_batch();

        responder->increment(ranges.size());
        pools->push(std::move(workload));
    }

    // accepted is the number of bytes that the write calls of the handle handed over.
    void close(WriteHandle handle, const std::string & path, size_t total_size, bool commit, SubmissionId id, size_t accepted)
    {
        responder->increment(1);
        pools->push(WriteWorkload(handle, commit ? WriteWorkload::Kind::Commit : WriteWorkload::Kind::Discard, path, total_size, id, accepted));
    }

    common::Response next()
    {
        auto response = responder->pop(RESPONSE_TIMEOUT_MS);
        EXPECT_NE(response.ret, Code::TimedOut);
        return response;
    }

    // The codes of the next `count` responses, by submission and range.
    Answers answers(unsigned count)
    {
        Answers codes;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto response = next();
            EXPECT_TRUE(codes.emplace(std::make_pair(response.submission_id, response.index), response.ret).second);
        }
        return codes;
    }

    void expect_stored(const std::string & path, const std::vector<uint8_t> & data)
    {
        const auto object = store->stored(path);
        ASSERT_TRUE(object.has_value());
        EXPECT_EQ(object.value(), data);
    }

    std::unique_ptr<WriteBackendPools> new_pools()
    {
        return std::make_unique<WriteBackendPools>(
            [store = store, responder = responder, config = config](std::shared_ptr<WriteSignal> signal)
                -> std::unique_ptr<utils::Worker<WriteWorkload>>
            {
                return std::make_unique<StoreWorker>(store, responder, config, std::move(signal));
            });
    }

    // Destroyed after the pools, whose workers wait for the uploads of the store to end.
    std::shared_ptr<Store> store = std::make_shared<Store>();
    std::shared_ptr<common::Responder> responder = std::make_shared<common::Responder>(0, common::QueueMode::PERSISTENT);
    std::shared_ptr<const Config> config = std::make_shared<const Config>(1, 1, 1024, 1024, false /* do not enforce minimum */);
    std::unique_ptr<WriteBackendPools> pools = new_pools();
};

TEST_F(WriteWorkerTest, CommitStoresAnObjectOfKnownSize)
{
    store->part_size = 7;
    const auto path = new_path();
    const auto data = utils::random::buffer(5000);

    pools->assign(1);
    write(1, path, data.size(), 10, data, {{0, 1}, {1, 999}, {1000, 2000}});
    write(1, path, data.size(), 11, data, {{3000, 1999}, {4999, 1}});

    // every range is answered before the commit, also the one that holds the last byte
    for (const auto & [key, code] : answers(5))
    {
        EXPECT_EQ(code, Code::Success) << "submission " << key.first << " range " << key.second;
    }
    EXPECT_FALSE(store->stored(path).has_value());

    close(1, path, data.size(), true, 12, data.size());
    const auto response = next();
    EXPECT_EQ(response.submission_id, 12u);
    EXPECT_EQ(response.ret, Code::Success);
    expect_stored(path, data);
}

TEST_F(WriteWorkerTest, CloseIsAnsweredAfterEveryRange)
{
    store->part_size = 100;
    const auto path = new_path();
    const auto data = utils::random::buffer(4000);

    pools->assign(1);
    write(1, path, 0, 10, data, {{0, 1500}, {1500, 1500}, {3000, 1000}});
    close(1, path, 0, true, 11, data.size());

    for (unsigned i = 0; i < 3; ++i)
    {
        const auto response = next();
        EXPECT_EQ(response.submission_id, 10u);
        EXPECT_EQ(response.ret, Code::Success);
    }
    const auto response = next();
    EXPECT_EQ(response.submission_id, 11u);
    EXPECT_EQ(response.ret, Code::Success);
    expect_stored(path, data);
}

TEST_F(WriteWorkerTest, DiscardAnswersTheRangesNotYetCopied)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(3000);

    pools->assign(1);
    store->hold(true);
    write(1, path, data.size(), 10, data, {{0, 1000}, {1000, 2000}});
    close(1, path, data.size(), false, 11, data.size());

    for (const auto & [key, code] : answers(2))
    {
        EXPECT_EQ(key.first, 10u);
        EXPECT_EQ(code, Code::WriteDiscarded) << "range " << key.second;
    }

    // the close is answered only when the upload has ended
    store->hold(false);
    const auto response = next();
    EXPECT_EQ(response.submission_id, 11u);
    EXPECT_EQ(response.ret, Code::Success);

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());
}

TEST_F(WriteWorkerTest, StoreFailureIsReportedByRangesAndByTheClose)
{
    store->part_size = 100;
    store->failure = Code::FileAccessError;
    store->failure_after = 1000;
    const auto path = new_path();
    const auto data = utils::random::buffer(3000);

    pools->assign(1);
    write(1, path, data.size(), 10, data, {{0, 1000}});
    EXPECT_EQ(next().ret, Code::Success);

    // the upload has failed by now, or fails while these wait to be copied
    write(1, path, data.size(), 11, data, {{1000, 1000}, {2000, 1000}});
    for (const auto & [key, code] : answers(2))
    {
        EXPECT_EQ(code, Code::FileAccessError) << "range " << key.second;
    }

    close(1, path, data.size(), true, 12, data.size());
    const auto response = next();
    EXPECT_EQ(response.submission_id, 12u);
    EXPECT_EQ(response.ret, Code::FileAccessError);
    EXPECT_FALSE(store->stored(path).has_value());
}

TEST_F(WriteWorkerTest, RefusedUploadFailsTheObject)
{
    store->refuse = Code::FileAccessError;
    const auto path = new_path();
    const auto data = utils::random::buffer(100);

    pools->assign(1);
    write(1, path, data.size(), 10, data, {{0, 100}});
    EXPECT_EQ(next().ret, Code::FileAccessError);

    close(1, path, data.size(), true, 11, data.size());
    const auto response = next();
    EXPECT_EQ(response.submission_id, 11u);
    EXPECT_EQ(response.ret, Code::FileAccessError);
}

// The pool drops a workload that its worker could not handle. Its ranges are answered, and its object fails.
TEST_F(WriteWorkerTest, WorkloadThatFailsBeforeItsUploadFailsTheCommit)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1000);
    const unsigned failed = failed_allocations;

    pools->assign(1);
    store->fail_allocation_of_workload = 1;
    write(1, path, 0, 10, data, {{0, 600}, {600, 400}});
    for (const auto & [key, code] : answers(2))
    {
        EXPECT_EQ(code, Code::UnknownError) << "range " << key.second;
    }
    EXPECT_EQ(failed_allocations, failed + 1);

    // an object of unknown size is what its upload received, which is nothing
    close(1, path, 0, true, 11, data.size());
    const auto response = next();
    EXPECT_EQ(response.submission_id, 11u);
    EXPECT_EQ(response.ret, Code::UnknownError);

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());
}

TEST_F(WriteWorkerTest, WorkloadThatFailsDuringItsUploadFailsTheObject)
{
    store->part_size = 100;
    const auto path = new_path();
    const auto data = utils::random::buffer(1500);
    const unsigned failed = failed_allocations;

    pools->assign(1);
    write(1, path, 0, 10, data, {{0, 500}});
    EXPECT_EQ(next().ret, Code::Success);

    // enough ranges for the worker to allocate while it queues them
    Ranges ranges;
    for (size_t offset = 500; offset < data.size(); offset += 10)
    {
        ranges.emplace_back(offset, 10);
    }
    store->fail_allocation_of_workload = 1;
    write(1, path, 0, 11, data, ranges);
    for (const auto & [key, code] : answers(ranges.size()))
    {
        EXPECT_EQ(code, Code::UnknownError) << "range " << key.second;
    }
    EXPECT_EQ(failed_allocations, failed + 1);

    close(1, path, 0, true, 12, data.size());
    const auto response = next();
    EXPECT_EQ(response.submission_id, 12u);
    EXPECT_EQ(response.ret, Code::UnknownError);

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());
}

// Bytes that were handed over and did not reach the upload: the commit must not publish the rest.
TEST_F(WriteWorkerTest, CommitFailsWhenBytesDidNotReachTheUpload)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1000);

    pools->assign(1);
    write(1, path, 0, 10, data, {{0, 1000}});
    EXPECT_EQ(next().ret, Code::Success);

    close(1, path, 0, true, 11, data.size() + 500);
    const auto response = next();
    EXPECT_EQ(response.submission_id, 11u);
    EXPECT_EQ(response.ret, Code::UnknownError);

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());

    // a discard is not held to the count
    const auto other = new_path();
    pools->release(1);
    pools->assign(2);
    write(2, other, 0, 12, data, {{0, 1000}});
    EXPECT_EQ(next().ret, Code::Success);
    close(2, other, 0, false, 13, data.size() + 500);
    EXPECT_EQ(next().ret, Code::Success);
}

TEST_F(WriteWorkerTest, StoppedPoolEndsAnUploadThatWaitsForBytes)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(5000);

    pools->assign(1);
    write(1, path, data.size(), 10, data, {{0, 1000}});
    EXPECT_EQ(next().ret, Code::Success);

    const auto started = std::chrono::steady_clock::now();
    pools.reset();
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(10));

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());
}

// The upload is slow, so the pool stops while its range is being copied.
TEST_F(WriteWorkerTest, StoppedPoolAnswersTheRangesNotYetCopied)
{
    store->part_size = 1;
    store->read_delay = std::chrono::milliseconds(2);
    const auto path = new_path();
    const auto data = utils::random::buffer(2000);

    pools->assign(1);
    write(1, path, 0, 10, data, {{0, 2000}});

    // a workload still in the queue of a pool that stops is dropped, so wait for the worker to have taken it
    store->wait_for_a_read();
    pools.reset();

    const auto response = next();
    EXPECT_EQ(response.submission_id, 10u);
    EXPECT_EQ(response.ret, Code::FinishedError);

    store->join();
    EXPECT_FALSE(store->stored(path).has_value());
}

// A commit hands over the last byte, so a stop can no longer fail the upload: the pool waits for it to end.
TEST_F(WriteWorkerTest, StoppedPoolAfterTheLastByteWaitsForTheUpload)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(3000);

    pools->assign(1);
    store->hold_end(true);
    write(1, path, data.size(), 10, data, {{0, 3000}});
    close(1, path, data.size(), true, 11, data.size());
    store->wait_for_held_end();

    const auto started = std::chrono::steady_clock::now();
    std::thread release([this]()
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        store->hold_end(false);
    });
    pools.reset();
    EXPECT_GE(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(200));
    release.join();

    store->join();
    expect_stored(path, data);
}

// Stopped at any point of an object: nothing waits for ever, and what is stored is whole.
TEST_F(WriteWorkerTest, StoppedPoolAtAnyPoint)
{
    store->part_size = 50;
    for (unsigned round = 0; round < 30; ++round)
    {
        const auto path = new_path();
        const auto data = utils::random::buffer(2000);

        pools->assign(1);
        write(1, path, data.size(), 10, data, {{0, 700}, {700, 1300}});
        if (round % 3 != 0)
        {
            close(1, path, data.size(), round % 3 == 1, 11, data.size());
        }
        std::this_thread::sleep_for(std::chrono::microseconds(utils::random::number(0, 2000)));

        pools.reset();
        store->join();
        const auto object = store->stored(path);
        if (object.has_value())
        {
            EXPECT_EQ(object.value(), data);
        }

        // the last byte of an object of known size is handed over only by a commit
        if (round % 3 != 1)
        {
            EXPECT_FALSE(object.has_value()) << "round " << round;
        }

        pools = new_pools();
    }
}

// Several objects written at once, each from a thread of its own, while the responses are read here.
TEST_F(WriteWorkerTest, ObjectsWrittenAtTheSameTime)
{
    struct Call
    {
        SubmissionId id = 0;
        Ranges ranges;
    };

    struct Object
    {
        WriteHandle handle = 0;
        std::string path;
        std::vector<uint8_t> data;
        size_t total_size = 0;
        bool commit = false;
        std::vector<Call> calls;
        SubmissionId close_id = 0;
    };

    constexpr unsigned writers = 4;
    constexpr unsigned objects_of_a_writer = 6;
    store->part_size = 37;

    SubmissionId next_id = 1;
    unsigned expected = 0;
    std::vector<Object> objects(writers * objects_of_a_writer);
    std::map<SubmissionId, const Object *> by_id;
    for (unsigned i = 0; i < objects.size(); ++i)
    {
        auto & object = objects[i];
        object.handle = i + 1;
        object.path = new_path();
        object.data = utils::random::buffer(utils::random::number(1, 4000));
        object.total_size = i % 2 == 0 ? object.data.size() : 0;
        object.commit = i % 3 != 0;

        size_t offset = 0;
        while (offset < object.data.size())
        {
            Call call;
            call.id = next_id++;
            const unsigned count = utils::random::number(1, 4);
            for (unsigned j = 0; j < count && offset < object.data.size(); ++j)
            {
                const size_t size = std::min<size_t>(utils::random::number(1, 900), object.data.size() - offset);
                call.ranges.emplace_back(offset, size);
                offset += size;
            }
            expected += call.ranges.size();
            object.calls.push_back(std::move(call));
        }
        object.close_id = next_id++;
        ++expected;
    }
    for (const auto & object : objects)
    {
        for (const auto & call : object.calls)
        {
            by_id[call.id] = &object;
        }
        by_id[object.close_id] = &object;
    }

    std::vector<std::thread> threads;
    for (unsigned writer = 0; writer < writers; ++writer)
    {
        threads.emplace_back([this, writer, &objects]()
        {
            for (unsigned i = 0; i < objects_of_a_writer; ++i)
            {
                const auto & object = objects[writer * objects_of_a_writer + i];
                pools->assign(object.handle);
                for (const auto & call : object.calls)
                {
                    write(object.handle, object.path, object.total_size, call.id, object.data, call.ranges);
                }
                close(object.handle, object.path, object.total_size, object.commit, object.close_id, object.data.size());
            }
        });
    }

    for (unsigned i = 0; i < expected; ++i)
    {
        const auto response = next();
        const auto found = by_id.find(response.submission_id);
        if (found == by_id.end())
        {
            ADD_FAILURE() << "a response of submission " << response.submission_id << ", which was not sent";
            continue;
        }
        const auto & object = *found->second;

        if (response.submission_id == object.close_id)
        {
            EXPECT_EQ(response.ret, Code::Success);
            pools->release(object.handle);
        }
        else if (object.commit)
        {
            EXPECT_EQ(response.ret, Code::Success);
        }
        else
        {
            EXPECT_TRUE(response.ret == Code::Success || response.ret == Code::WriteDiscarded) << response.ret;
        }
    }
    for (auto & thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(pools->pools_assigned(), 0u);

    store->join();
    for (const auto & object : objects)
    {
        if (object.commit)
        {
            expect_stored(object.path, object.data);
        }
        else
        {
            EXPECT_FALSE(store->stored(object.path).has_value());
        }
    }
}

} // namespace

}; // namespace runai::llm::streamer::impl
