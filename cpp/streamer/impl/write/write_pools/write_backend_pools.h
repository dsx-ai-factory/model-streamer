/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "utils/semaphore/semaphore.h"
#include "utils/threadpool/threadpool.h"
#include "streamer/impl/write/write_request/write_request.h"
#include "streamer/impl/write/write_workload/write_workload.h"

namespace runai::llm::streamer::impl
{

// Wakes a write worker that waits for something to do: a workload in its queue, or progress of its upload.
//
// A semaphore and not a condition variable: the thread sanitizer of the toolchain does not follow the timed
// wait of a condition variable, and reports its mutex as held by the thread that waits.
class WriteSignal
{
 public:
    void notify();

    // Returns when notified, or after timeout_ms. A notification sent before the wait is not lost.
    void wait(unsigned timeout_ms);

 private:
    utils::Semaphore _ready{0};
    std::atomic<bool> _pending{false};   // a notification that no wait has taken: it needs no second post
};

// The streamer's thread pools for writes. A workload goes to the pool of the handle it carries.
//
// Object storage: one pool with one worker for each handle open at the same time, because the worker of a
// handle holds its upload from the first range to the close. A pool whose handle was released serves the
// next handle that is opened, and pools live until the streamer ends.
class WriteBackendPools
{
 public:
    // signal is the one the pool notifies after each push.
    using WorkerFactory = std::function<std::unique_ptr<utils::Worker<WriteWorkload>>(std::shared_ptr<WriteSignal> signal)>;

    explicit WriteBackendPools(WorkerFactory object_storage_factory);

    // Tells every pool to end before any is joined, so that the uploads end together and not in turn.
    ~WriteBackendPools();

    // Gives the handle an idle pool, or a new one.
    void assign(WriteHandle handle);

    // Hands the workload to the pool of its handle, which must be assigned.
    void push(WriteWorkload && workload);

    // The handle's pool becomes idle. Only after the response to the handle's close.
    void release(WriteHandle handle);

    // For testing: pools created so far, and pools that serve a handle now.
    unsigned pools_created() const;
    unsigned pools_assigned() const;

 private:
    struct Pool
    {
        std::shared_ptr<WriteSignal> signal;
        std::unique_ptr<utils::ThreadPool<WriteWorkload>> threads;
    };

    WorkerFactory _object_storage_factory;

    mutable std::mutex _mutex;
    std::vector<std::unique_ptr<Pool>> _object_storage_pools;
    std::vector<Pool *> _free_object_storage_pools;
    std::map<WriteHandle, Pool *> _object_storage_by_handle;
};

}; // namespace runai::llm::streamer::impl
