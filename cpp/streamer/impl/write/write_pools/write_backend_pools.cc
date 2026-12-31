/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/write_pools/write_backend_pools.h"

#include <utility>

#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

void WriteSignal::notify()
{
    if (!_pending.exchange(true))
    {
        _ready.post();
    }
}

void WriteSignal::wait(unsigned timeout_ms)
{
    _ready.wait_for(timeout_ms);
    _pending = false;
}

WriteBackendPools::WriteBackendPools(WorkerFactory object_storage_factory) :
    _object_storage_factory(std::move(object_storage_factory))
{}

WriteBackendPools::~WriteBackendPools()
{
    for (auto & pool : _object_storage_pools)
    {
        pool->threads->stop();
        pool->signal->notify();
    }
}

void WriteBackendPools::assign(WriteHandle handle)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    ASSERT(_object_storage_by_handle.count(handle) == 0) << "Write handle " << handle << " already has a pool";

    if (_free_object_storage_pools.empty())
    {
        auto pool = std::make_unique<Pool>();
        pool->signal = std::make_shared<WriteSignal>();
        pool->threads = std::make_unique<utils::ThreadPool<WriteWorkload>>(
            [factory = _object_storage_factory, signal = pool->signal]() { return factory(signal); }, 1);
        // Room for every pool: release() must not allocate, it runs after a close response has left its queue.
        _free_object_storage_pools.reserve(_object_storage_pools.size() + 1);
        // The owner first: a pointer in the free list must have one.
        Pool * const created = pool.get();
        _object_storage_pools.push_back(std::move(pool));
        _free_object_storage_pools.push_back(created);
    }

    _object_storage_by_handle[handle] = _free_object_storage_pools.back();
    _free_object_storage_pools.pop_back();
}

void WriteBackendPools::push(WriteWorkload && workload)
{
    Pool * pool = nullptr;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        const auto found = _object_storage_by_handle.find(workload.handle);
        ASSERT(found != _object_storage_by_handle.end()) << "Write handle " << workload.handle << " has no pool";
        pool = found->second;
    }

    pool->threads->push(std::move(workload));
    pool->signal->notify();
}

void WriteBackendPools::release(WriteHandle handle)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    const auto found = _object_storage_by_handle.find(handle);
    if (found == _object_storage_by_handle.end())
    {
        return;
    }
    _free_object_storage_pools.push_back(found->second);
    _object_storage_by_handle.erase(found);
}

unsigned WriteBackendPools::pools_created() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _object_storage_pools.size();
}

unsigned WriteBackendPools::pools_assigned() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _object_storage_by_handle.size();
}

}; // namespace runai::llm::streamer::impl
