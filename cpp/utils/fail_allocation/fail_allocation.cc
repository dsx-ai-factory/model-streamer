/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/fail_allocation/fail_allocation.h"

#include <atomic>
#include <cstdlib>
#include <new>

namespace
{

// Counts down the allocations of a thread, and fails the one that reaches zero. 0 fails none.
thread_local unsigned countdown = 0;
std::atomic<unsigned> failed{0};

} // namespace

void * operator new(size_t size)
{
    if (countdown != 0 && --countdown == 0)
    {
        ++failed;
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

namespace runai::llm::streamer::utils
{

void fail_allocation(unsigned nth)
{
    countdown = nth;
}

unsigned failed_allocations()
{
    return failed;
}

}; // namespace runai::llm::streamer::utils
