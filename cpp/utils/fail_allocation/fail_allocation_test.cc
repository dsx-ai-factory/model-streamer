/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/fail_allocation/fail_allocation.h"

#include <gtest/gtest.h>

#include <atomic>
#include <new>
#include <thread>

namespace runai::llm::streamer::utils
{

namespace
{

// Through a volatile pointer: the compiler removes an allocation whose memory it sees is not used.
bool allocates()
{
    try
    {
        void * volatile memory = ::operator new(16);
        ::operator delete(memory);
        return true;
    }
    catch (const std::bad_alloc &)
    {
        return false;
    }
}

} // namespace

TEST(FailAllocation, FailsTheChosenAllocationOnce)
{
    const unsigned before = failed_allocations();

    fail_allocation(2);
    const bool first = allocates();
    const bool second = allocates();
    const bool third = allocates();
    fail_allocation(0);

    EXPECT_TRUE(first);
    EXPECT_FALSE(second);
    EXPECT_TRUE(third);
    EXPECT_EQ(failed_allocations(), before + 1);
}

TEST(FailAllocation, CancelledBeforeItFails)
{
    const unsigned before = failed_allocations();

    fail_allocation(1);
    fail_allocation(0);
    EXPECT_TRUE(allocates());
    EXPECT_EQ(failed_allocations(), before);
}

TEST(FailAllocation, OnlyOnTheThreadThatAsked)
{
    std::atomic<bool> go{false};
    bool allocated = false;
    std::thread other([&go, &allocated]()
    {
        while (!go) {}
        allocated = allocates();
    });

    fail_allocation(1);
    go = true;
    other.join();
    fail_allocation(0);
    EXPECT_TRUE(allocated);
}

}; // namespace runai::llm::streamer::utils
