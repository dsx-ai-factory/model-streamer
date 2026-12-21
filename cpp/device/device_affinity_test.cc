/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device/device_affinity.h"

#include <gtest/gtest.h>

#include <pthread.h>

#include <thread>

#include "device/mock/mock_device.h"

namespace runai::llm::streamer::device
{

namespace
{

cpu_set_t current_affinity()
{
    cpu_set_t set;
    CPU_ZERO(&set);
    pthread_getaffinity_np(pthread_self(), sizeof(set), &set);
    return set;
}

// Runs on its own thread, so that the test binary's main thread keeps its mask.
template <typename F>
void on_thread(F && f)
{
    std::thread(std::forward<F>(f)).join();
}

} // namespace

TEST(DeviceAffinityTest, A_Device_With_No_Topology_Changes_Nothing)
{
    MockDevice device;

    on_thread([&] {
        const auto before = current_affinity();
        EXPECT_FALSE(bind_thread_near(device));
        const auto after = current_affinity();
        EXPECT_TRUE(CPU_EQUAL(&before, &after));
    });
}

TEST(DeviceAffinityTest, A_Disjoint_Topology_Changes_Nothing)
{
    MockDevice device;
    on_thread([&] {
        const auto before = current_affinity();

        int absent = -1;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        {
            if (!CPU_ISSET(cpu, &before))
            {
                absent = cpu;
                break;
            }
        }
        if (absent < 0)
        {
            GTEST_SKIP() << "all representable CPUs are already allowed";
        }

        CPU_ZERO(&device.local_cpu_set);
        CPU_SET(absent, &device.local_cpu_set);
        device.has_local_cpus = true;

        EXPECT_FALSE(bind_thread_near(device));
        const auto after = current_affinity();
        EXPECT_TRUE(CPU_EQUAL(&before, &after));
    });
}

TEST(DeviceAffinityTest, Narrows_The_Thread_To_The_Devices_Cpus)
{
    on_thread([] {
        const auto before = current_affinity();
        if (CPU_COUNT(&before) < 2)
        {
            GTEST_SKIP() << "needs two allowed CPUs";
        }

        int first = 0;
        while (!CPU_ISSET(first, &before)) { ++first; }

        MockDevice device;
        CPU_ZERO(&device.local_cpu_set);
        CPU_SET(first, &device.local_cpu_set);
        device.has_local_cpus = true;

        EXPECT_TRUE(bind_thread_near(device));
        // Second call with the same topology is a no-op and preserves the narrowed mask.
        EXPECT_FALSE(bind_thread_near(device));

        const auto after = current_affinity();
        EXPECT_EQ(CPU_COUNT(&after), 1);
        EXPECT_TRUE(CPU_ISSET(first, &after));
    });
}

TEST(DeviceAffinityTest, Intersect_Reports_Empty)
{
    cpu_set_t a, b, out;
    CPU_ZERO(&a);
    CPU_ZERO(&b);
    CPU_SET(1, &a);
    CPU_SET(2, &b);
    EXPECT_FALSE(intersect_cpus(a, b, out));
    CPU_SET(2, &a);
    EXPECT_TRUE(intersect_cpus(a, b, out));
    EXPECT_EQ(CPU_COUNT(&out), 1);
}

} // namespace runai::llm::streamer::device
