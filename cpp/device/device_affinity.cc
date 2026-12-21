/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device/device_affinity.h"

#include <pthread.h>

#include "utils/logging/logging.h"

namespace runai::llm::streamer::device
{

bool intersect_cpus(const cpu_set_t & current, const cpu_set_t & local, cpu_set_t & out)
{
    CPU_AND(&out, &current, &local);
    return CPU_COUNT(&out) > 0;
}

bool bind_thread_near(const Device & device)
{
    cpu_set_t local;
    CPU_ZERO(&local);
    if (!device.local_cpus(local))
    {
        return false;
    }

    // Cache this thread's current affinity mask so repeated binds or device switches on the same
    // worker thread avoid redundant pthread_getaffinity_np / pthread_setaffinity_np syscalls.
    thread_local bool has_current = false;
    thread_local cpu_set_t current;

    const pthread_t self = ::pthread_self();
    if (!has_current)
    {
        CPU_ZERO(&current);
        if (::pthread_getaffinity_np(self, sizeof(current), &current) != 0)
        {
            return false;
        }
        has_current = true;
    }

    cpu_set_t narrowed;
    CPU_ZERO(&narrowed);
    if (!intersect_cpus(current, local, narrowed) || CPU_EQUAL(&narrowed, &current))
    {
        return false;
    }

    if (::pthread_setaffinity_np(self, sizeof(narrowed), &narrowed) != 0)
    {
        return false;
    }

    current = narrowed;
    LOG(DEBUG) << "[RunAI Streamer] thread bound to the " << CPU_COUNT(&narrowed) << " CPUs local to its device";
    return true;
}

} // namespace runai::llm::streamer::device
