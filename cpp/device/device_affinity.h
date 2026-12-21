/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "device/device.h"

namespace runai::llm::streamer::device
{

// Narrows the calling thread to the CPUs local to `device` (see Device::local_cpus), so the pinned
// memory it allocates and the copies it issues stay on the device's NUMA node instead of crossing
// the link between sockets.
//
// Only narrows: the result is the thread's current mask intersected with the device's CPUs, and
// nothing changes when that is empty, when the device cannot say where it is, or when the thread is
// already inside. A cgroup or taskset restriction set by the user is therefore always respected.
//
// Affects the calling thread only. Returns whether the affinity was changed.
bool bind_thread_near(const Device & device);

// The intersection used above, split out so it can be tested without touching a thread.
// False when it is empty.
bool intersect_cpus(const cpu_set_t & current, const cpu_set_t & local, cpu_set_t & out);

} // namespace runai::llm::streamer::device
