/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace runai::llm::streamer::utils
{

// For tests of what the code does when memory runs out. A binary that links this library has its global
// operator new replaced by one that can be told to fail.

// Makes one allocation of the calling thread fail with std::bad_alloc: the nth from this call. 0 cancels.
void fail_allocation(unsigned nth);

// How many allocations were made to fail in this process.
unsigned failed_allocations();

}; // namespace runai::llm::streamer::utils
