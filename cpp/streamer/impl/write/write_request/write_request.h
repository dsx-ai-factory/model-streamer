/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace runai::llm::streamer::impl
{

// Names one destination open for writing, from write_open until the response to its close.
using WriteHandle = uint64_t;

// One range to write, as supplied by the caller.
struct WriteRange
{
    size_t offset;      // where the bytes go in the destination
    size_t size;        // bytes to write
    const void * src;   // the bytes, on the source device of the call
};

// One destination of a write call, with the ranges handed over for it.
struct HandleRanges
{
    WriteHandle handle;
    std::vector<WriteRange> ranges;
};

}; // namespace runai::llm::streamer::impl
