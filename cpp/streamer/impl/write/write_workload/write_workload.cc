/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/write_workload/write_workload.h"

#include <utility>

namespace runai::llm::streamer::impl
{

WriteWorkload::WriteWorkload(WriteHandle handle, Kind kind, std::string path, size_t total_size, SubmissionId close_id, size_t accepted) :
    handle(handle),
    kind(kind),
    path(std::move(path)),
    total_size(total_size),
    close_id(close_id),
    accepted(accepted)
{}

}; // namespace runai::llm::streamer::impl
