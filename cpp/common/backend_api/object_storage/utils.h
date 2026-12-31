/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <iostream>
#include "common/backend_api/object_storage/object_storage.h"

namespace runai::llm::streamer::common::backend_api
{

// endpoint_url is null when no endpoint is configured; streaming a null const char*
// is undefined behavior, so log this instead of the raw pointer.
const char* endpoint_url_for_logging(const ObjectClientConfig_t & config);

std::ostream & operator<<(std::ostream & os, const ObjectConfigParam_t & param);

std::ostream & operator<<(std::ostream & os, const ObjectClientConfig_t & config);

} //namespace runai::llm::streamer::common::backend_api
