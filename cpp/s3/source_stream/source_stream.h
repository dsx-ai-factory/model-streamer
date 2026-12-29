/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/utils/memory/stl/AWSStreamFwd.h>

#include <iostream>
#include <streambuf>

#include "common/backend_api/object_storage/object_storage.h"

namespace runai::llm::streamer::impl::s3
{

// The body of an upload: forward only, each read asks the source callback for the bytes.
class SourceBuf : public std::streambuf
{
 public:
    // total_size of 0 means the size is not known.
    SourceBuf(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size);

 protected:
    std::streamsize xsgetn(char * destination, std::streamsize count) override;
    int_type underflow() override;

 private:
    const common::backend_api::ObjectWriteSource_t _source_callback;
    void * const _source_context;
    size_t _left;
    char _one = 0;
};

struct SourceStream : Aws::IOStream
{
    SourceStream(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size);

    SourceBuf buffer;
};

}; // namespace runai::llm::streamer::impl::s3
