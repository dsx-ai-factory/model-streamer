/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/source_stream/source_stream.h"

#include <algorithm>
#include <stdexcept>

namespace runai::llm::streamer::impl::s3
{

SourceBuf::SourceBuf(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size) :
    _source_callback(source_callback),
    _source_context(source_context),
    _left(total_size == 0 ? static_cast<size_t>(-1) : total_size)
{}

std::streamsize SourceBuf::xsgetn(char * destination, std::streamsize count)
{
    // A byte that underflow has fetched and that was not taken comes first.
    std::streamsize pending = 0;
    if (count > 0 && gptr() < egptr())
    {
        *destination++ = *gptr();
        gbump(1);
        --count;
        pending = 1;
    }

    const auto wanted = std::min(static_cast<size_t>(count), _left);
    if (wanted == 0)
    {
        return pending;
    }

    const auto copied = _source_callback(_source_context, destination, wanted);
    if (copied == common::backend_api::OBJECT_WRITE_FAILED || copied > wanted)
    {
        _failed = true;

        // The istream catches it and reports a failed read; a short read would end the object instead.
        throw std::runtime_error("upload source failed");
    }
    if (copied < wanted)
    {
        _failed = _left != static_cast<size_t>(-1);
        _left = 0;
    }
    else if (_left != static_cast<size_t>(-1))
    {
        _left -= copied;
    }
    return pending + static_cast<std::streamsize>(copied);
}

SourceBuf::int_type SourceBuf::underflow()
{
    if (xsgetn(&_one, 1) != 1)
    {
        return traits_type::eof();
    }
    setg(&_one, &_one, &_one + 1);
    return traits_type::to_int_type(_one);
}

SourceStream::SourceStream(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size) :
    Aws::IOStream(nullptr),
    buffer(source_callback, source_context, total_size)
{
    rdbuf(&buffer);
}

}; // namespace runai::llm::streamer::impl::s3
