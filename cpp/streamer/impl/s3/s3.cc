/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <regex>
#include <vector>

#include "common/exception/exception.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "common/backend_api/response/response.h"
#include "streamer/impl/s3/s3.h"

#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

S3::S3(std::shared_ptr<common::s3::S3ClientWrapper> client, const Config & config) :
    Reader(Reader::Mode::Async),
    _client(client),
    _config(config)
{
}

void S3::seek(size_t offset)
{
    LOG(ERROR) << "Not implemented";
    throw common::Exception(common::ResponseCode::UnknownError);
}

void S3::read(size_t bytesize, char * buffer)
{
    LOG(ERROR) << "Not implemented";
    throw common::Exception(common::ResponseCode::UnknownError);
}

void S3::async_read(const common::s3::S3ClientWrapper::Params & params, common::backend_api::ObjectRequestId_t request_handle, const common::Range & range, char * buffer)
{
    auto response_code = _client->async_read(params, request_handle, range, buffer);
    if (response_code != common::ResponseCode::Success)
    {
        throw common::Exception(response_code);
    }
}

common::ResponseCode S3::async_response(std::vector<common::backend_api::Response> & responses, unsigned max_responses)
{
    std::vector<common::backend_api::ObjectCompletionEvent_t> event_buffer(max_responses);
    auto response_code = _client->async_read_response(event_buffer, max_responses);
    if (response_code != common::ResponseCode::Success)
    {
        return response_code;
    }

    responses.reserve(event_buffer.size());
    for (unsigned i = 0; i < event_buffer.size(); ++i)
    {
        responses.emplace_back(event_buffer[i]);
    }
    return common::ResponseCode::Success;
}

size_t S3::max_inflight_bytes() const
{
    return _client->max_inflight_bytes();
}

std::shared_ptr<common::s3::BackendContext> BackendSlot::get_or_create(const std::shared_ptr<common::s3::StorageUri> & uri)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    if (_closed)
    {
        throw common::Exception(common::ResponseCode::FinishedError);
    }

    const auto type = common::s3::BackendContext::get_libstreamers_plugin_type(uri);
    if (const auto ret = bind_locked(type); ret != common::ResponseCode::Success)
    {
        throw common::Exception(ret);
    }
    if (_context == nullptr)
    {
        _context = common::s3::BackendContext::make(type);
    }
    return _context;
}

common::ResponseCode BackendSlot::bind(const common::s3::ObjectPluginType & type)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return bind_locked(type);
}

common::ResponseCode BackendSlot::bind_locked(const common::s3::ObjectPluginType & type)
{
    if (!_type.has_value())
    {
        _type = type;
    }
    else if (!(_type.value() == type))
    {
        LOG(ERROR) << "Streamer is bound to " << _type->name() << ", cannot use " << type.name();
        return common::ResponseCode::UnsupportedBackendMix;
    }
    return common::ResponseCode::Success;
}

void BackendSlot::close()
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    _closed = true;
}

std::shared_ptr<common::s3::BackendContext> BackendSlot::get() const
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _context;
}

void BackendSlot::reset()
{
    std::shared_ptr<common::s3::BackendContext> context;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        context = std::move(_context);
        _type.reset();
    }
    // closes the backend here, outside the lock
}

S3Cleanup::S3Cleanup(std::shared_ptr<BackendSlot> slot) :
    _slot(std::move(slot))
{}

S3Cleanup::~S3Cleanup()
{
    try
    {
        if (const auto context = _slot->get())
        {
            context->cleanup();
        }
        _slot->reset();
    }
    catch(...)
    {
    }
}

S3Stop::S3Stop(std::shared_ptr<BackendSlot> slot) :
    _slot(std::move(slot))
{}

S3Stop::~S3Stop()
{
    try
    {
        _slot->close();
        if (const auto context = _slot->get())
        {
            context->stop();
        }
    }
    catch(...)
    {
    }
}

}; // namespace runai::llm::streamer::impl
