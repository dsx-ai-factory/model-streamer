/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "common/s3_wrapper/s3_wrapper.h"
#include "streamer/impl/reader/reader.h"
#include "streamer/impl/config/config/config.h"

namespace runai::llm::streamer::impl
{

// The streamer's backend context, shared by the workers that build its clients. Empty until the first object
// storage use names a plugin.
struct BackendSlot
{
    // Returns the context, making it for the plugin of uri when there is none. Throws common::Exception when the plugin
    // cannot be loaded or opened (nothing is stored then, so the next call retries), when uri belongs to another
    // plugin than the stored context (UnsupportedBackendMix), or after close() (FinishedError).
    std::shared_ptr<common::s3::BackendContext> get_or_create(const std::shared_ptr<common::s3::StorageUri> & uri);

    // Records the plugin this streamer uses, without loading it. Returns UnsupportedBackendMix when another plugin
    // is already recorded. The record stays when a later load fails, so a retry loads the same plugin.
    common::ResponseCode bind(const common::s3::ObjectPluginType & type);

    // The context, or null when there is none.
    std::shared_ptr<common::s3::BackendContext> get() const;

    // Refuses every later get_or_create, so no context is made once teardown has begun.
    void close();

    // Drops the streamer's reference.
    void reset();

 private:
    mutable std::mutex _mutex;
    std::optional<common::s3::ObjectPluginType> _type;
    std::shared_ptr<common::s3::BackendContext> _context;
    bool _closed = false;

    common::ResponseCode bind_locked(const common::s3::ObjectPluginType & type);
};

// Releases the streamer's clients and backend context when destroyed.
struct S3Cleanup
{
    explicit S3Cleanup(std::shared_ptr<BackendSlot> slot);

    ~S3Cleanup();

 private:
    std::shared_ptr<BackendSlot> _slot;
};

// Stops the reads of the streamer's plugin when destroyed.
struct S3Stop
{
    explicit S3Stop(std::shared_ptr<BackendSlot> slot);

    ~S3Stop();

 private:
    std::shared_ptr<BackendSlot> _slot;
};

struct S3 : Reader
{
    S3(std::shared_ptr<common::s3::S3ClientWrapper> client, const Config & config);
    virtual ~S3() {}

    void read(size_t bytesize, char * buffer) override;
    void seek(size_t offset) override;

    void async_read(const common::s3::S3ClientWrapper::Params & params, common::backend_api::ObjectRequestId_t request_handle, const common::Range & range, char * buffer) override;
    common::ResponseCode async_response(std::vector<common::backend_api::Response> & responses, unsigned max_responses) override;

    size_t max_inflight_bytes() const override;

 private:
    std::shared_ptr<common::s3::S3ClientWrapper> _client;
    const Config & _config;
};

}; //namespace runai::llm::streamer::impl
