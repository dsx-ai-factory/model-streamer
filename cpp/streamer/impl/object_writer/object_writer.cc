/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/object_writer/object_writer.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "common/exception/exception.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "common/storage_uri/storage_uri.h"
#include "device/device.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

namespace
{

// Serves one file's bytes in order to the plugin, which pulls from its own threads.
struct Feed
{
    struct Piece
    {
        const char * src;
        size_t size;
    };

    std::vector<Piece> pieces;
    size_t host_pieces = 0;   // the leading pieces that are in host memory
    size_t index = 0;
    size_t offset = 0;
    std::shared_ptr<device::Device> gpu;
    device::StreamHandle stream = nullptr;
    common::ResponseCode error = common::ResponseCode::Success;

    static size_t pull(void * context, char * destination, size_t length)
    {
        auto & self = *static_cast<Feed *>(context);
        size_t filled = 0;
        while (filled < length && self.index < self.pieces.size())
        {
            const auto & piece = self.pieces[self.index];
            const size_t bytes = std::min(length - filled, piece.size - self.offset);
            if (self.index < self.host_pieces)
            {
                std::memcpy(destination + filled, piece.src + self.offset, bytes);
            }
            else
            {
                // The pulling thread is the plugin's, and may change between calls.
                auto ret = self.gpu->bind_thread();
                if (ret == common::ResponseCode::Success)
                {
                    ret = self.gpu->memcpy_d2h_async(destination + filled, piece.src + self.offset, bytes, self.stream);
                    const auto synced = self.gpu->stream_synchronize(self.stream);
                    ret = ret == common::ResponseCode::Success ? synced : ret;
                }
                if (ret != common::ResponseCode::Success)
                {
                    self.error = ret;
                    break;
                }
            }

            filled += bytes;
            self.offset += bytes;
            if (self.offset == piece.size)
            {
                ++self.index;
                self.offset = 0;
            }
        }
        return filled;
    }
};

} // namespace

ObjectWriter::ObjectWriter(Params params,
                           CredentialsProvider credentials,
                           std::shared_ptr<DeviceWriter> devices,
                           std::shared_ptr<common::Responder> responder) :
    _params(params),
    _credentials(std::move(credentials)),
    _devices(std::move(devices)),
    _responder(std::move(responder))
{}

ObjectWriter::~ObjectWriter()
{
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _stop = true;
    }
    _ready.notify_all();

    for (auto & thread : _threads)
    {
        thread.join();
    }
}

void ObjectWriter::submit(SubmissionId submission_id, unsigned file_index, FileWrite file, common::Device device)
{
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        if (_threads.empty())
        {
            for (unsigned i = 0; i < std::max(_params.threads, 1U); ++i)
            {
                _threads.emplace_back([this]() { run(); });
            }
        }
        _jobs.push_back(Job{ submission_id, file_index, std::move(file), device });
    }
    _ready.notify_one();
}

void ObjectWriter::run()
{
    std::unique_ptr<common::s3::S3ClientWrapper> client;

    while (true)
    {
        Job job;
        {
            std::unique_lock<std::mutex> lock(_mutex);
            _ready.wait(lock, [this]() { return _stop || !_jobs.empty(); });
            if (_stop)
            {
                return;
            }
            job = std::move(_jobs.front());
            _jobs.pop_front();
        }

        auto ret = common::ResponseCode::UnknownError;
        try
        {
            Feed feed;
            size_t total = 0;
            if (job.file.header_size != 0)
            {
                feed.pieces.push_back({ static_cast<const char *>(job.file.header), job.file.header_size });
                total += job.file.header_size;
            }
            feed.host_pieces = job.device.is_host() ? job.file.ranges.size() + 1 : feed.pieces.size();
            for (const auto & range : job.file.ranges)
            {
                if (range.size != 0)
                {
                    feed.pieces.push_back({ static_cast<const char *>(range.src), range.size });
                    total += range.size;
                }
            }

            ret = common::ResponseCode::Success;
            if (!job.device.is_host())
            {
                DeviceWriter::Channel channel = nullptr;
                ret = _devices->open(job.device, channel);
                if (ret == common::ResponseCode::Success)
                {
                    feed.gpu = _devices->device(channel);
                    ret = feed.gpu->bind_thread();
                }
                if (ret == common::ResponseCode::Success)
                {
                    ret = feed.gpu->stream_create(feed.stream);
                }
            }

            if (ret == common::ResponseCode::Success)
            {
                if (client == nullptr)
                {
                    client = std::make_unique<common::s3::S3ClientWrapper>(common::s3::S3ClientWrapper::Params(
                        std::make_shared<common::s3::StorageUri>(job.file.path), _credentials(),
                        _params.client_chunk_bytesize, _params.threads));
                }

                ret = client->write(job.file.path, total, &Feed::pull, &feed);
                if (ret != common::ResponseCode::Success && feed.error != common::ResponseCode::Success)
                {
                    ret = feed.error;
                }
            }

            if (feed.stream != nullptr)
            {
                feed.gpu->bind_thread();
                feed.gpu->stream_destroy(feed.stream);
            }
        }
        catch (const common::Exception & e)
        {
            ret = e.error();
        }
        catch (...)
        {
        }

        // Teardown: the responder is stopped and nobody is waiting.
        if (ret == common::ResponseCode::FinishedError)
        {
            return;
        }

        _responder->push(common::Response(job.submission_id, job.file_index, 0, ret));
    }
}

} // namespace runai::llm::streamer::impl
