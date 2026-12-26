/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/object_storage_write_worker/object_storage_write_worker.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "common/backend_api/object_storage/object_storage.h"
#include "common/exception/exception.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

namespace
{

// How long drain waits when nothing wakes it.
constexpr unsigned wait_ms = 100;
constexpr unsigned stopping_wait_ms = 5;

} // namespace

ObjectStorageWriteWorker::ObjectStorageWriteWorker(CredentialsProvider credentials_provider,
                                                   BackendProvider backend_provider,
                                                   std::shared_ptr<common::Responder> responder,
                                                   std::shared_ptr<const Config> config,
                                                   std::shared_ptr<WriteSignal> signal,
                                                   std::shared_ptr<DeviceWriter> device_writer) :
    _credentials_provider(std::move(credentials_provider)),
    _backend_provider(std::move(backend_provider)),
    _responder(std::move(responder)),
    _config(std::move(config)),
    _signal(std::move(signal)),
    _device_writer(std::move(device_writer))
{}

ObjectStorageWriteWorker::~ObjectStorageWriteWorker()
{
    auto guard = std::unique_lock<std::mutex>(_mutex);
    if (_upload != nullptr && _upload->started && !_upload->ended)
    {
        _upload->abort = true;
        _changed.notify_all();
        _changed.wait(guard, [this]() { return _upload->ended; });
    }
}

bool ObjectStorageWriteWorker::idle() const
{
    return _upload == nullptr;
}

void ObjectStorageWriteWorker::execute(WriteWorkload && workload, std::atomic<bool> & stopped)
{
    if (_upload == nullptr)
    {
        auto upload = std::make_unique<Upload>();
        upload->handle = workload.handle;
        upload->path = workload.path;
        upload->total_size = workload.total_size;

        const auto guard = std::unique_lock<std::mutex>(_mutex);
        _upload = std::move(upload);
    }
    ASSERT(_upload->handle == workload.handle) << "Write worker of handle " << _upload->handle << " received handle " << workload.handle;

    if (workload.kind == WriteWorkload::Kind::Write)
    {
        write(workload);
    }
    else
    {
        close(workload);
    }

    progress(stopped);
}

void ObjectStorageWriteWorker::write(WriteWorkload & workload)
{
    auto & upload = *_upload;

    for (auto & batch : workload.batches)
    {
        common::ResponseCode error;
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            error = upload.error;
        }

        // Ranges must continue the object where the previous one ended: the upload is one forward stream.
        size_t next = upload.next;
        for (const auto & task : batch.tasks)
        {
            if (error != common::ResponseCode::Success)
            {
                break;
            }
            if (task.info.offset != next)
            {
                LOG(ERROR) << "A range written to " << upload.path << " starts at offset " << task.info.offset << ", expected " << next;
                error = common::ResponseCode::InvalidParameterError;
                fail(error);
            }
            next += task.info.bytesize;
        }

        const DeviceSource * device = nullptr;
        if (error == common::ResponseCode::Success)
        {
            error = device_source(batch.device, device);
            if (error != common::ResponseCode::Success)
            {
                fail(error);
            }
        }

        if (error == common::ResponseCode::Success)
        {
            start();
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            error = upload.error;
        }

        if (error != common::ResponseCode::Success)
        {
            batch.handle_error(error);
            continue;
        }

        upload.next = next;
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            for (const auto & task : batch.tasks)
            {
                upload.segments.push_back(Segment{ task.destination(), task.info.bytesize, device });
            }
        }
        _changed.notify_all();
        upload.batches.push_back(std::move(batch));
    }
}

common::ResponseCode ObjectStorageWriteWorker::device_source(common::Device device, const DeviceSource * & out)
{
    out = nullptr;
    if (device.is_host())
    {
        return common::ResponseCode::Success;
    }

    const auto found = _device_sources.find(device);
    if (found != _device_sources.end())
    {
        out = &found->second;
        return common::ResponseCode::Success;
    }

    if (_device_writer == nullptr)
    {
        return common::ResponseCode::UnsupportedDeviceType;
    }

    DeviceWriter::Channel channel = nullptr;
    if (const auto ret = _device_writer->open(device, channel); ret != common::ResponseCode::Success)
    {
        return ret;
    }

    DeviceSource source;
    source.device = _device_writer->device(channel);
    if (const auto ret = source.device->bind_thread(); ret != common::ResponseCode::Success)
    {
        return ret;
    }
    device::StreamHandle stream = nullptr;
    if (const auto ret = source.device->stream_create(stream); ret != common::ResponseCode::Success)
    {
        return ret;
    }
    source.stream = device::OwnedStream(stream, device::StreamDeleter{ source.device });

    out = &_device_sources.emplace(device, std::move(source)).first->second;
    return common::ResponseCode::Success;
}

common::ResponseCode ObjectStorageWriteWorker::copy(char * dst, const char * src, size_t count, const DeviceSource * device)
{
    if (device == nullptr)
    {
        std::memcpy(dst, src, count);
        return common::ResponseCode::Success;
    }

    // The plugin's thread is not one of ours, so the context is bound on every copy.
    auto ret = device->device->bind_thread();
    if (ret == common::ResponseCode::Success)
    {
        ret = device->device->memcpy_d2h_async(dst, src, count, device->stream.get());
    }
    if (ret == common::ResponseCode::Success)
    {
        ret = device->device->stream_synchronize(device->stream.get());
    }
    return ret;
}

void ObjectStorageWriteWorker::close(const WriteWorkload & workload)
{
    auto & upload = *_upload;
    const bool commit = workload.kind == WriteWorkload::Kind::Commit;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        upload.closing = commit ? Closing::Commit : Closing::Discard;
        upload.close_id = workload.close_id;
        if (!commit)
        {
            upload.abort = true;
        }
    }
    _changed.notify_all();

    // An object with no ranges is still an object.
    if (commit)
    {
        start();
    }
}

void ObjectStorageWriteWorker::start()
{
    auto & upload = *_upload;
    if (upload.started)
    {
        return;
    }
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        if (upload.error != common::ResponseCode::Success)
        {
            return;
        }
    }

    auto ret = common::ResponseCode::Success;
    try
    {
        if (_client == nullptr)
        {
            const auto uri = std::make_shared<common::s3::StorageUri>(upload.path);
            const common::s3::S3ClientWrapper::Params params(uri, _credentials_provider(), _config->s3_block_bytesize, _config->s3_concurrency);
            _client = _backend_provider
                ? std::make_unique<common::s3::S3ClientWrapper>(_backend_provider(uri), params, true)
                : std::make_unique<common::s3::S3ClientWrapper>(common::s3::BackendContext::make(common::s3::BackendContext::get_libstreamers_plugin_type(uri)), params, true);
        }

        // Set before the call: done may run before upload_start returns.
        upload.started = true;
        ret = _client->upload_start(upload.path.c_str(), upload.total_size, source_callback, this, done_callback, this);
    }
    catch (const common::Exception & e)
    {
        ret = e.error();
    }
    catch (const std::exception &)
    {
        ret = common::ResponseCode::UnknownError;
    }

    if (ret != common::ResponseCode::Success)
    {
        LOG(ERROR) << "Failed to start the upload of " << upload.path << ": " << ret;
        upload.started = false;
        fail(ret);
    }
}

void ObjectStorageWriteWorker::fail(common::ResponseCode code)
{
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        if (_upload->error == common::ResponseCode::Success)
        {
            _upload->error = code;
        }
        _upload->abort = true;
    }
    _changed.notify_all();
}

void ObjectStorageWriteWorker::quiesce()
{
    auto guard = std::unique_lock<std::mutex>(_mutex);
    _upload->abort = true;
    _upload->segments.clear();
    _changed.notify_all();
    _changed.wait(guard, [this]() { return !_upload->copying; });
}

size_t ObjectStorageWriteWorker::source_callback(void * context, char * destination, size_t length)
{
    return static_cast<ObjectStorageWriteWorker *>(context)->source(destination, length);
}

void ObjectStorageWriteWorker::done_callback(void * context, common::ResponseCode result)
{
    static_cast<ObjectStorageWriteWorker *>(context)->done(result);
}

size_t ObjectStorageWriteWorker::source(char * destination, size_t length)
{
    auto guard = std::unique_lock<std::mutex>(_mutex);
    auto & upload = *_upload;

    size_t produced = 0;
    while (produced < length)
    {
        // An error and never a short read: a short read would publish a truncated object.
        if (upload.abort)
        {
            return common::backend_api::OBJECT_WRITE_FAILED;
        }

        const bool commit = upload.closing == Closing::Commit;
        const bool hold_last = upload.total_size != 0 && !commit;

        if (!upload.segments.empty())
        {
            auto & segment = upload.segments.front();
            size_t count = std::min(length - produced, segment.size);
            bool held = false;
            if (hold_last)
            {
                const size_t before_last = upload.total_size - 1 - upload.copied;
                held = before_last == 0;
                count = held ? 1 : std::min(count, before_last);
            }

            const char * const src = segment.src;
            const DeviceSource * const device = segment.device;
            char * const dst = held ? &upload.tail : destination + produced;

            // Not under the lock: the pool's thread must be able to queue ranges during a long copy.
            upload.copying = true;
            guard.unlock();
            const auto copied = copy(dst, src, count, device);
            guard.lock();
            upload.copying = false;
            _changed.notify_all();

            if (copied != common::ResponseCode::Success)
            {
                LOG(ERROR) << "Failed to copy a range of " << upload.path << " from its device: " << copied;
                if (upload.error == common::ResponseCode::Success)
                {
                    upload.error = copied;
                }
                upload.abort = true;
                _signal->notify();
            }

            // The ranges were dropped while this thread was copying.
            if (upload.abort)
            {
                return common::backend_api::OBJECT_WRITE_FAILED;
            }

            upload.copied += count;
            upload.tail_held = held;
            produced += held ? 0 : count;

            segment.src += count;
            segment.size -= count;
            if (segment.size == 0)
            {
                upload.segments.pop_front();
                _signal->notify();
            }
        }
        else if (upload.tail_held && commit)
        {
            destination[produced++] = upload.tail;
            upload.tail_held = false;
        }
        else if (commit)
        {
            break;
        }
        else
        {
            _changed.wait(guard);
        }
    }
    return produced;
}

void ObjectStorageWriteWorker::done(common::ResponseCode result)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    auto & upload = *_upload;
    upload.ended = true;
    upload.result = result;
    if (result != common::ResponseCode::Success && upload.error == common::ResponseCode::Success)
    {
        upload.error = result;
    }
    upload.abort = true;
    _changed.notify_all();

    // Under the lock: once it is released the worker may be destroyed.
    _signal->notify();
}

void ObjectStorageWriteWorker::drain(std::atomic<bool> & stopped)
{
    if (_upload == nullptr)
    {
        return;
    }

    if (stopped)
    {
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            _upload->abort = true;
        }
        _changed.notify_all();
    }

    _signal->wait(stopped ? stopping_wait_ms : wait_ms);
    progress(stopped);
}

void ObjectStorageWriteWorker::answer_copied()
{
    auto & upload = *_upload;
    size_t copied;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        copied = upload.copied;
    }

    while (!upload.batches.empty())
    {
        auto & batch = upload.batches.front();
        batch.finished_until(copied);
        if (batch.finished_until() < batch.tasks.size())
        {
            break;
        }
        upload.batches.pop_front();
    }
}

void ObjectStorageWriteWorker::answer_rest(common::ResponseCode code)
{
    // A range is answered only when nothing reads its memory any more.
    quiesce();
    answer_copied();
    for (auto & batch : _upload->batches)
    {
        batch.handle_error(code);
    }
    _upload->batches.clear();
}

void ObjectStorageWriteWorker::progress(bool stopped)
{
    auto & upload = *_upload;

    Closing closing;
    common::ResponseCode error;
    common::ResponseCode result;
    bool ended;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        closing = upload.closing;
        error = upload.error;
        result = upload.result;
        ended = upload.ended;
    }

    answer_copied();

    if (closing == Closing::Discard)
    {
        answer_rest(common::ResponseCode::WriteDiscarded);
    }
    else if (error != common::ResponseCode::Success)
    {
        answer_rest(error);
    }

    if (upload.started && !ended)
    {
        return;
    }

    if (closing != Closing::None)
    {
        const auto code = closing == Closing::Discard ? common::ResponseCode::Success
                        : error != common::ResponseCode::Success ? error
                        : result;
        LOG(DEBUG) << "Write of " << upload.path << " ended: " << code;

        SubmissionId close_id;
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            close_id = upload.close_id;
            _upload.reset();
        }
        _responder->push(common::Response(close_id, 0, 0, code));
    }
    else if (stopped)
    {
        answer_rest(common::ResponseCode::FinishedError);
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        _upload.reset();
    }
}

}; // namespace runai::llm::streamer::impl
