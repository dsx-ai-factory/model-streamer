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
    // The pool drops a workload whose execute throws, and its ranges would have no response.
    try
    {
        take(workload);
    }
    catch (const common::Exception & e)
    {
        refuse(workload, e.error());
    }
    catch (...)
    {
        refuse(workload, common::ResponseCode::UnknownError);
    }

    if (_upload != nullptr)
    {
        progress(stopped);
    }
}

void ObjectStorageWriteWorker::take(WriteWorkload & workload)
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
}

void ObjectStorageWriteWorker::refuse(WriteWorkload & workload, common::ResponseCode code)
{
    LOG(ERROR) << "Failed to handle a workload of write handle " << workload.handle << ": " << code;

    const bool own = _upload != nullptr && _upload->handle == workload.handle;
    if (own)
    {
        fail(code);

        // Before the ranges of the workload are answered: some may be queued for the plugin's thread.
        answer_rest(code);
    }

    // The batches before these were answered, or belong to the upload and were answered with it.
    for (size_t index = workload.handled; index < workload.batches.size(); ++index)
    {
        workload.batches[index].handle_error(code, Batch::Operation::Write);
    }

    // A close that reached the upload is answered when the upload ends.
    if (workload.kind != WriteWorkload::Kind::Write && !own)
    {
        _responder->push(common::Response(workload.close_id, 0, 0, code));
    }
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
            batch.handle_error(error, Batch::Operation::Write);
            ++workload.handled;
            continue;
        }

        upload.next = next;
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            for (const auto & task : batch.tasks)
            {
                // A range of no bytes has nothing to copy, and its source may be null.
                if (task.info.bytesize != 0)
                {
                    upload.segments.push_back(Segment{ task.destination(), task.info.bytesize, device });
                }
            }
        }
        _changed.notify_all();
        upload.batches.push_back(std::move(batch));
        ++workload.handled;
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
    if (const auto ret = _device_writer->source_stream(channel, source.stream); ret != common::ResponseCode::Success)
    {
        return ret;
    }
    if (const auto ret = source.device->bind_thread(); ret != common::ResponseCode::Success)
    {
        return ret;
    }
    device::EventHandle event = nullptr;
    if (const auto ret = source.device->event_create(event); ret != common::ResponseCode::Success)
    {
        return ret;
    }
    source.event = device::OwnedEvent(event, device::EventDeleter{ source.device });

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
        ret = device->device->memcpy_d2h_async(dst, src, count, device->stream);
    }
    if (ret != common::ResponseCode::Success)
    {
        return ret;
    }

    // The driver ends a copy into ordinary memory, which dst is, before the call returns. The waits cover one that does not.
    ret = device->device->event_record(device->event.get(), device->stream);
    if (ret != common::ResponseCode::Success)
    {
        // The copy is on the stream with no event to mark it, so the whole stream is waited for.
        if (device->device->stream_synchronize(device->stream) != common::ResponseCode::Success)
        {
            return common::ResponseCode::DeviceDriverError;
        }
        return ret;
    }

    // DeviceDriverError tells the caller that its source may still be read, as it does for the destination of a read.
    if (device->device->event_synchronize(device->event.get()) != common::ResponseCode::Success)
    {
        return common::ResponseCode::DeviceDriverError;
    }
    return common::ResponseCode::Success;
}

void ObjectStorageWriteWorker::close(const WriteWorkload & workload)
{
    auto & upload = *_upload;
    const bool commit = workload.kind == WriteWorkload::Kind::Commit;

    // A workload that was lost on its way here must not become an object that misses its bytes.
    const bool lost = commit && workload.accepted != upload.next;
    if (lost)
    {
        LOG(ERROR) << "Cannot commit " << upload.path << ": " << upload.next << " of the " << workload.accepted << " bytes handed over reached its upload";
    }

    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        upload.closing = commit ? Closing::Commit : Closing::Discard;
        upload.close_id = workload.close_id;

        // In one step with the commit: the plugin's thread ends the object as soon as it sees a commit.
        if (lost && upload.error == common::ResponseCode::Success)
        {
            upload.error = common::ResponseCode::UnknownError;
        }
        if (!commit || lost)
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
        // Set before the call: done may run before upload_start returns.
        upload.started = true;
        ret = upload_start(upload.path, upload.total_size);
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

common::ResponseCode ObjectStorageWriteWorker::upload_start(const std::string & path, size_t total_size)
{
    if (_client == nullptr)
    {
        const auto uri = std::make_shared<common::s3::StorageUri>(path);
        const common::s3::S3ClientWrapper::Params params(uri, _credentials_provider(), _config->s3_block_bytesize, _config->s3_concurrency);
        _client = _backend_provider
            ? std::make_unique<common::s3::S3ClientWrapper>(_backend_provider(uri), params, true)
            : std::make_unique<common::s3::S3ClientWrapper>(common::s3::BackendContext::make(common::s3::BackendContext::get_libstreamers_plugin_type(uri)), params, true);
    }

    return _client->upload_start(path.c_str(), total_size, source_callback, this, done_callback, this);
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

            // Before the store reports the failure that this abort causes: the ranges of an object that is
            // still open are answered as ended by the streamer.
            if (_upload->closing == Closing::None && _upload->error == common::ResponseCode::Success)
            {
                _upload->error = common::ResponseCode::FinishedError;
            }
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
        batch.handle_error(code, Batch::Operation::Write);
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
        }

        // Before the upload is dropped: a response that could not be sent is sent again by the next drain.
        _responder->push(common::Response(close_id, 0, 0, code));

        const auto guard = std::unique_lock<std::mutex>(_mutex);
        _upload.reset();
    }
    else if (stopped)
    {
        answer_rest(common::ResponseCode::FinishedError);
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        _upload.reset();
    }
}

}; // namespace runai::llm::streamer::impl
