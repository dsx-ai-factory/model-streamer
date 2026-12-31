/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "common/responder/responder.h"
#include "common/response_code/response_code.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "common/storage_uri/storage_uri.h"
#include "device/device.h"
#include "device/owned/owned.h"
#include "streamer/impl/batch/batch.h"
#include "streamer/impl/config/config/config.h"
#include "streamer/impl/device_io/device_writer/device_writer.h"
#include "streamer/impl/write/write_pools/write_backend_pools.h"
#include "streamer/impl/write/write_workload/write_workload.h"
#include "utils/threadpool/threadpool.h"

namespace runai::llm::streamer::impl
{

// Writes one object at a time to object storage, as one upload that the plugin reads through a callback.
//
// Two threads meet here. The pool's thread runs execute and drain: it starts the upload, queues the ranges
// handed over, and sends every response. A thread of the plugin runs source and done: it copies the bytes
// out of the caller's memory, and waits inside source when the caller has handed over nothing more.
//
// The worker holds one client for its whole life, because the plugin runs one upload at a time on a client.
//
// A range on a device is copied by the plugin's thread from the device straight into the plugin's
// buffer, on the stream that the streamer's writes share on that device. The worker waits for each copy
// with an event of its own.
class ObjectStorageWriteWorker : public utils::Worker<WriteWorkload>
{
 public:
    using CredentialsProvider = std::function<common::s3::Credentials()>;
    using BackendProvider = std::function<std::shared_ptr<common::s3::BackendContext>(const std::shared_ptr<common::s3::StorageUri> &)>;

    // backend_provider returns the streamer's backend context; null builds the client with a context of its own.
    // signal is notified by the pool after it queues a workload for this worker.
    // device_writer opens the device of a range whose source is not host memory; null refuses such ranges.
    ObjectStorageWriteWorker(CredentialsProvider credentials_provider,
                             BackendProvider backend_provider,
                             std::shared_ptr<common::Responder> responder,
                             std::shared_ptr<const Config> config,
                             std::shared_ptr<WriteSignal> signal,
                             std::shared_ptr<DeviceWriter> device_writer = nullptr);

    // Waits for the end of an upload that is still running, after making its source fail. The thread of a
    // pool leaves only when no upload runs, so this waits only for a worker that is used without a pool.
    ~ObjectStorageWriteWorker() override;

    void execute(WriteWorkload && workload, std::atomic<bool> & stopped) override;

    // Waits for a workload or for progress of the upload, then sends the responses that are due. When the
    // pool stops, the source of the upload fails, with a commit or without one.
    void drain(std::atomic<bool> & stopped) override;

    bool idle() const override;

 protected:
    // Asks the store to upload path. The store reads the bytes through source_callback and reports the end
    // through done_callback, both with this worker as their context. Virtual for a test that has no plugin.
    virtual common::ResponseCode upload_start(const std::string & path, size_t total_size);

    static size_t source_callback(void * context, char * destination, size_t length);
    static void done_callback(void * context, common::ResponseCode result);

 private:
    enum class Closing { None, Commit, Discard };

    // A device that ranges are copied from: the stream the streamer's writes share on it, and this worker's
    // event for its copies.
    struct DeviceSource
    {
        std::shared_ptr<device::Device> device;
        device::StreamHandle stream = nullptr;
        device::OwnedEvent event;
    };

    // Bytes of one range not yet copied out of the caller's memory.
    struct Segment
    {
        const char * src;
        size_t size;
        const DeviceSource * device;   // null for host memory
    };

    // The write in progress.
    struct Upload
    {
        WriteHandle handle = 0;
        std::string path;
        size_t total_size = 0;   // 0 when not known

        // Used by the pool's thread only.
        std::deque<Batch> batches;   // ranges not answered yet, in offset order
        size_t next = 0;             // offset the next range must start at
        bool started = false;        // the plugin was asked to upload

        // Guarded by the worker's mutex.
        std::deque<Segment> segments;
        size_t copied = 0;           // bytes copied out of the caller's memory
        bool copying = false;        // the plugin's thread reads the caller's memory now
        char tail = 0;               // the last byte of an object of known size,
        bool tail_held = false;      // kept until a commit so that the plugin cannot finish early
        Closing closing = Closing::None;
        SubmissionId close_id = 0;
        bool abort = false;          // source must fail
        common::ResponseCode error = common::ResponseCode::Success;   // why the upload failed
        bool ended = false;          // done was called
        common::ResponseCode result = common::ResponseCode::Success;
    };

    size_t source(char * destination, size_t length);
    void done(common::ResponseCode result);

    // Starts the write of a handle on its first workload, then queues the ranges or records the close.
    void take(WriteWorkload & workload);

    // Answers a workload that take could not handle with code, and fails the upload it belongs to.
    void refuse(WriteWorkload & workload, common::ResponseCode code);

    void write(WriteWorkload & workload);

    // A commit fails the upload when it received fewer bytes than were handed over to the streamer.
    void close(const WriteWorkload & workload);

    // The device of a batch, opened with a stream on first use. Null for host memory.
    common::ResponseCode device_source(common::Device device, const DeviceSource * & out);

    // Copies count bytes of a range to dst, from the host or from a device. Called without the lock.
    static common::ResponseCode copy(char * dst, const char * src, size_t count, const DeviceSource * device);

    // Asks the plugin to upload, once. A failure fails the upload.
    void start();

    // Fails the upload; its source fails from now on.
    void fail(common::ResponseCode code);

    // Makes source fail and waits until the plugin's thread is out of the caller's memory.
    void quiesce();

    // Answers the ranges that are fully copied.
    void answer_copied();

    // Answers every range not yet answered with code.
    void answer_rest(common::ResponseCode code);

    // Sends the responses that are due, and ends the write when its upload has ended.
    void progress(bool stopped);

    CredentialsProvider _credentials_provider;
    BackendProvider _backend_provider;
    std::shared_ptr<common::Responder> _responder;
    std::shared_ptr<const Config> _config;
    std::shared_ptr<WriteSignal> _signal;
    std::shared_ptr<DeviceWriter> _device_writer;

    // Filled by the pool's thread; an entry never moves, so the plugin's thread may use one it was given.
    std::map<common::Device, DeviceSource> _device_sources;

    std::unique_ptr<common::s3::S3ClientWrapper> _client;

    std::mutex _mutex;
    std::condition_variable _changed;
    std::unique_ptr<Upload> _upload;
};

}; // namespace runai::llm::streamer::impl
