/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/device/device.h"
#include "common/responder/responder.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/submission/submission_id.h"
#include "streamer/impl/device_io/device_writer/device_writer.h"

namespace runai::llm::streamer::impl
{

struct WriteRange
{
    const void * src;   // on the submission's device
    size_t size;
};

// One object to create: an optional header in host memory, followed by the ranges in order.
struct FileWrite
{
    std::string path;
    const void * header = nullptr;
    size_t header_size = 0;
    std::vector<WriteRange> ranges;
};

// Writes objects to object storage from host or device memory, one file per thread. Exactly one
// response is pushed per file, when its object is published or its upload has failed.
class ObjectWriter
{
 public:
    using CredentialsProvider = std::function<common::s3::Credentials()>;

    struct Params
    {
        unsigned threads;
        size_t client_chunk_bytesize;   // S3ClientWrapper::Params::chunk_bytesize
    };

    ObjectWriter(Params params,
                 CredentialsProvider credentials,
                 std::shared_ptr<DeviceWriter> devices,
                 std::shared_ptr<common::Responder> responder);

    // Joins the threads, each after the file it is uploading.
    ~ObjectWriter();

    ObjectWriter(const ObjectWriter &) = delete;
    ObjectWriter & operator=(const ObjectWriter &) = delete;

    void submit(SubmissionId submission_id, unsigned file_index, FileWrite file, common::Device device);

 private:
    struct Job
    {
        SubmissionId submission_id;
        unsigned file_index;
        FileWrite file;
        common::Device device;
    };

    void run();

    const Params _params;
    const CredentialsProvider _credentials;
    const std::shared_ptr<DeviceWriter> _devices;
    const std::shared_ptr<common::Responder> _responder;

    std::mutex _mutex;
    std::condition_variable _ready;
    std::deque<Job> _jobs;
    bool _stop = false;
    std::vector<std::thread> _threads;
};

} // namespace runai::llm::streamer::impl
