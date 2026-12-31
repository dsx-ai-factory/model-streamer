/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/object_storage_write_worker/object_storage_write_worker.h"

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "device/mock/mock_device.h"
#include "streamer/impl/request/request.h"
#include "streamer/impl/task/task.h"
#include "utils/dylib/dylib.h"
#include "utils/random/random.h"

namespace runai::llm::streamer::impl
{

namespace
{

using Code = common::ResponseCode;

constexpr size_t NOT_STORED = static_cast<size_t>(-1);

// The write worker with a source on a device: the mock device, whose memory is host memory, and the mock
// S3 plugin, which keeps the objects it stored.
struct WriteWorkerDeviceTest : ::testing::Test
{
    WriteWorkerDeviceTest() :
        backend(std::make_shared<device::MockBackend>()),
        writer(std::make_shared<DeviceWriter>([this](common::DeviceType type) -> DeviceWriter::BackendFactory
        {
            if (type != common::DeviceType::Cuda)
            {
                return {};
            }
            return [this]() { return backend; };
        })),
        responder(std::make_shared<common::Responder>(0, common::QueueMode::PERSISTENT)),
        config(std::make_shared<Config>()),
        pools(std::make_unique<WriteBackendPools>([this](std::shared_ptr<WriteSignal> signal) -> std::unique_ptr<utils::Worker<WriteWorkload>>
        {
            return std::make_unique<ObjectStorageWriteWorker>([]() { return common::s3::Credentials(); }, nullptr,
                                                              responder, config, std::move(signal), writer);
        }))
    {
        pools->assign(handle);
    }

    void TearDown() override
    {
        pools.reset();
        common::s3::S3ClientWrapper::shutdown();
        mock.dlsym<void(*)()>("runai_mock_s3_cleanup")();
    }

    // The mock device for an ordinal, opened so that a test can set its knobs before any copy.
    std::shared_ptr<device::MockDevice> device(unsigned ordinal)
    {
        DeviceWriter::Channel channel = nullptr;
        EXPECT_EQ(writer->open(common::Device::cuda(ordinal), channel), Code::Success);
        return backend->opened(ordinal);
    }

    void write(SubmissionId id, const std::vector<uint8_t> & data, const std::vector<std::pair<size_t, size_t>> & ranges,
               common::Device source)
    {
        Tasks tasks;
        for (unsigned index = 0; index < ranges.size(); ++index)
        {
            const auto & [offset, size] = ranges[index];
            auto request = std::make_shared<Request>(offset, 0, index, 1, size, const_cast<char *>(reinterpret_cast<const char *>(data.data())) + offset);
            tasks.emplace_back(std::move(request), offset, size, 0);
        }

        const common::s3::S3ClientWrapper::Params params(std::make_shared<common::s3::StorageUri>(path), 1024, 1);
        WriteWorkload workload(handle, WriteWorkload::Kind::Write, path, total_size);
        workload.batches.emplace_back(id, 0, 0, path, params, std::move(tasks), responder, config, std::numeric_limits<size_t>::max(), source);

        for (const auto & range : ranges)
        {
            accepted += range.second;
        }
        responder->increment(ranges.size());
        pools->push(std::move(workload));
    }

    void close(SubmissionId id, bool commit)
    {
        responder->increment(1);
        pools->push(WriteWorkload(handle, commit ? WriteWorkload::Kind::Commit : WriteWorkload::Kind::Discard, path, total_size, id, accepted));
    }

    // The codes of `count` responses of one submission, by range index.
    std::map<unsigned, Code> answers(SubmissionId id, unsigned count)
    {
        std::map<unsigned, Code> codes;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto response = responder->pop(30000);
            EXPECT_EQ(response.submission_id, id);
            codes[response.index] = response.ret;
        }
        return codes;
    }

    size_t stored_size()
    {
        return mock.dlsym<size_t(*)(const char *)>("runai_mock_s3_object_size")(path.c_str());
    }

    std::vector<uint8_t> stored()
    {
        const auto size = stored_size();
        std::vector<uint8_t> object(size == NOT_STORED ? 0 : size);
        mock.dlsym<size_t(*)(const char *, char *, size_t)>("runai_mock_s3_read_object")(path.c_str(), reinterpret_cast<char *>(object.data()), object.size());
        return object;
    }

    utils::Dylib mock{"libstreamers3.so"};
    std::shared_ptr<device::MockBackend> backend;
    std::shared_ptr<DeviceWriter> writer;
    std::shared_ptr<common::Responder> responder;
    std::shared_ptr<const Config> config;
    std::unique_ptr<WriteBackendPools> pools;

    const WriteHandle handle = 1;
    const std::string path = "s3://bucket/" + utils::random::string();
    size_t total_size = 0;
    size_t accepted = 0;   // bytes handed over by the write calls
};

TEST_F(WriteWorkerDeviceTest, DeviceRangesAreCopiedFromTheDevice)
{
    const auto data = utils::random::buffer(10000);
    total_size = data.size();
    const auto gpu = device(0);
    const unsigned streams_before = gpu->streams_created;
    const unsigned events_before = gpu->events_created;

    write(1, data, {{0, 4000}, {4000, 5999}, {9999, 1}}, common::Device::cuda(0));
    for (const auto & [index, code] : answers(1, 3))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }
    EXPECT_EQ(stored_size(), NOT_STORED);

    close(2, true);
    EXPECT_EQ(answers(2, 1).at(0), Code::Success);
    EXPECT_EQ(stored(), data);

    EXPECT_GE(gpu->host_copies, 3u);
    EXPECT_EQ(gpu->copies, 0u) << "nothing goes to the device, and nothing is staged";
    EXPECT_EQ(gpu->streams_created, streams_before + 1) << "one stream for the writes from the device";
    EXPECT_EQ(gpu->events_created, events_before + 1) << "one event of the worker's own";
    EXPECT_GE(gpu->event_syncs, 3u) << "every copy is waited for";
    EXPECT_EQ(gpu->foreign_records, 0u);
    EXPECT_GE(gpu->bind_calls, 1u);
}

TEST_F(WriteWorkerDeviceTest, HostAndDeviceRangesMakeOneObject)
{
    const auto data = utils::random::buffer(6000);
    const auto gpu = device(1);

    write(1, data, {{0, 2000}}, common::Device::host());
    write(2, data, {{2000, 3000}}, common::Device::cuda(1));
    write(3, data, {{5000, 1000}}, common::Device::host());
    EXPECT_EQ(answers(1, 1).at(0), Code::Success);
    EXPECT_EQ(answers(2, 1).at(0), Code::Success);
    EXPECT_EQ(answers(3, 1).at(0), Code::Success);

    close(4, true);
    EXPECT_EQ(answers(4, 1).at(0), Code::Success);
    EXPECT_EQ(stored(), data);
    EXPECT_GE(gpu->host_copies, 1u);
}

TEST_F(WriteWorkerDeviceTest, RangesFromSeveralDevicesMakeOneObject)
{
    const auto data = utils::random::buffer(8000);
    total_size = data.size();
    const std::vector<std::shared_ptr<device::MockDevice>> gpus = { device(0), device(1), device(2) };
    std::vector<unsigned> streams_before;
    std::vector<unsigned> events_before;
    for (const auto & gpu : gpus)
    {
        streams_before.push_back(gpu->streams_created);
        events_before.push_back(gpu->events_created);
    }

    write(1, data, {{0, 2000}}, common::Device::cuda(0));
    write(2, data, {{2000, 2000}}, common::Device::cuda(1));
    write(3, data, {{4000, 2000}}, common::Device::cuda(0));
    write(4, data, {{6000, 2000}}, common::Device::cuda(2));
    for (SubmissionId id = 1; id <= 4; ++id)
    {
        EXPECT_EQ(answers(id, 1).at(0), Code::Success) << "submission " << id;
    }

    close(5, true);
    EXPECT_EQ(answers(5, 1).at(0), Code::Success);
    EXPECT_EQ(stored(), data);

    EXPECT_GE(gpus[0]->host_copies, 2u);
    EXPECT_GE(gpus[1]->host_copies, 1u);
    EXPECT_GE(gpus[2]->host_copies, 1u);
    for (unsigned i = 0; i < gpus.size(); ++i)
    {
        EXPECT_EQ(gpus[i]->streams_created, streams_before[i] + 1) << "one stream for the writes from device " << i;
        EXPECT_EQ(gpus[i]->events_created, events_before[i] + 1) << "one event for device " << i << ", kept for its later ranges";
    }
}

TEST_F(WriteWorkerDeviceTest, FailedDeviceCopyFailsTheUpload)
{
    mock.dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1000);
    const auto data = utils::random::buffer(3000);
    total_size = data.size();
    const auto gpu = device(0);
    gpu->fail_d2h_from = 2;

    write(1, data, {{0, 1000}, {1000, 1000}, {2000, 1000}}, common::Device::cuda(0));
    const auto codes = answers(1, 3);
    EXPECT_EQ(codes.at(0), Code::Success);
    EXPECT_EQ(codes.at(1), Code::DeviceTransferError);
    EXPECT_EQ(codes.at(2), Code::DeviceTransferError);

    close(2, true);
    EXPECT_EQ(answers(2, 1).at(0), Code::DeviceTransferError);
    EXPECT_EQ(stored_size(), NOT_STORED);
}

TEST_F(WriteWorkerDeviceTest, CopyThatCannotBeWaitedForFailsTheUpload)
{
    const auto data = utils::random::buffer(2000);
    total_size = data.size();
    const auto gpu = device(0);
    gpu->fail_event_synchronize = true;

    write(1, data, {{0, 2000}}, common::Device::cuda(0));
    EXPECT_EQ(answers(1, 1).at(0), Code::DeviceDriverError) << "the source may still be read";

    close(2, true);
    EXPECT_EQ(answers(2, 1).at(0), Code::DeviceDriverError);
    EXPECT_EQ(stored_size(), NOT_STORED);
}

TEST_F(WriteWorkerDeviceTest, CopyWithoutAnEventFailsTheUploadAfterTheStreamIsDrained)
{
    const auto data = utils::random::buffer(2000);
    total_size = data.size();
    const auto gpu = device(0);
    gpu->fail_event_record = true;
    const unsigned drains_before = gpu->stream_syncs;

    write(1, data, {{0, 2000}}, common::Device::cuda(0));
    EXPECT_EQ(answers(1, 1).at(0), Code::DeviceTransferError);
    EXPECT_GE(gpu->stream_syncs, drains_before + 1) << "the copy must not outlive the callback";

    close(2, true);
    EXPECT_EQ(answers(2, 1).at(0), Code::DeviceTransferError);
    EXPECT_EQ(stored_size(), NOT_STORED);
}

TEST_F(WriteWorkerDeviceTest, CopyWithoutAnEventOnAStreamThatCannotBeDrainedFailsTheUpload)
{
    const auto data = utils::random::buffer(2000);
    total_size = data.size();
    const auto gpu = device(0);
    gpu->fail_event_record = true;
    gpu->fail_stream_synchronize = true;

    write(1, data, {{0, 2000}}, common::Device::cuda(0));
    EXPECT_EQ(answers(1, 1).at(0), Code::DeviceDriverError) << "the source may still be read";

    close(2, true);
    EXPECT_EQ(answers(2, 1).at(0), Code::DeviceDriverError);
    EXPECT_EQ(stored_size(), NOT_STORED);
}

TEST_F(WriteWorkerDeviceTest, DeviceThatCannotBeOpenedFailsTheUpload)
{
    const auto data = utils::random::buffer(1000);

    // the mock backend has four devices
    write(1, data, {{0, 1000}}, common::Device::cuda(9));
    EXPECT_NE(answers(1, 1).at(0), Code::Success);

    close(2, true);
    EXPECT_NE(answers(2, 1).at(0), Code::Success);
    EXPECT_EQ(stored_size(), NOT_STORED);
    EXPECT_EQ(mock.dlsym<size_t(*)()>("runai_mock_s3_uploads")(), 0u);
}

TEST_F(WriteWorkerDeviceTest, DiscardStopsADeviceUpload)
{
    const auto data = utils::random::buffer(5000);
    total_size = data.size();
    device(0);

    write(1, data, {{0, 2000}}, common::Device::cuda(0));
    EXPECT_EQ(answers(1, 1).at(0), Code::Success);

    close(2, false);
    EXPECT_EQ(answers(2, 1).at(0), Code::Success);
    EXPECT_EQ(stored_size(), NOT_STORED);
}

} // namespace

}; // namespace runai::llm::streamer::impl
