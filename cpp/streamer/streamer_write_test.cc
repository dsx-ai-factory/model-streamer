/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/streamer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/exception/exception.h"
#include "common/response_code/response_code.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "common/submission/submission_id.h"

#include "utils/dylib/dylib.h"
#include "utils/fail_allocation/fail_allocation.h"
#include "utils/random/random.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer
{

namespace
{

using Code = common::ResponseCode;

constexpr unsigned RESPONSE_TIMEOUT_MS = 30000;
constexpr size_t NOT_STORED = static_cast<size_t>(-1);

// The write calls of the C API against the mock S3 plugin, which keeps the objects it stored.
struct StreamerWriteTest : ::testing::Test
{
    struct Answer
    {
        SubmissionId id = 0;
        unsigned file_index = 0;
        unsigned index = 0;
        Code code = Code::UnknownError;
        bool done = false;
    };

    void SetUp() override
    {
        start();
    }

    void TearDown() override
    {
        // A test that failed may have left the uploads held, and the end of the streamer waits for them.
        hold_uploads(false);
        end();
        mock.dlsym<void(*)()>("runai_mock_s3_cleanup")();
    }

    void start()
    {
        ASSERT_EQ(runai_file_streamer_start(&streamer), static_cast<int>(Code::Success));
    }

    void end()
    {
        if (streamer != nullptr)
        {
            runai_file_streamer_end(streamer);
            streamer = nullptr;
        }
    }

    static std::string new_path()
    {
        return "s3://bucket/" + utils::random::string();
    }

    Code open(const std::string & path, size_t total_size, uint64_t & handle)
    {
        return static_cast<Code>(runai_file_streamer_write_open(streamer, path.c_str(), total_size, &handle));
    }

    uint64_t open(const std::string & path, size_t total_size)
    {
        uint64_t handle = 0;
        EXPECT_EQ(open(path, total_size, handle), Code::Success);
        return handle;
    }

    // One call with the ranges of one handle: (offset, size) pairs of `data`.
    Code write(uint64_t handle, const std::vector<uint8_t> & data, const std::vector<std::pair<size_t, size_t>> & ranges,
               SubmissionId * id = nullptr)
    {
        unsigned num_ranges = ranges.size();
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<void *> sources;
        for (const auto & [offset, size] : ranges)
        {
            offsets.push_back(offset);
            sizes.push_back(size);
            // Inside the buffer also for an offset that the call is to refuse.
            sources.push_back(const_cast<uint8_t *>(data.data()) + std::min(offset, data.size()));
        }

        SubmissionId submission_id = 0;
        const auto ret = runai_file_streamer_write_request(streamer, &submission_id, 1, &handle, &num_ranges, offsets.data(),
                                                           sizes.data(), sources.data(), RunaiFileStreamerDevice{});
        if (id != nullptr)
        {
            *id = submission_id;
        }
        return static_cast<Code>(ret);
    }

    Code close(uint64_t handle, bool commit, SubmissionId * id = nullptr)
    {
        SubmissionId submission_id = 0;
        const auto ret = runai_file_streamer_write_close(streamer, &submission_id, handle, commit ? 1 : 0);
        if (id != nullptr)
        {
            *id = submission_id;
        }
        return static_cast<Code>(ret);
    }

    Answer next(unsigned timeout_ms = RESPONSE_TIMEOUT_MS)
    {
        Answer answer;
        int done = 0;
        answer.code = static_cast<Code>(runai_file_streamer_response(streamer, &answer.id, &answer.file_index, &answer.index, &done, timeout_ms));
        answer.done = done != 0;
        return answer;
    }

    // Collects `count` responses of one submission and returns their codes by range index.
    std::map<unsigned, Code> answers(SubmissionId id, unsigned count)
    {
        std::map<unsigned, Code> codes;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto answer = next();
            EXPECT_EQ(answer.id, id);
            EXPECT_EQ(answer.done, i + 1 == count);
            EXPECT_TRUE(codes.emplace(answer.index, answer.code).second);
        }
        return codes;
    }

    void expect_close(SubmissionId id, Code code)
    {
        const auto answer = next();
        EXPECT_EQ(answer.id, id);
        EXPECT_EQ(answer.code, code);
        EXPECT_EQ(answer.file_index, 0u);
        EXPECT_EQ(answer.index, 0u);
        EXPECT_TRUE(answer.done);
    }

    size_t stored_size(const std::string & path)
    {
        return mock.dlsym<size_t(*)(const char *)>("runai_mock_s3_object_size")(path.c_str());
    }

    std::vector<uint8_t> stored(const std::string & path)
    {
        const auto size = stored_size(path);
        std::vector<uint8_t> object(size == NOT_STORED ? 0 : size);
        mock.dlsym<size_t(*)(const char *, char *, size_t)>("runai_mock_s3_read_object")(path.c_str(), reinterpret_cast<char *>(object.data()), object.size());
        return object;
    }

    void hold_uploads(bool hold)
    {
        mock.dlsym<void(*)(bool)>("runai_mock_s3_hold_uploads")(hold);
    }

    // Uploads that start from now ask for one byte at a time, with a pause before each. Such an upload takes
    // seconds, and it sees an abort at its next byte.
    void slow_uploads()
    {
        mock.dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1);
        mock.dlsym<void(*)(unsigned)>("runai_mock_s3_set_upload_part_delay_ms")(2);
    }

    utils::temp::Env enabled{"RUNAI_STREAMER_WRITE_ENABLED", "1"};
    utils::Dylib mock{"libstreamers3.so"};
    void * streamer = nullptr;
};

TEST_F(StreamerWriteTest, CommitPublishesTheObject)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(10000);
    const auto handle = open(path, data.size());

    SubmissionId first = 0;
    SubmissionId second = 0;
    ASSERT_EQ(write(handle, data, {{0, 1000}, {1000, 3000}, {4000, 1}}, &first), Code::Success);
    ASSERT_EQ(write(handle, data, {{4001, 5000}, {9001, 999}}, &second), Code::Success);
    EXPECT_NE(first, second);

    // every range is answered before the commit, also the one that holds the last byte
    for (const auto & [index, code] : answers(first, 3))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }
    for (const auto & [index, code] : answers(second, 2))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }
    EXPECT_EQ(stored_size(path), NOT_STORED);
    EXPECT_EQ(next(200).code, Code::TimedOut);
    EXPECT_EQ(stored_size(path), NOT_STORED);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

// A commit can follow the ranges at once: the close is answered after every range.
TEST_F(StreamerWriteTest, CommitDoesNotWaitForRangeResponses)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(5 * 1024 * 1024 + 3);
    const auto handle = open(path, data.size());

    SubmissionId ranges = 0;
    SubmissionId close_id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1024}, {1024, 4 * 1024 * 1024}, {1024 + 4 * 1024 * 1024, data.size() - 1024 - 4 * 1024 * 1024}}, &ranges), Code::Success);
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);

    for (const auto & [index, code] : answers(ranges, 3))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

TEST_F(StreamerWriteTest, ObjectOfUnknownSize)
{
    for (size_t size : {size_t(1), size_t(4096), size_t(3 * 1024 * 1024 + 7)})
    {
        const auto path = new_path();
        const auto data = utils::random::buffer(size);
        const auto handle = open(path, 0);

        SubmissionId ranges = 0;
        ASSERT_EQ(write(handle, data, {{0, size / 2 + 1}}, &ranges), Code::Success);
        EXPECT_EQ(answers(ranges, 1).at(0), Code::Success);
        if (size / 2 + 1 < size)
        {
            ASSERT_EQ(write(handle, data, {{size / 2 + 1, size - size / 2 - 1}}, &ranges), Code::Success);
            EXPECT_EQ(answers(ranges, 1).at(0), Code::Success);
        }
        EXPECT_EQ(stored_size(path), NOT_STORED);

        SubmissionId close_id = 0;
        ASSERT_EQ(close(handle, true, &close_id), Code::Success);
        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(path), data);
    }
}

TEST_F(StreamerWriteTest, EmptyObject)
{
    const auto path = new_path();
    const auto handle = open(path, 0);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), 0u);
}

TEST_F(StreamerWriteTest, RangesOfNoBytesAreAnswered)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1000);
    const auto handle = open(path, data.size());

    // before the bytes, between them and after the last one
    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 0}, {0, 600}, {600, 0}, {600, 400}, {1000, 0}}, &id), Code::Success);
    for (const auto & [index, code] : answers(id, 5))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);

    // alone in a call, with no source
    const auto empty_path = new_path();
    uint64_t empty = open(empty_path, 0);
    unsigned num_ranges = 1;
    size_t offset = 0;
    size_t size = 0;
    void * source = nullptr;
    ASSERT_EQ(runai_file_streamer_write_request(streamer, &id, 1, &empty, &num_ranges, &offset, &size, &source, RunaiFileStreamerDevice{}),
              static_cast<int>(Code::Success));
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);

    ASSERT_EQ(close(empty, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(empty_path), 0u);
}

TEST_F(StreamerWriteTest, SeveralObjectsInOneCall)
{
    const std::vector<std::string> paths = {new_path(), new_path(), new_path()};
    const std::vector<std::vector<uint8_t>> data = {utils::random::buffer(3000), utils::random::buffer(10), utils::random::buffer(70000)};
    std::vector<uint64_t> handles;
    for (unsigned i = 0; i < paths.size(); ++i)
    {
        handles.push_back(open(paths[i], data[i].size()));
    }

    // two ranges for the first object, one for each of the others
    std::vector<unsigned> num_ranges = {2, 1, 1};
    std::vector<size_t> offsets = {0, 1000, 0, 0};
    std::vector<size_t> sizes = {1000, 2000, 10, 70000};
    std::vector<void *> sources = {
        const_cast<uint8_t *>(data[0].data()), const_cast<uint8_t *>(data[0].data()) + 1000,
        const_cast<uint8_t *>(data[1].data()), const_cast<uint8_t *>(data[2].data())};

    SubmissionId id = 0;
    ASSERT_EQ(runai_file_streamer_write_request(streamer, &id, 3, handles.data(), num_ranges.data(), offsets.data(), sizes.data(),
                                                sources.data(), RunaiFileStreamerDevice{}), static_cast<int>(Code::Success));

    std::map<std::pair<unsigned, unsigned>, Code> seen;
    for (unsigned i = 0; i < 4; ++i)
    {
        const auto answer = next();
        EXPECT_EQ(answer.id, id);
        EXPECT_EQ(answer.done, i == 3);
        seen[{answer.file_index, answer.index}] = answer.code;
    }
    const std::map<std::pair<unsigned, unsigned>, Code> expected = {
        {{0, 0}, Code::Success}, {{0, 1}, Code::Success}, {{1, 0}, Code::Success}, {{2, 0}, Code::Success}};
    EXPECT_EQ(seen, expected);

    for (unsigned i = 0; i < paths.size(); ++i)
    {
        SubmissionId close_id = 0;
        ASSERT_EQ(close(handles[i], true, &close_id), Code::Success);
        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(paths[i]), data[i]);
    }
}

TEST_F(StreamerWriteTest, DiscardPublishesNothing)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(8000);
    const auto handle = open(path, data.size());

    SubmissionId copied = 0;
    ASSERT_EQ(write(handle, data, {{0, 3000}}, &copied), Code::Success);
    EXPECT_EQ(answers(copied, 1).at(0), Code::Success);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

// Ranges that were handed over and not yet copied are answered when the object is discarded.
TEST_F(StreamerWriteTest, DiscardAnswersTheRangesNotYetCopied)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(8000);
    const auto handle = open(path, data.size());

    // the upload does not ask for bytes while it is held, so these stay in the queue
    hold_uploads(true);
    SubmissionId waiting = 0;
    ASSERT_EQ(write(handle, data, {{0, 3000}, {3000, 2000}, {5000, 3000}}, &waiting), Code::Success);
    EXPECT_EQ(next(200).code, Code::TimedOut);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    for (const auto & [index, code] : answers(waiting, 3))
    {
        EXPECT_EQ(code, Code::WriteDiscarded) << "range " << index;
    }
    hold_uploads(false);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

TEST_F(StreamerWriteTest, DiscardBeforeAnyRange)
{
    const auto path = new_path();
    const auto handle = open(path, 100);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);
    EXPECT_EQ(mock.dlsym<size_t(*)()>("runai_mock_s3_uploads")(), 0u);
}

// A range that leaves a gap or repeats bytes is accepted by the call and fails the object.
TEST_F(StreamerWriteTest, RangeOutOfOrderFailsTheObject)
{
    for (const auto & bad : std::vector<std::pair<size_t, size_t>>{{2000, 1000}, {500, 1000}})
    {
        const auto path = new_path();
        const auto data = utils::random::buffer(4000);
        const auto handle = open(path, 0);

        SubmissionId id = 0;
        ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::Success);

        ASSERT_EQ(write(handle, data, {bad}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::InvalidParameterError);

        // the object stays open until it is closed, and its later ranges get the same error
        ASSERT_EQ(write(handle, data, {{1000, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::InvalidParameterError);

        SubmissionId close_id = 0;
        ASSERT_EQ(close(handle, true, &close_id), Code::Success);
        expect_close(close_id, Code::InvalidParameterError);
        EXPECT_EQ(stored_size(path), NOT_STORED);
    }
}

// One call can carry the range that breaks the order; the ranges before it may or may not have been copied.
TEST_F(StreamerWriteTest, RangeOutOfOrderInsideOneCall)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(4000);
    const auto handle = open(path, 0);

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1000}, {2000, 1000}, {1000, 1000}}, &id), Code::Success);
    const auto codes = answers(id, 3);
    EXPECT_TRUE(codes.at(0) == Code::Success || codes.at(0) == Code::InvalidParameterError) << codes.at(0);
    EXPECT_EQ(codes.at(1), Code::InvalidParameterError);
    EXPECT_EQ(codes.at(2), Code::InvalidParameterError);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::InvalidParameterError);
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

// Ranges are free in size: nothing ties them to the chunk size of reads.
TEST_F(StreamerWriteTest, RangesLargerThanTheReadChunk)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(40 * 1024 * 1024 + 11);
    const auto handle = open(path, data.size());

    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t offset = 0; offset < data.size(); offset += 6 * 1024 * 1024)
    {
        ranges.emplace_back(offset, std::min<size_t>(6 * 1024 * 1024, data.size() - offset));
    }

    SubmissionId id = 0;
    SubmissionId close_id = 0;
    ASSERT_EQ(write(handle, data, ranges, &id), Code::Success);
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    for (const auto & [index, code] : answers(id, ranges.size()))
    {
        EXPECT_EQ(code, Code::Success) << "range " << index;
    }
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

TEST_F(StreamerWriteTest, FirstRangeMustStartTheObject)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(2000);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{1000, 1000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::InvalidParameterError);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

TEST_F(StreamerWriteTest, FailedUploadIsReportedByRangesAndByTheClose)
{
    mock.dlsym<void(*)(Code, size_t)>("runai_mock_s3_fail_uploads")(Code::FileAccessError, 2000);
    mock.dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(1000);

    const auto path = new_path();
    const auto data = utils::random::buffer(6000);
    const auto handle = open(path, data.size());

    // The store fails after 2000 bytes. Bytes copied before that were answered with success.
    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1000}, {1000, 1000}, {2000, 2000}}, &id), Code::Success);
    const auto codes = answers(id, 3);
    EXPECT_EQ(codes.at(0), Code::Success);
    EXPECT_EQ(codes.at(1), Code::Success);
    EXPECT_EQ(codes.at(2), Code::FileAccessError);

    ASSERT_EQ(write(handle, data, {{4000, 2000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::FileAccessError);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::FileAccessError);
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

TEST_F(StreamerWriteTest, WritingIsOffUnlessEnabled)
{
    end();
    {
        utils::temp::Env off("RUNAI_STREAMER_WRITE_ENABLED", "0");
        start();
    }

    uint64_t handle = 0;
    EXPECT_EQ(open(new_path(), 100, handle), Code::WriteDisabled);
    const auto data = utils::random::buffer(100);
    EXPECT_EQ(write(1, data, {{0, 100}}), Code::WriteDisabled);
    EXPECT_EQ(close(1, true), Code::WriteDisabled);
    EXPECT_EQ(mock.dlsym<int(*)()>("runai_mock_s3_clients")(), 0);
}

TEST_F(StreamerWriteTest, OpenRejectsWhatCannotBeWritten)
{
    uint64_t handle = 0;
    EXPECT_EQ(open("/tmp/" + utils::random::string(), 100, handle), Code::InvalidParameterError);
    EXPECT_EQ(static_cast<Code>(runai_file_streamer_write_open(streamer, nullptr, 100, &handle)), Code::InvalidParameterError);
    EXPECT_EQ(static_cast<Code>(runai_file_streamer_write_open(streamer, "s3://bucket/key", 100, nullptr)), Code::InvalidParameterError);
    EXPECT_EQ(static_cast<Code>(runai_file_streamer_write_open(nullptr, "s3://bucket/key", 100, &handle)), Code::InvalidParameterError);
}

// A store that cannot be written must not become the one store of the streamer.
TEST_F(StreamerWriteTest, RefusedOpenLeavesTheStreamerFreeForAnotherStore)
{
    using common::s3::ObjectPluginType;
    using common::s3::PluginLibrary;
    using common::s3::PluginRegistry;

    struct Restore
    {
        ~Restore()
        {
            PluginRegistry::instance().set_loader(nullptr);
            PluginRegistry::instance().reset();
        }
    } restore;

    const std::vector<std::pair<PluginRegistry::Loader, Code>> refusals = {
        // a GCS plugin without the write feature
        {[](const ObjectPluginType & type)
         {
             auto library = std::make_shared<PluginLibrary>(type);
             if (type == ObjectPluginType::ObjStorageGCS)
             {
                 library->api.manager_get_write_client = nullptr;
                 library->api.upload_start = nullptr;
             }
             return library;
         },
         Code::InvalidParameterError},
        // a GCS plugin that is not installed
        {[](const ObjectPluginType & type) -> std::shared_ptr<PluginLibrary>
         {
             if (type == ObjectPluginType::ObjStorageGCS)
             {
                 throw common::Exception(Code::GCSNotSupported);
             }
             return std::make_shared<PluginLibrary>(type);
         },
         Code::GCSNotSupported},
    };

    for (const auto & [loader, code] : refusals)
    {
        end();
        PluginRegistry::instance().reset();
        PluginRegistry::instance().set_loader(loader);
        start();

        uint64_t refused = 77;
        EXPECT_EQ(open("gs://bucket/" + utils::random::string(), 100, refused), code);
        EXPECT_EQ(refused, 0u);

        const auto path = new_path();
        const auto data = utils::random::buffer(1000);
        const auto handle = open(path, data.size());
        SubmissionId id = 0;
        ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::Success);
        SubmissionId close_id = 0;
        ASSERT_EQ(close(handle, true, &close_id), Code::Success);
        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(path), data);
    }
}

TEST_F(StreamerWriteTest, OpenOnAnotherStoreThanTheStreamersIsRefused)
{
    const auto handle = open(new_path(), 0);

    uint64_t refused = 77;
    EXPECT_EQ(open("gs://bucket/" + utils::random::string(), 0, refused), Code::UnsupportedBackendMix);
    EXPECT_EQ(refused, 0u);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
}

TEST_F(StreamerWriteTest, OpenLimitCountsUntilTheCloseResponse)
{
    end();
    {
        utils::temp::Env limit("RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY", "2");
        start();
    }

    const auto first = open(new_path(), 0);
    open(new_path(), 0);

    uint64_t refused = 0;
    EXPECT_EQ(open(new_path(), 0, refused), Code::WriteLimitReached);

    // the close call alone does not free the place
    SubmissionId close_id = 0;
    ASSERT_EQ(close(first, false, &close_id), Code::Success);
    EXPECT_EQ(open(new_path(), 0, refused), Code::WriteLimitReached);

    expect_close(close_id, Code::Success);
    EXPECT_EQ(open(new_path(), 0, refused), Code::Success);
}

TEST_F(StreamerWriteTest, RejectedWriteRequestChangesNothing)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(3000);
    const auto handle = open(path, data.size());
    const auto other = open(new_path(), 0);

    SubmissionId id = 77;
    EXPECT_EQ(write(handle + 100, data, {{0, 1000}}, &id), Code::InvalidParameterError);
    EXPECT_EQ(id, 0u);
    EXPECT_EQ(write(handle, data, {{3001, 0}}), Code::InvalidParameterError);
    EXPECT_EQ(write(handle, data, {{2000, 1001}}), Code::InvalidParameterError);
    EXPECT_EQ(write(handle, data, {{3001, 1}}), Code::InvalidParameterError);

    // a null source
    {
        unsigned num_ranges = 1;
        size_t offset = 0;
        size_t size = 10;
        void * source = nullptr;
        uint64_t named = handle;
        EXPECT_EQ(runai_file_streamer_write_request(streamer, &id, 1, &named, &num_ranges, &offset, &size, &source, RunaiFileStreamerDevice{}),
                  static_cast<int>(Code::InvalidParameterError));
    }

    // a handle named twice, and one bad object in a call of two
    {
        std::vector<uint64_t> handles = {handle, handle};
        std::vector<unsigned> num_ranges = {1, 1};
        std::vector<size_t> offsets = {0, 1000};
        std::vector<size_t> sizes = {1000, 1000};
        std::vector<void *> sources = {const_cast<uint8_t *>(data.data()), const_cast<uint8_t *>(data.data()) + 1000};
        EXPECT_EQ(runai_file_streamer_write_request(streamer, &id, 2, handles.data(), num_ranges.data(), offsets.data(), sizes.data(),
                                                    sources.data(), RunaiFileStreamerDevice{}), static_cast<int>(Code::InvalidParameterError));

        handles = {handle, other};
        sources[1] = nullptr;
        EXPECT_EQ(runai_file_streamer_write_request(streamer, &id, 2, handles.data(), num_ranges.data(), offsets.data(), sizes.data(),
                                                    sources.data(), RunaiFileStreamerDevice{}), static_cast<int>(Code::InvalidParameterError));
    }

    // a source device of a type that does not exist
    {
        unsigned num_ranges = 1;
        size_t offset = 0;
        size_t size = 10;
        void * source = const_cast<uint8_t *>(data.data());
        uint64_t named = handle;
        RunaiFileStreamerDevice unknown{};
        unknown.type = static_cast<RunaiFileStreamerDeviceType>(99);
        EXPECT_EQ(runai_file_streamer_write_request(streamer, &id, 1, &named, &num_ranges, &offset, &size, &source, unknown),
                  static_cast<int>(Code::UnsupportedDeviceType));

        RunaiFileStreamerDevice negative{};
        negative.type = RUNAI_FILE_STREAMER_DEVICE_CUDA;
        negative.id = -1;
        EXPECT_EQ(runai_file_streamer_write_request(streamer, &id, 1, &named, &num_ranges, &offset, &size, &source, negative),
                  static_cast<int>(Code::InvalidDevice));
    }

    // nothing was owed and nothing was recorded: the object is still complete only with all of its bytes
    EXPECT_EQ(next(100).code, Code::TimedOut);
    EXPECT_EQ(close(handle, true), Code::WriteIncomplete);

    ASSERT_EQ(write(handle, data, {{0, 3000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

// As for a read: a call with no ranges succeeds and owes no response.
TEST_F(StreamerWriteTest, CallWithNoRangesOwesNoResponse)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1000);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    EXPECT_EQ(write(handle, data, {}, &id), Code::Success);
    EXPECT_NE(id, 0u);
    EXPECT_EQ(next(100).code, Code::TimedOut);

    // its handle is still checked
    EXPECT_EQ(write(handle + 100, data, {}), Code::InvalidParameterError);

    ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

// The last byte of an object of known size is held until its commit, and here it is the whole object.
TEST_F(StreamerWriteTest, ObjectOfOneByte)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

// Memory runs out inside write_close. Whichever allocation it is, the call fails, the handle stays open,
// and a second close goes through.
TEST_F(StreamerWriteTest, CloseThatFailsInsideTheStreamerCanBeRepeated)
{
    end();
    {
        utils::temp::Env limit("RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY", "1");
        start();
    }

    unsigned failed = 0;
    for (unsigned nth = 1; nth <= 12; ++nth)
    {
        const auto path = new_path();
        const auto data = utils::random::buffer(1000);

        // with a limit of one object, a place that a failed close kept shows here
        uint64_t handle = 0;
        ASSERT_EQ(open(path, data.size(), handle), Code::Success) << "allocation " << nth;
        SubmissionId id = 0;
        ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::Success);

        SubmissionId close_id = 0;
        utils::fail_allocation(nth);
        const auto ret = close(handle, true, &close_id);
        utils::fail_allocation(0);

        if (ret != Code::Success)
        {
            ++failed;
            EXPECT_EQ(ret, Code::UnknownError) << "allocation " << nth;

            // a submission that the failed call returned is answered, and does not end the handle
            if (close_id != 0)
            {
                expect_close(close_id, Code::UnknownError);
            }
            ASSERT_EQ(close(handle, true, &close_id), Code::Success) << "allocation " << nth;
        }

        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(path), data) << "allocation " << nth;
    }

    // the two copies of the path and the entry of the submission, at least
    EXPECT_GE(failed, 3u);
}

TEST_F(StreamerWriteTest, IncompleteCommitCanBeDiscarded)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(2000);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1500}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    EXPECT_EQ(close(handle, true), Code::WriteIncomplete);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored_size(path), NOT_STORED);

    uint64_t next_handle = 0;
    EXPECT_EQ(open(new_path(), 0, next_handle), Code::Success);
}

TEST_F(StreamerWriteTest, IncompleteCommitLeavesTheObjectOpen)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(2000);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1500}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);

    SubmissionId close_id = 55;
    EXPECT_EQ(close(handle, true, &close_id), Code::WriteIncomplete);
    EXPECT_EQ(close_id, 0u);

    ASSERT_EQ(write(handle, data, {{1500, 500}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

TEST_F(StreamerWriteTest, ClosedHandleTakesNothingMore)
{
    const auto data = utils::random::buffer(100);
    const auto handle = open(new_path(), 0);

    EXPECT_EQ(close(handle + 100, true), Code::InvalidParameterError);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, false, &close_id), Code::Success);
    EXPECT_EQ(close(handle, false), Code::InvalidParameterError);
    EXPECT_EQ(write(handle, data, {{0, 100}}), Code::InvalidParameterError);
    expect_close(close_id, Code::Success);

    // gone from the table after its response
    EXPECT_EQ(close(handle, false), Code::InvalidParameterError);
    EXPECT_EQ(write(handle, data, {{0, 100}}), Code::InvalidParameterError);
}

// The write calls must not run in parallel on one streamer. This checks the guard for a caller that does it:
// a write call and the close of its handle from two threads are taken in one order, so the ranges of a call
// that was accepted are part of the object, and the next object can be opened.
TEST_F(StreamerWriteTest, WriteAndCloseOfOneHandleAtTheSameTime)
{
    end();
    {
        utils::temp::Env limit("RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY", "1");
        start();
    }

    // The mock keeps a part of memory for each object of unknown size.
    mock.dlsym<void(*)(size_t)>("runai_mock_s3_set_upload_part_size")(512);

    const auto data = utils::random::buffer(2000);
    for (unsigned round = 0; round < 2000; ++round)
    {
        const auto path = new_path();
        uint64_t handle = 0;
        ASSERT_EQ(open(path, 0, handle), Code::Success) << "round " << round;
        ASSERT_EQ(write(handle, data, {{0, 1000}}), Code::Success);

        std::atomic<bool> go{false};
        Code written = Code::UnknownError;
        Code closed = Code::UnknownError;
        SubmissionId close_id = 0;
        std::thread writer([&]()
        {
            while (!go) {}
            written = write(handle, data, {{1000, 400}, {1400, 600}});
        });
        std::thread closer([&]()
        {
            while (!go) {}
            closed = close(handle, true, &close_id);
        });
        go = true;
        writer.join();
        closer.join();

        ASSERT_EQ(closed, Code::Success) << "round " << round;
        const bool accepted = written == Code::Success;
        if (!accepted)
        {
            EXPECT_EQ(written, Code::InvalidParameterError) << "round " << round;
        }

        const unsigned responses = accepted ? 4 : 2;
        for (unsigned i = 0; i < responses; ++i)
        {
            EXPECT_EQ(next().code, Code::Success) << "round " << round << (accepted ? ", write accepted" : ", write refused");
        }

        const auto object = stored(path);
        const std::vector<uint8_t> expected(data.begin(), data.begin() + (accepted ? 2000 : 1000));
        EXPECT_EQ(object, expected) << "round " << round;
    }
}

// A worker and its client serve one object after another.
TEST_F(StreamerWriteTest, ClientsAreReusedByLaterObjects)
{
    auto write_clients = mock.dlsym<int(*)()>("runai_mock_s3_write_clients");

    for (unsigned round = 0; round < 3; ++round)
    {
        const auto path = new_path();
        const auto data = utils::random::buffer(1000);
        const auto handle = open(path, data.size());
        SubmissionId id = 0;
        ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::Success);
        SubmissionId close_id = 0;
        ASSERT_EQ(close(handle, true, &close_id), Code::Success);
        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(path), data);
        EXPECT_EQ(write_clients(), 1);
    }

    // the next object may be in another bucket: the bucket comes from the path of each upload
    {
        const auto path = "s3://another-bucket/" + utils::random::string();
        const auto data = utils::random::buffer(1000);
        const auto handle = open(path, data.size());
        SubmissionId id = 0;
        ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
        EXPECT_EQ(answers(id, 1).at(0), Code::Success);
        SubmissionId close_id = 0;
        ASSERT_EQ(close(handle, true, &close_id), Code::Success);
        expect_close(close_id, Code::Success);
        EXPECT_EQ(stored(path), data);
        EXPECT_EQ(write_clients(), 1);
    }

    // two objects open at once need two clients
    const auto first = open(new_path(), 0);
    const auto second = open(new_path(), 0);
    const auto data = utils::random::buffer(10);
    SubmissionId id = 0;
    ASSERT_EQ(write(first, data, {{0, 10}}, &id), Code::Success);
    answers(id, 1);
    ASSERT_EQ(write(second, data, {{0, 10}}, &id), Code::Success);
    answers(id, 1);
    EXPECT_EQ(write_clients(), 2);
}

TEST_F(StreamerWriteTest, EndDiscardsOpenObjects)
{
    const auto open_path = new_path();
    const auto slow_path = new_path();
    const auto data = utils::random::buffer(5000);

    const auto first = open(open_path, data.size());
    SubmissionId id = 0;
    ASSERT_EQ(write(first, data, {{0, 5000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);

    // a range that is still being copied when the streamer ends
    slow_uploads();
    const auto second = open(slow_path, 0);
    ASSERT_EQ(write(second, data, {{0, 5000}}, &id), Code::Success);

    const auto started = std::chrono::steady_clock::now();
    end();
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(5));

    EXPECT_EQ(stored_size(open_path), NOT_STORED);
    EXPECT_EQ(stored_size(slow_path), NOT_STORED);
}

TEST_F(StreamerWriteTest, EndDiscardsACommitNotYetAnswered)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(5000);
    const auto handle = open(path, data.size());

    // the upload needs seconds, so its commit is not answered when the streamer ends
    slow_uploads();
    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 5000}}, &id), Code::Success);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);

    const auto started = std::chrono::steady_clock::now();
    end();
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(5));
    EXPECT_EQ(stored_size(path), NOT_STORED);
}

TEST_F(StreamerWriteTest, EndKeepsAnObjectWhoseCommitWasAnswered)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(5000);
    const auto handle = open(path, data.size());

    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 5000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    end();
    EXPECT_EQ(stored(path), data);
}

TEST_F(StreamerWriteTest, ReadsWorkNextToWrites)
{
    const auto path = new_path();
    const auto data = utils::random::buffer(1000);
    const auto handle = open(path, data.size());

    std::vector<uint8_t> destination(100);
    const char * read_path = "s3://bucket/object";
    unsigned num_ranges = 1;
    size_t offset = 0;
    size_t size = destination.size();
    void * dst = destination.data();
    SubmissionId read_id = 0;
    ASSERT_EQ(runai_file_streamer_request(streamer, &read_id, 1, &read_path, &num_ranges, &offset, &size, &dst, RunaiFileStreamerDevice{}),
              static_cast<int>(Code::Success));

    SubmissionId write_id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1000}}, &write_id), Code::Success);

    std::map<SubmissionId, Code> seen;
    for (unsigned i = 0; i < 2; ++i)
    {
        const auto answer = next();
        seen[answer.id] = answer.code;
    }
    EXPECT_EQ(seen.at(read_id), Code::Success);
    EXPECT_EQ(seen.at(write_id), Code::Success);

    // a read client is not a write client
    EXPECT_EQ(mock.dlsym<int(*)()>("runai_mock_s3_write_clients")(), 1);

    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);
}

TEST_F(StreamerWriteTest, WriteClientGetsTheCredentialsOfTheStreamer)
{
    const common::s3::Credentials known("AKIAEXAMPLE", "secret-123", "token-456", "us-west-2", "https://s3.example.com");
    std::vector<const char *> keys;
    std::vector<const char *> values;
    for (const auto & [key, value] : known.params())
    {
        keys.push_back(key.c_str());
        values.push_back(value.c_str());
    }
    ASSERT_EQ(runai_file_streamer_set_credentials(streamer, keys.data(), values.data(), static_cast<unsigned>(keys.size())),
              static_cast<int>(Code::Success));

    const auto path = new_path();
    const auto data = utils::random::buffer(1000);
    const auto handle = open(path, data.size());
    SubmissionId id = 0;
    ASSERT_EQ(write(handle, data, {{0, 1000}}, &id), Code::Success);
    EXPECT_EQ(answers(id, 1).at(0), Code::Success);
    SubmissionId close_id = 0;
    ASSERT_EQ(close(handle, true, &close_id), Code::Success);
    expect_close(close_id, Code::Success);
    EXPECT_EQ(stored(path), data);

    // the only client that was made is the write client, so the configuration the plugin saw last is its own
    EXPECT_EQ(mock.dlsym<int(*)()>("runai_mock_s3_clients")(), 1);
    EXPECT_EQ(mock.dlsym<int(*)()>("runai_mock_s3_write_clients")(), 1);

    const auto last_config = mock.dlsym<const char *(*)(const char *)>("runai_mock_s3_last_client_config_value");
    const std::map<std::string, std::string> expected = {
        {"access_key_id", "AKIAEXAMPLE"}, {"secret_access_key", "secret-123"}, {"session_token", "token-456"},
        {"region", "us-west-2"}, {"endpoint_url", "https://s3.example.com"}};
    for (const auto & [key, value] : expected)
    {
        const char * const got = last_config(key.c_str());
        ASSERT_NE(got, nullptr) << "the write client was made without " << key;
        EXPECT_EQ(std::string(got), value) << key;
    }
}

} // namespace

}  // namespace runai::llm::streamer
