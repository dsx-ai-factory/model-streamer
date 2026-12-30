/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/write/write_sessions/write_sessions.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "common/exception/exception.h"

namespace
{

// Counts down the allocations of a thread, and fails the one that reaches zero. 0 fails none.
thread_local unsigned fail_allocation_in = 0;

} // namespace

// Replaces the allocation of the whole test, to fail one allocation of an open.
void * operator new(size_t size)
{
    if (fail_allocation_in != 0 && --fail_allocation_in == 0)
    {
        throw std::bad_alloc();
    }
    if (void * const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void * memory) noexcept
{
    std::free(memory);
}

void operator delete(void * memory, size_t) noexcept
{
    std::free(memory);
}

namespace runai::llm::streamer::impl
{

namespace
{

using Code = common::ResponseCode;

const char byte = 0;

HandleRanges ranges(WriteHandle handle, std::vector<std::pair<size_t, size_t>> list)
{
    HandleRanges result{handle, {}};
    for (const auto & [offset, size] : list)
    {
        result.ranges.push_back(WriteRange{offset, size, &byte});
    }
    return result;
}

TEST(WriteSessions, HandlesAreNeverReused)
{
    size_t accepted = 0;
    WriteSessions sessions(2);
    WriteHandle first = 0;
    WriteHandle second = 0;
    ASSERT_EQ(sessions.open("s3://bucket/a", 10, &first), Code::Success);
    ASSERT_EQ(sessions.open("s3://bucket/b", 0, &second), Code::Success);
    EXPECT_NE(first, 0u);
    EXPECT_NE(first, second);
    EXPECT_EQ(sessions.path(first), "s3://bucket/a");
    EXPECT_EQ(sessions.total_size(first), 10u);
    EXPECT_EQ(sessions.total_size(second), 0u);

    ASSERT_EQ(sessions.close(first, false, 5, &accepted), Code::Success);
    ASSERT_EQ(sessions.on_response(common::Response(5, 0, 0, Code::Success)), first);

    WriteHandle third = 0;
    ASSERT_EQ(sessions.open("s3://bucket/c", 0, &third), Code::Success);
    EXPECT_NE(third, first);
    EXPECT_NE(third, second);
    EXPECT_THROW(sessions.path(first), common::Exception);
}

TEST(WriteSessions, LimitCountsUntilTheCloseResponse)
{
    size_t accepted = 0;
    WriteSessions sessions(1);
    WriteHandle handle = 0;
    WriteHandle refused = 77;
    ASSERT_EQ(sessions.open("s3://bucket/a", 0, &handle), Code::Success);
    EXPECT_EQ(sessions.open("s3://bucket/b", 0, &refused), Code::WriteLimitReached);
    EXPECT_EQ(refused, 77u) << "an open that is refused gives no handle";

    ASSERT_EQ(sessions.close(handle, true, 9, &accepted), Code::Success);
    EXPECT_EQ(sessions.open("s3://bucket/b", 0, &refused), Code::WriteLimitReached);

    // a response of another submission is not the close
    EXPECT_FALSE(sessions.on_response(common::Response(8, 0, 0, Code::Success)).has_value());
    EXPECT_EQ(sessions.size(), 1u);

    EXPECT_EQ(sessions.on_response(common::Response(9, 0, 0, Code::FileAccessError)), handle);
    EXPECT_EQ(sessions.size(), 0u);
    EXPECT_EQ(sessions.open("s3://bucket/b", 0, &refused), Code::Success);
}

// The caller of an open that failed has no handle to close, so the open must not keep a place.
TEST(WriteSessions, FailedOpenTakesNoPlace)
{
    // longer than the buffer inside a string, so that copying it allocates
    const std::string path = "s3://bucket/a-path-that-does-not-fit-in-the-string-itself";

    unsigned failed = 0;
    for (unsigned nth = 1; nth <= 4; ++nth)
    {
        WriteSessions sessions(1);
        WriteHandle handle = 0;

        fail_allocation_in = nth;
        try
        {
            sessions.open(path, 0, &handle);
        }
        catch (const std::bad_alloc &)
        {
            ++failed;
            EXPECT_EQ(sessions.size(), 0u) << "allocation " << nth;
            EXPECT_EQ(handle, 0u) << "allocation " << nth;
        }
        fail_allocation_in = 0;

        if (sessions.size() == 0)
        {
            EXPECT_EQ(sessions.open(path, 0, &handle), Code::Success) << "allocation " << nth;
        }
    }

    // the copy of the path and the entry of the table
    EXPECT_GE(failed, 2u);
}

TEST(WriteSessions, RemovedDestinationFreesItsPlace)
{
    WriteSessions sessions(1);
    WriteHandle handle = 0;
    ASSERT_EQ(sessions.open("s3://bucket/a", 0, &handle), Code::Success);

    sessions.remove(handle);
    EXPECT_EQ(sessions.size(), 0u);
    EXPECT_THROW(sessions.path(handle), common::Exception);

    WriteHandle next = 0;
    ASSERT_EQ(sessions.open("s3://bucket/b", 0, &next), Code::Success);
    EXPECT_NE(next, handle);
}

TEST(WriteSessions, AcceptChecksTheWholeCallFirst)
{
    size_t accepted = 0;
    WriteSessions sessions(4);
    WriteHandle sized = 0;
    WriteHandle open_ended = 0;
    ASSERT_EQ(sessions.open("s3://bucket/a", 100, &sized), Code::Success);
    ASSERT_EQ(sessions.open("s3://bucket/b", 0, &open_ended), Code::Success);

    // a call with no ranges is accepted, as for reads, and its handles are still checked
    EXPECT_EQ(sessions.accept({}), Code::Success);
    EXPECT_EQ(sessions.accept({ranges(sized, {})}), Code::Success);
    EXPECT_EQ(sessions.accept({ranges(sized + 50, {})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized + 50, {{0, 10}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{0, 10}}), ranges(sized, {{10, 10}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{101, 0}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{0, 101}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{100, 1}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{101, 1}})}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{static_cast<size_t>(-1), 2}})}), Code::InvalidParameterError);

    HandleRanges null_source{open_ended, {WriteRange{0, 10, nullptr}}};
    EXPECT_EQ(sessions.accept({null_source}), Code::InvalidParameterError);

    // the valid first object of a rejected call is not recorded
    EXPECT_EQ(sessions.accept({ranges(sized, {{0, 100}}), null_source}), Code::InvalidParameterError);
    EXPECT_EQ(sessions.close(sized, true, 1, &accepted), Code::WriteIncomplete);

    // a range of no bytes needs no source, and may sit at the end of the object
    HandleRanges empty{sized, {WriteRange{0, 0, nullptr}, WriteRange{100, 0, nullptr}}};
    EXPECT_EQ(sessions.accept({empty}), Code::Success);
    EXPECT_EQ(sessions.close(sized, true, 1, &accepted), Code::WriteIncomplete);

    EXPECT_EQ(sessions.accept({ranges(open_ended, {{static_cast<size_t>(-1), 2}})}), Code::InvalidParameterError);

    // an object of unknown size has no end to run past
    EXPECT_EQ(sessions.accept({ranges(open_ended, {{1UL << 40, 10}})}), Code::Success);
    EXPECT_EQ(sessions.accept({ranges(sized, {{0, 60}, {60, 40}}), ranges(open_ended, {{0, 1}})}), Code::Success);
    EXPECT_EQ(sessions.close(sized, true, 1, &accepted), Code::Success);
}

TEST(WriteSessions, ReopenedDestinationCanBeClosedAgain)
{
    size_t accepted = 0;
    WriteSessions sessions(1);
    WriteHandle handle = 0;
    ASSERT_EQ(sessions.open("s3://bucket/a", 0, &handle), Code::Success);
    ASSERT_EQ(sessions.accept({ranges(handle, {{0, 70}})}), Code::Success);

    ASSERT_EQ(sessions.close(handle, true, 4, &accepted), Code::Success);
    EXPECT_EQ(accepted, 70u);
    sessions.reopen(handle);

    // the response of the close that was taken back does not remove the destination
    EXPECT_FALSE(sessions.on_response(common::Response(4, 0, 0, Code::UnknownError)).has_value());
    EXPECT_EQ(sessions.size(), 1u);

    EXPECT_EQ(sessions.accept({ranges(handle, {{70, 30}})}), Code::Success);
    ASSERT_EQ(sessions.close(handle, false, 5, &accepted), Code::Success);
    EXPECT_EQ(accepted, 100u);
    EXPECT_EQ(sessions.on_response(common::Response(5, 0, 0, Code::Success)), handle);
    EXPECT_EQ(sessions.size(), 0u);
}

TEST(WriteSessions, CloseRules)
{
    size_t accepted = 0;
    WriteSessions sessions(4);
    WriteHandle sized = 0;
    WriteHandle open_ended = 0;
    ASSERT_EQ(sessions.open("s3://bucket/a", 100, &sized), Code::Success);
    ASSERT_EQ(sessions.open("s3://bucket/b", 0, &open_ended), Code::Success);

    EXPECT_EQ(sessions.close(sized + 50, true, 1, &accepted), Code::InvalidParameterError);

    // bytes missing: a commit is refused, a discard is not
    ASSERT_EQ(sessions.accept({ranges(sized, {{0, 99}})}), Code::Success);
    EXPECT_EQ(sessions.close(sized, true, 1, &accepted), Code::WriteIncomplete);
    EXPECT_EQ(sessions.close(sized, false, 1, &accepted), Code::Success);

    // an accepted close ends the handle for every later call
    EXPECT_EQ(sessions.close(sized, false, 2, &accepted), Code::InvalidParameterError);
    EXPECT_EQ(sessions.accept({ranges(sized, {{0, 1}})}), Code::InvalidParameterError);

    // an object of unknown size is whatever was handed over
    EXPECT_EQ(sessions.close(open_ended, true, 3, &accepted), Code::Success);
}

} // namespace

}; // namespace runai::llm::streamer::impl
