/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/range/range.h"

#include <gtest/gtest.h>

#include <sstream>

namespace runai::llm::streamer::common
{

TEST(Range, Backend_Range_Carries_Start_And_Size)
{
    const Range range(4096, 1024);

    const auto backend_range = range.to_backend_api_range();
    EXPECT_EQ(backend_range.offset, 4096u);
    EXPECT_EQ(backend_range.length, 1024u);
}

TEST(Range, Prints_Offset_And_Bytesize)
{
    std::stringstream ss;
    ss << Range(7, 13);
    EXPECT_EQ(ss.str(), "offset : 7 bytesize: 13");
}

}; // namespace runai::llm::streamer::common
