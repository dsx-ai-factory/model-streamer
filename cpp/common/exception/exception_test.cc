/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/exception/exception.h"

#include <gtest/gtest.h>

#include <string>

namespace runai::llm::streamer::common
{

TEST(Exception, Carries_Its_Code_And_Description)
{
    for (int code = 0; code < static_cast<int>(ResponseCode::__Max); ++code)
    {
        const Exception e(static_cast<ResponseCode>(code));

        EXPECT_EQ(e.error(), static_cast<ResponseCode>(code));
        EXPECT_STREQ(e.what(), description(code));
    }
}

TEST(Exception, Is_Caught_As_Std_Exception)
{
    try
    {
        throw Exception(ResponseCode::FileAccessError);
    }
    catch (const std::exception & e)
    {
        EXPECT_STREQ(e.what(), "File access error");
        return;
    }
    FAIL() << "common::Exception was not caught as std::exception";
}

TEST(Exception, Out_Of_Range_Code_Reports_Invalid)
{
    const Exception e(ResponseCode::__Max);

    EXPECT_EQ(e.error(), ResponseCode::__Max);
    EXPECT_STREQ(e.what(), "Invalid response code");
}

}; // namespace runai::llm::streamer::common
