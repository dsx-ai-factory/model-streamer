/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/response/response.h"

#include <gtest/gtest.h>

#include <sstream>

namespace runai::llm::streamer::common
{

TEST(Response, Full_Constructor_Sets_Every_Field)
{
    Response response(SubmissionId(9), 2, 5, ResponseCode::EofError);

    EXPECT_EQ(response.submission_id, 9u);
    EXPECT_EQ(response.file_index, 2u);
    EXPECT_EQ(response.index, 5u);
    EXPECT_TRUE(response == ResponseCode::EofError);
    EXPECT_FALSE(response != ResponseCode::EofError);
}

TEST(Response, File_And_Index_Constructor_Leaves_Submission_Zero)
{
    Response response(3, 4, ResponseCode::FileAccessError);

    EXPECT_EQ(response.submission_id, 0u);
    EXPECT_EQ(response.file_index, 3u);
    EXPECT_EQ(response.index, 4u);
    EXPECT_TRUE(response == ResponseCode::FileAccessError);
}

TEST(Response, Index_Constructor_Uses_File_Zero)
{
    Response response(6u, ResponseCode::BusyError);

    EXPECT_EQ(response.submission_id, 0u);
    EXPECT_EQ(response.file_index, 0u);
    EXPECT_EQ(response.index, 6u);
    EXPECT_TRUE(response == ResponseCode::BusyError);
}

TEST(Response, Index_Only_Is_Success)
{
    Response response(8u);

    EXPECT_EQ(response.file_index, 0u);
    EXPECT_EQ(response.index, 8u);
    EXPECT_TRUE(response == ResponseCode::Success);
}

// Sentinel responses carry no file or sub-range, and the C API copies their indices out.
TEST(Response, Code_Only_Has_Zero_Ids)
{
    Response response(ResponseCode::FinishedError);

    EXPECT_EQ(response.submission_id, 0u);
    EXPECT_EQ(response.file_index, 0u);
    EXPECT_EQ(response.index, 0u);
    EXPECT_TRUE(response == ResponseCode::FinishedError);
    EXPECT_TRUE(response != ResponseCode::Success);
}

TEST(Response, Prints_Every_Field)
{
    std::stringstream ss;
    ss << Response(SubmissionId(1), 2, 3, ResponseCode::EofError);

    const std::string printed = ss.str();
    EXPECT_NE(printed.find("Submission id: 1"), std::string::npos) << printed;
    EXPECT_NE(printed.find("File index: 2"), std::string::npos) << printed;
    EXPECT_NE(printed.find("Request index: 3"), std::string::npos) << printed;
    EXPECT_NE(printed.find(description(static_cast<int>(ResponseCode::EofError))), std::string::npos) << printed;
}

}; // namespace runai::llm::streamer::common
