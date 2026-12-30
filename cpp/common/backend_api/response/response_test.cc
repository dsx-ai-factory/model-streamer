/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/backend_api/response/response.h"

#include <gtest/gtest.h>

#include <sstream>

namespace runai::llm::streamer::common::backend_api
{

TEST(BackendResponse, From_Completion_Event)
{
    ObjectCompletionEvent_t event{};
    event.request_id = 42;
    event.response_code = common::ResponseCode::FileTruncatedError;
    event.bytes_transferred = 100;

    Response response(event);

    EXPECT_EQ(response.handle, 42u);
    EXPECT_TRUE(response == common::ResponseCode::FileTruncatedError);
    EXPECT_FALSE(response != common::ResponseCode::FileTruncatedError);
}

TEST(BackendResponse, Handle_And_Code)
{
    Response response(ObjectRequestId_t(7), common::ResponseCode::EofError);

    EXPECT_EQ(response.handle, 7u);
    EXPECT_TRUE(response == common::ResponseCode::EofError);
}

TEST(BackendResponse, Handle_Only_Is_Success)
{
    Response response(ObjectRequestId_t(5));

    EXPECT_EQ(response.handle, 5u);
    EXPECT_TRUE(response == common::ResponseCode::Success);
    EXPECT_TRUE(response != common::ResponseCode::UnknownError);
}

TEST(BackendResponse, Code_Only_Has_Handle_Zero)
{
    Response response(common::ResponseCode::FinishedError);

    EXPECT_EQ(response.handle, 0u);
    EXPECT_TRUE(response == common::ResponseCode::FinishedError);
}

TEST(BackendResponse, Prints_Handle_And_Code)
{
    std::stringstream ss;
    ss << Response(ObjectRequestId_t(3), common::ResponseCode::EofError);

    const std::string printed = ss.str();
    EXPECT_NE(printed.find("Handle: 3"), std::string::npos) << printed;
    EXPECT_NE(printed.find("End of file reached"), std::string::npos) << printed;
}

}; // namespace runai::llm::streamer::common::backend_api
