/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/fallback_http_client/fallback_http_client.h"

#include <aws/core/client/CoreErrors.h>
#include <aws/core/http/standard/StandardHttpRequest.h>
#include <aws/core/http/standard/StandardHttpResponse.h>
#include <aws/core/utils/stream/ResponseStream.h>

#include <gtest/gtest.h>

#include <iterator>
#include <memory>
#include <string>

#include "s3/s3_init/s3_init.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

constexpr char Tag[] = "FallbackHttpClientTest";

// Answers with a status, or fails to connect, and records what it was sent.
struct FakeHttpClient : Aws::Http::HttpClient
{
    FakeHttpClient(bool connects, Aws::Http::HttpResponseCode status) :
        _connects(connects),
        _status(status)
    {}

    std::shared_ptr<Aws::Http::HttpResponse> MakeRequest(
        const std::shared_ptr<Aws::Http::HttpRequest> & request,
        Aws::Utils::RateLimits::RateLimiterInterface *,
        Aws::Utils::RateLimits::RateLimiterInterface *) const override
    {
        ++requests;
        if (const auto & stream = request->GetContentBody())
        {
            body.assign(std::istreambuf_iterator<char>(*stream), std::istreambuf_iterator<char>());
        }

        auto response = Aws::MakeShared<Aws::Http::Standard::StandardHttpResponse>(Tag, request);
        if (_connects)
        {
            response->SetResponseCode(_status);
        }
        else
        {
            response->SetClientErrorType(Aws::Client::CoreErrors::NETWORK_CONNECTION);
        }
        return response;
    }

    mutable int requests = 0;
    mutable std::string body;

 private:
    const bool _connects;
    const Aws::Http::HttpResponseCode _status;
};

std::shared_ptr<FakeHttpClient> answers(Aws::Http::HttpResponseCode status)
{
    return std::make_shared<FakeHttpClient>(true, status);
}

std::shared_ptr<FakeHttpClient> fails_to_connect()
{
    return std::make_shared<FakeHttpClient>(false, Aws::Http::HttpResponseCode::REQUEST_NOT_MADE);
}

std::shared_ptr<Aws::Http::HttpRequest> request(const std::string & uri, const std::string & body = "")
{
    auto result = Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>(Tag, Aws::Http::URI(uri), Aws::Http::HttpMethod::HTTP_POST);
    result->SetResponseStreamFactory(Aws::Utils::Stream::DefaultResponseStreamFactoryMethod);
    if (!body.empty())
    {
        result->AddContentBody(Aws::MakeShared<Aws::StringStream>(Tag, body));
    }
    return result;
}

} // namespace

TEST(FallbackHttpClient, FirstClientOnlyWhenItConnects)
{
    S3Init init;

    const auto first = answers(Aws::Http::HttpResponseCode::OK);
    const auto second = answers(Aws::Http::HttpResponseCode::FORBIDDEN);

    const auto response = FallbackHttpClient(first, second).MakeRequest(request("https://endpoint/credentials"));
    EXPECT_EQ(response->GetResponseCode(), Aws::Http::HttpResponseCode::OK);
    EXPECT_EQ(first->requests, 1);
    EXPECT_EQ(second->requests, 0);
}

// The server answered, so the certificates are not the reason.
TEST(FallbackHttpClient, FirstClientOnlyWhenTheServerRefuses)
{
    S3Init init;

    const auto first = answers(Aws::Http::HttpResponseCode::FORBIDDEN);
    const auto second = answers(Aws::Http::HttpResponseCode::OK);

    const auto response = FallbackHttpClient(first, second).MakeRequest(request("https://endpoint/credentials"));
    EXPECT_EQ(response->GetResponseCode(), Aws::Http::HttpResponseCode::FORBIDDEN);
    EXPECT_EQ(second->requests, 0);
}

TEST(FallbackHttpClient, SecondClientWhenTheFirstFailsToConnect)
{
    S3Init init;

    const auto first = fails_to_connect();
    const auto second = answers(Aws::Http::HttpResponseCode::OK);

    const auto response = FallbackHttpClient(first, second).MakeRequest(request("https://endpoint/credentials", "body"));
    EXPECT_FALSE(response->HasClientError());
    EXPECT_EQ(response->GetResponseCode(), Aws::Http::HttpResponseCode::OK);
    EXPECT_EQ(first->requests, 1);
    EXPECT_EQ(second->requests, 1);

    // the body the first client read is sent again
    EXPECT_EQ(first->body, "body");
    EXPECT_EQ(second->body, "body");
}

TEST(FallbackHttpClient, FailureOfBothClients)
{
    S3Init init;

    const auto first = fails_to_connect();
    const auto second = fails_to_connect();

    const auto response = FallbackHttpClient(first, second).MakeRequest(request("https://endpoint/credentials"));
    EXPECT_TRUE(response->HasClientError());
    EXPECT_EQ(second->requests, 1);
}

// Certificates play no part in a plain http request.
TEST(FallbackHttpClient, NoSecondClientForHttp)
{
    S3Init init;

    const auto first = fails_to_connect();
    const auto second = answers(Aws::Http::HttpResponseCode::OK);

    const auto response = FallbackHttpClient(first, second).MakeRequest(request("http://169.254.169.254/latest"));
    EXPECT_TRUE(response->HasClientError());
    EXPECT_EQ(second->requests, 0);
}

}; // namespace runai::llm::streamer::impl::s3
