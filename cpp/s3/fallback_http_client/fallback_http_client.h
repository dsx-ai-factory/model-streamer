/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/http/HttpClient.h>

#include <memory>

namespace runai::llm::streamer::impl::s3
{

// Sends a request with the first client, and sends an https request again with the second client
// when the first fails to connect. A response of the server, whatever its status, is not a failure.
struct FallbackHttpClient : Aws::Http::HttpClient
{
    FallbackHttpClient(std::shared_ptr<Aws::Http::HttpClient> first, std::shared_ptr<Aws::Http::HttpClient> second);

    std::shared_ptr<Aws::Http::HttpResponse> MakeRequest(
        const std::shared_ptr<Aws::Http::HttpRequest> & request,
        Aws::Utils::RateLimits::RateLimiterInterface * read_limiter = nullptr,
        Aws::Utils::RateLimits::RateLimiterInterface * write_limiter = nullptr) const override;

 private:
    const std::shared_ptr<Aws::Http::HttpClient> _first;
    const std::shared_ptr<Aws::Http::HttpClient> _second;
};

}; // namespace runai::llm::streamer::impl::s3
