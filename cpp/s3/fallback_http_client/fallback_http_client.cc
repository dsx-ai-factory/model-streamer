/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/fallback_http_client/fallback_http_client.h"

#include <aws/core/http/HttpRequest.h>
#include <aws/core/http/HttpResponse.h>
#include <aws/core/http/Scheme.h>

#include <utility>

namespace runai::llm::streamer::impl::s3
{

FallbackHttpClient::FallbackHttpClient(std::shared_ptr<Aws::Http::HttpClient> first, std::shared_ptr<Aws::Http::HttpClient> second) :
    _first(std::move(first)),
    _second(std::move(second))
{
}

std::shared_ptr<Aws::Http::HttpResponse> FallbackHttpClient::MakeRequest(
    const std::shared_ptr<Aws::Http::HttpRequest> & request,
    Aws::Utils::RateLimits::RateLimiterInterface * read_limiter,
    Aws::Utils::RateLimits::RateLimiterInterface * write_limiter) const
{
    auto response = _first->MakeRequest(request, read_limiter, write_limiter);
    if (response && response->HasClientError() && request->GetUri().GetScheme() == Aws::Http::Scheme::HTTPS)
    {
        // The first client may have read the body.
        if (const auto & body = request->GetContentBody())
        {
            body->clear();
            body->seekg(0);
        }
        response = _second->MakeRequest(request, read_limiter, write_limiter);
    }
    return response;
}

}; // namespace runai::llm::streamer::impl::s3
