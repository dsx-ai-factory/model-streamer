/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/core/http/curl/CurlHttpClient.h>
#include <aws/core/http/standard/StandardHttpRequest.h>

#include <csignal>
#include <memory>

#include "s3/s3_init/s3_init.h"
#include "s3/fallback_http_client/fallback_http_client.h"

#include "utils/logging/logging.h"
#include "utils/env/env.h"
#include "utils/fd/fd.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

constexpr char AllocationTag[] = "RunaiS3Init";

// As the SDK's default factory does: a handler, because an ignored SIGPIPE is inherited across exec.
void swallow_signal(int /* signal */)
{
}

// The SDK's default HTTP client factory, except that a client created without a CA file or path first
// tries the configured one (AWS_CA_BUNDLE, then ca_bundle of the profile). The SDK builds the clients
// of its credential providers itself and gives them no CA file.
// TODO: remove once the pinned SDK applies AWS_CA_BUNDLE and ca_bundle to the clients it builds
// itself (https://github.com/aws/aws-sdk-cpp/issues/2920). Until then, compare with the SDK's
// DefaultHttpClientFactory when the SDK is upgraded.
struct CaHttpClientFactory : Aws::Http::HttpClientFactory
{
    CaHttpClientFactory(bool init_curl, bool install_sigpipe_handler) :
        _init_curl(init_curl),
        _install_sigpipe_handler(install_sigpipe_handler)
    {}

    std::shared_ptr<Aws::Http::HttpClient> CreateHttpClient(const Aws::Client::ClientConfiguration & config) const override
    {
        if (config.caFile.empty() && config.caPath.empty())
        {
            Aws::String ca_file;
            if (!utils::try_getenv("AWS_CA_BUNDLE", ca_file))
            {
                ca_file = Aws::Config::GetCachedConfigValue(Aws::Auth::GetConfigProfileName(), "ca_bundle");
            }
            if (!ca_file.empty() && utils::Fd::exists(ca_file))
            {
                // With the CA file first, then as without it: a request that works without the CA file
                // still works, whatever certificates the file holds.
                auto with_ca = config;
                with_ca.caFile = ca_file;
                return Aws::MakeShared<FallbackHttpClient>(
                    AllocationTag,
                    Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, with_ca),
                    Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, config));
            }
        }
        return Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, config);
    }

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::String & uri, Aws::Http::HttpMethod method, const Aws::IOStreamFactory & stream_factory) const override
    {
        return CreateHttpRequest(Aws::Http::URI(uri), method, stream_factory);
    }

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::Http::URI & uri, Aws::Http::HttpMethod method, const Aws::IOStreamFactory & stream_factory) const override
    {
        auto request = Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>(AllocationTag, uri, method);
        request->SetResponseStreamFactory(stream_factory);
        return request;
    }

    void InitStaticState() override
    {
        if (_init_curl)
        {
            Aws::Http::CurlHttpClient::InitGlobalState();
        }
        if (_install_sigpipe_handler)
        {
            ::signal(SIGPIPE, swallow_signal);
        }
    }

    void CleanupStaticState() override
    {
        if (_init_curl)
        {
            Aws::Http::CurlHttpClient::CleanupGlobalState();
        }
    }

 private:
    const bool _init_curl;
    const bool _install_sigpipe_handler;
};

} // namespace

S3Init::S3Init()
{
    options.httpOptions.installSigPipeHandler = true;
    auto trace_aws = utils::getenv<bool>("RUNAI_STREAMER_S3_TRACE", false);
    if (trace_aws)
    {
        // aws trace logs are written to a file
        options.loggingOptions.logLevel = Aws::Utils::Logging::LogLevel::Trace;
    }

    const bool init_curl = options.httpOptions.initAndCleanupCurl;
    const bool install_sigpipe_handler = options.httpOptions.installSigPipeHandler;
    options.httpOptions.httpClientFactory_create_fn = [init_curl, install_sigpipe_handler]()
    {
        return Aws::MakeShared<CaHttpClientFactory>(AllocationTag, init_curl, install_sigpipe_handler);
    };

    Aws::InitAPI(options);
}

S3Init::~S3Init()
{
    LOG(DEBUG) << "Shutting down s3";
    try
    {
        Aws::ShutdownAPI(options);
    }
    catch(const std::exception& e)
    {
        LOG(ERROR) << "Caught exception while shutting down";
    }
}

}; // namespace runai::llm::streamer::impl::s3