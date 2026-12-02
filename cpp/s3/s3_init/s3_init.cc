/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include "s3/s3_init/s3_init.h"

#include "utils/logging/logging.h"
#include "utils/env/env.h"

namespace runai::llm::streamer::impl::s3
{

S3Init::S3Init()
{
    options.httpOptions.installSigPipeHandler = true;
    auto trace_aws = utils::getenv<bool>("RUNAI_STREAMER_S3_TRACE", false);
    if (trace_aws)
    {
        // aws trace logs are written to a file
        options.loggingOptions.logLevel = Aws::Utils::Logging::LogLevel::Trace;
    }

    options.ioOptions.tlsConnectionOptions_create_fn = [this]()
    {
        return ca_trust().tls_connection_options();
    };

    const bool init_curl = options.httpOptions.initAndCleanupCurl;
    const bool install_sigpipe_handler = options.httpOptions.installSigPipeHandler;
    options.httpOptions.httpClientFactory_create_fn = [this, init_curl, install_sigpipe_handler]()
    {
        return Aws::MakeShared<CaHttpClientFactory>("RunaiS3Init", ca_trust().ca_file(), init_curl, install_sigpipe_handler);
    };

    Aws::InitAPI(options);
}

const CaTrust & S3Init::ca_trust()
{
    if (_ca_trust == nullptr)
    {
        _ca_trust = std::make_unique<CaTrust>();
    }
    return *_ca_trust;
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