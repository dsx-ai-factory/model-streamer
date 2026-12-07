/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/Aws.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/crt/io/TlsOptions.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "utils/fd/fd.h"

namespace runai::llm::streamer::impl::s3
{

// The CA file set by the user: AWS_CA_BUNDLE, then ca_bundle of the config profile, as in boto3 and
// the AWS CLI. Empty when neither is set. Reads the profile the SDK loaded in Aws::InitAPI.
Aws::String configured_ca_file();

// Debian/Ubuntu, RHEL/Fedora, openSUSE, OpenELEC, RHEL/CentOS 7+, Alpine: the files the AWS CRT checks.
const std::vector<std::string> & system_ca_bundles();

// The CA certificates for the HTTPS requests of clients that the SDK builds itself, such as the
// credential requests, when a CA file is configured. The SDK gives those clients no CA file: it reads
// neither AWS_CA_BUNDLE nor ca_bundle, and the CA file of the S3 client configuration reaches the S3
// client only. Without a configured CA file those clients keep their own defaults.
struct CaTrust
{
    // Must be created after the SDK loaded the config profile. Without in_memory the certificates
    // go to a temporary file, as they do when they cannot be kept in memory.
    explicit CaTrust(const std::vector<std::string> & system_bundles = system_ca_bundles(), bool in_memory = true);
    ~CaTrust();

    CaTrust(const CaTrust &)             = delete;
    CaTrust & operator=(const CaTrust &) = delete;

    // The system certificates (SSL_CERT_FILE, then the first of the system bundles that exists)
    // followed by the configured CA file, all as they were at creation.
    // Empty when no CA file is configured, the configured file does not exist, or the
    // certificates could not be merged.
    const Aws::String & ca_file() const;

    // TLS options that trust ca_file(), or the SDK's defaults when it is empty.
    std::shared_ptr<Aws::Crt::Io::TlsConnectionOptions> tls_connection_options() const;

 private:
    bool write_to_memory(const std::vector<uint8_t> & certificates);
    bool write_to_temporary_file(const std::vector<uint8_t> & certificates);

    // Holds the merged certificates in memory; ca_file() names it through /proc.
    utils::Fd _merged;
    // Set when the certificates are in a file on disk, which is removed on destruction.
    std::string _temporary_file;
    Aws::String _ca_file;
};

// The configuration with ca_file as its CA file, unless it names a CA file or path or ca_file is empty.
Aws::Client::ClientConfiguration with_ca_file(const Aws::Client::ClientConfiguration & config, const Aws::String & ca_file);

// The SDK's default HTTP client factory, except that a client created without a CA file or path
// gets ca_file.
// TODO: remove once the pinned SDK gives the CA file to the clients it builds itself
// (https://github.com/aws/aws-sdk-cpp/issues/2920). Until then, compare with the SDK's
// DefaultHttpClientFactory when the SDK is upgraded.
class CaHttpClientFactory : public Aws::Http::HttpClientFactory
{
 public:
    CaHttpClientFactory(const Aws::String & ca_file, bool init_curl, bool install_sigpipe_handler);

    std::shared_ptr<Aws::Http::HttpClient> CreateHttpClient(
        const Aws::Client::ClientConfiguration & config) const override;

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::String & uri,
        Aws::Http::HttpMethod method,
        const Aws::IOStreamFactory & stream_factory) const override;

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::Http::URI & uri,
        Aws::Http::HttpMethod method,
        const Aws::IOStreamFactory & stream_factory) const override;

    void InitStaticState() override;
    void CleanupStaticState() override;

 private:
    const Aws::String _ca_file;
    const bool _init_curl;
    const bool _install_sigpipe_handler;
};

}; // namespace runai::llm::streamer::impl::s3
