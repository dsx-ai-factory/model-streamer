/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/ca_trust/ca_trust.h"

#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/curl/CurlHttpClient.h>
#include <aws/core/http/standard/StandardHttpRequest.h>

#include <linux/memfd.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <csignal>
#include <exception>

#include "utils/env/env.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

constexpr char AllocationTag[] = "RunaiCaTrust";

// As the SDK's default factory does: a handler, because an ignored SIGPIPE is inherited across exec.
void swallow_signal(int /* signal */)
{
}

Aws::Crt::Io::TlsContext tls_context(const char * ca_file)
{
    auto options = Aws::Crt::Io::TlsContextOptions::InitDefaultClient();
    if (ca_file != nullptr && !options.OverrideDefaultTrustStore(nullptr, ca_file))
    {
        return Aws::Crt::Io::TlsContext();
    }
    return Aws::Crt::Io::TlsContext(options, Aws::Crt::Io::TlsMode::CLIENT);
}

} // namespace

Aws::String configured_ca_file()
{
    Aws::String ca_file;
    if (!utils::try_getenv("AWS_CA_BUNDLE", ca_file))
    {
        ca_file = Aws::Config::GetCachedConfigValue(Aws::Auth::GetConfigProfileName(), "ca_bundle");
    }
    return ca_file;
}

const std::vector<std::string> & system_ca_bundles()
{
    static const std::vector<std::string> bundles = {
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
        "/etc/pki/tls/cacert.pem",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/etc/ssl/cert.pem",
    };
    return bundles;
}

CaTrust::CaTrust(const std::vector<std::string> & system_bundles)
{
    const auto configured = configured_ca_file();
    if (configured.empty())
    {
        return;
    }
    if (!utils::Fd::exists(configured))
    {
        LOG(ERROR) << "CA cert file not found: " << configured;
        return;
    }

    std::string system_bundle;
    for (const auto & bundle : system_bundles)
    {
        if (utils::Fd::exists(bundle))
        {
            system_bundle = bundle;
            break;
        }
    }

    LOG_IF(WARNING, system_bundle.empty()) << "No system CA bundle found; credential requests trust only " << configured;

    try
    {
        auto certificates = system_bundle.empty() ? std::vector<uint8_t>() : utils::Fd::read(system_bundle);
        if (!certificates.empty() && certificates.back() != '\n')
        {
            certificates.push_back('\n');
        }
        const auto configured_certificates = utils::Fd::read(configured);
        certificates.insert(certificates.end(), configured_certificates.begin(), configured_certificates.end());

        // In memory, so nothing is left on disk when the process is killed, and no writable directory is needed.
        // The system call, because the glibc wrapper would raise the minimal glibc version of the library.
        _merged = utils::Fd(static_cast<int>(::syscall(SYS_memfd_create, "runai-streamer-ca", MFD_CLOEXEC)));
        ASSERT(_merged.fd() != -1) << "memfd_create failed";
        _merged.write(certificates);
        _ca_file = "/proc/self/fd/" + std::to_string(_merged.fd());
        LOG(DEBUG) << "Credential requests trust " << (system_bundle.empty() ? "no system bundle" : system_bundle) << " and " << configured;
    }
    catch (const std::exception &)
    {
        // Not the configured file alone: credential requests to public endpoints would lose the system certificates.
        LOG(ERROR) << "Failed to merge the system certificates with " << configured << "; credential requests do not trust that file";
        _merged = utils::Fd();
    }
}

const Aws::String & CaTrust::ca_file() const
{
    return _ca_file;
}

std::shared_ptr<Aws::Crt::Io::TlsConnectionOptions> CaTrust::tls_connection_options() const
{
    auto context = tls_context(_ca_file.empty() ? nullptr : _ca_file.c_str());
    if (!context && !_ca_file.empty())
    {
        LOG(ERROR) << "Failed to load the CA certificates of " << _ca_file << "; credential requests trust the system certificates";
        context = tls_context(nullptr);
    }
    return Aws::MakeShared<Aws::Crt::Io::TlsConnectionOptions>(AllocationTag, context.NewConnectionOptions());
}

Aws::Client::ClientConfiguration with_ca_file(const Aws::Client::ClientConfiguration & config, const Aws::String & ca_file)
{
    Aws::Client::ClientConfiguration result(config);
    if (result.caFile.empty() && result.caPath.empty())
    {
        result.caFile = ca_file;
    }
    return result;
}

CaHttpClientFactory::CaHttpClientFactory(const Aws::String & ca_file, bool init_curl, bool install_sigpipe_handler) :
    _ca_file(ca_file),
    _init_curl(init_curl),
    _install_sigpipe_handler(install_sigpipe_handler)
{
}

std::shared_ptr<Aws::Http::HttpClient> CaHttpClientFactory::CreateHttpClient(
    const Aws::Client::ClientConfiguration & config) const
{
    return Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, with_ca_file(config, _ca_file));
}

std::shared_ptr<Aws::Http::HttpRequest> CaHttpClientFactory::CreateHttpRequest(
    const Aws::String & uri,
    Aws::Http::HttpMethod method,
    const Aws::IOStreamFactory & stream_factory) const
{
    return CreateHttpRequest(Aws::Http::URI(uri), method, stream_factory);
}

std::shared_ptr<Aws::Http::HttpRequest> CaHttpClientFactory::CreateHttpRequest(
    const Aws::Http::URI & uri,
    Aws::Http::HttpMethod method,
    const Aws::IOStreamFactory & stream_factory) const
{
    auto request = Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>(AllocationTag, uri, method);
    request->SetResponseStreamFactory(stream_factory);
    return request;
}

void CaHttpClientFactory::InitStaticState()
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

void CaHttpClientFactory::CleanupStaticState()
{
    if (_init_curl)
    {
        Aws::Http::CurlHttpClient::CleanupGlobalState();
    }
}

}; // namespace runai::llm::streamer::impl::s3
