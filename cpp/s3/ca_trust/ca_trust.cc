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

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <utility>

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

std::string cause(const std::exception & e, int error)
{
    return std::string(e.what()) + " (errno " + std::to_string(error) + ": " + ::strerror(error) + ")";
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

CaTrust::CaTrust(const std::vector<std::string> & system_bundles, bool in_memory)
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

    // SSL_CERT_FILE and the first system bundle, as the AWS CRT trusts both by default.
    std::vector<std::string> system_files;
    std::string ssl_cert_file;
    if (utils::try_getenv("SSL_CERT_FILE", ssl_cert_file) && !ssl_cert_file.empty())
    {
        if (utils::Fd::exists(ssl_cert_file))
        {
            system_files.push_back(ssl_cert_file);
        }
        else
        {
            LOG(WARNING) << "SSL_CERT_FILE not found: " << ssl_cert_file;
        }
    }
    for (const auto & bundle : system_bundles)
    {
        if (utils::Fd::exists(bundle))
        {
            if (bundle != ssl_cert_file)
            {
                system_files.push_back(bundle);
            }
            break;
        }
    }

    LOG_IF(WARNING, system_files.empty()) << "No system CA bundle found; credential requests trust only " << configured;

    std::vector<uint8_t> certificates;
    try
    {
        system_files.push_back(configured);
        for (const auto & file : system_files)
        {
            if (!certificates.empty() && certificates.back() != '\n')
            {
                certificates.push_back('\n');
            }
            const auto file_certificates = utils::Fd::read(file);
            certificates.insert(certificates.end(), file_certificates.begin(), file_certificates.end());
        }
    }
    catch (const std::exception & e)
    {
        const int error = errno;
        // Not the configured file alone: credential requests to public endpoints would lose the system certificates.
        LOG(ERROR) << "Failed to read the system certificates and " << configured << ": " << cause(e, error) << "; credential requests do not trust that file";
        return;
    }

    if (!(in_memory && write_to_memory(certificates)) && !write_to_temporary_file(certificates))
    {
        LOG(ERROR) << "Failed to store the system certificates with " << configured << "; credential requests do not trust that file";
        return;
    }

    for (const auto & file : system_files)
    {
        LOG(DEBUG) << "Credential requests trust " << file;
    }
}

CaTrust::~CaTrust()
{
    if (!_temporary_file.empty())
    {
        ::unlink(_temporary_file.c_str());
    }
}

bool CaTrust::write_to_memory(const std::vector<uint8_t> & certificates)
{
    try
    {
        // In memory, so nothing is left on disk when the process is killed, and no writable directory is needed.
        // The system call, because the glibc wrapper would raise the minimal glibc version of the library.
        utils::Fd merged(static_cast<int>(::syscall(SYS_memfd_create, "runai-streamer-ca", MFD_CLOEXEC)));
        PASSERT(merged.fd() != -1) << "memfd_create failed";
        merged.write(certificates);

        const std::string path = "/proc/self/fd/" + std::to_string(merged.fd());
        PASSERT(::access(path.c_str(), R_OK) == 0) << path << " is not readable";

        _merged = std::move(merged);
        _ca_file = path;
        return true;
    }
    catch (const std::exception & e)
    {
        const int error = errno;
        LOG(WARNING) << "Failed to keep the CA certificates in memory: " << cause(e, error) << "; using a temporary file";
        return false;
    }
}

bool CaTrust::write_to_temporary_file(const std::vector<uint8_t> & certificates)
{
    std::string directory;
    if (!utils::try_getenv("TMPDIR", directory) || directory.empty())
    {
        directory = "/tmp";
    }
    std::string path = directory + "/runai-streamer-ca-XXXXXX";

    // The file stays behind when the process is killed, and credential requests fail if it is removed while the process runs.
    utils::Fd merged(::mkstemp(&path[0]));
    if (merged.fd() == -1)
    {
        LOG(ERROR) << "Failed to create the temporary file " << path << ": " << ::strerror(errno) << " [" << errno << "]";
        return false;
    }
    _temporary_file = path;

    try
    {
        merged.write(certificates);
    }
    catch (const std::exception & e)
    {
        const int error = errno;
        LOG(ERROR) << "Failed to write the temporary file " << _temporary_file << ": " << cause(e, error);
        ::unlink(_temporary_file.c_str());
        _temporary_file.clear();
        return false;
    }

    _ca_file = path;
    return true;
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
