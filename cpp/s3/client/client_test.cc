/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sherif Waly
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sai Nivedh
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/client/client.h"

#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/client/CoreErrors.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "s3/s3_init/s3_init.h"
#include "common/exception/exception.h"
#include "common/response_code/response_code.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/backend_api/object_storage/object_storage.h"
#include "utils/temp/file/file.h"
#include "utils/temp/env/env.h"
#include "utils/random/random.h"

namespace runai::llm::streamer::impl::s3
{

TEST(ParseEndpointScheme, HttpPrefix)
{
    auto result = parse_endpoint_scheme("http://10.1.254.10");
    EXPECT_EQ(result.host, "10.1.254.10");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTP);
}

TEST(ParseEndpointScheme, HttpPrefixWithPort)
{
    auto result = parse_endpoint_scheme("http://10.1.254.10:9000");
    EXPECT_EQ(result.host, "10.1.254.10:9000");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTP);
}

TEST(ParseEndpointScheme, HttpsPrefix)
{
    auto result = parse_endpoint_scheme("https://s3.amazonaws.com");
    EXPECT_EQ(result.host, "s3.amazonaws.com");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTPS);
}

TEST(ParseEndpointScheme, HttpsPrefixWithPort)
{
    auto result = parse_endpoint_scheme("https://cwobject.com:443");
    EXPECT_EQ(result.host, "cwobject.com:443");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTPS);
}

TEST(ParseEndpointScheme, NoScheme)
{
    auto result = parse_endpoint_scheme("10.1.254.10");
    EXPECT_EQ(result.host, "10.1.254.10");
    EXPECT_FALSE(result.scheme.has_value());
}

TEST(ParseEndpointScheme, NoSchemeWithPort)
{
    auto result = parse_endpoint_scheme("localhost:9000");
    EXPECT_EQ(result.host, "localhost:9000");
    EXPECT_FALSE(result.scheme.has_value());
}

TEST(ParseEndpointScheme, EmptyString)
{
    auto result = parse_endpoint_scheme("");
    EXPECT_EQ(result.host, "");
    EXPECT_FALSE(result.scheme.has_value());
}

TEST(ParseEndpointScheme, HttpInHostname)
{
    // Ensure we only strip the scheme prefix, not "http" appearing elsewhere
    auto result = parse_endpoint_scheme("httpbin.org");
    EXPECT_EQ(result.host, "httpbin.org");
    EXPECT_FALSE(result.scheme.has_value());
}

TEST(ParseEndpointScheme, HttpUpperCase)
{
    auto result = parse_endpoint_scheme("HTTP://10.1.254.10");
    EXPECT_EQ(result.host, "10.1.254.10");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTP);
}

TEST(ParseEndpointScheme, HttpsMixedCase)
{
    auto result = parse_endpoint_scheme("Https://s3.example.com");
    EXPECT_EQ(result.host, "s3.example.com");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTPS);
}

TEST(ParseEndpointScheme, HttpSchemeOnly)
{
    auto result = parse_endpoint_scheme("http://");
    EXPECT_EQ(result.host, "");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTP);
}

TEST(ParseEndpointScheme, HttpsSchemeOnly)
{
    auto result = parse_endpoint_scheme("https://");
    EXPECT_EQ(result.host, "");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTPS);
}

TEST(ParseEndpointScheme, PortWithoutHost)
{
    auto result = parse_endpoint_scheme("http://:9000");
    EXPECT_EQ(result.host, ":9000");
    ASSERT_TRUE(result.scheme.has_value());
    EXPECT_EQ(result.scheme.value(), Aws::Http::Scheme::HTTP);
}

TEST(ApplicationRetryableError, HonorsAwsClassification)
{
    const int internal_failure = static_cast<int>(Aws::Client::CoreErrors::INTERNAL_FAILURE);
    EXPECT_TRUE(application_retryable_error(true, -1, internal_failure));   // transport error without an HTTP response
    EXPECT_TRUE(application_retryable_error(false, -1, internal_failure));  // CRT budget exhaustion clears ShouldRetry
    EXPECT_TRUE(application_retryable_error(true, 500, internal_failure));
    EXPECT_TRUE(application_retryable_error(true, 503, internal_failure));
    EXPECT_TRUE(application_retryable_error(false, 503, internal_failure));
    EXPECT_FALSE(application_retryable_error(false, 301, internal_failure));
}

TEST(ApplicationRetryableError, RejectsPermanentClientErrors)
{
    for (const int status : {400, 401, 403, 404})
    {
        EXPECT_FALSE(application_retryable_error(true, status, 0));
    }

    // These client-side status codes are explicitly transient.
    EXPECT_TRUE(application_retryable_error(true, 408, 0));
    EXPECT_TRUE(application_retryable_error(true, 429, 0));
}

TEST(ApplicationRetryableError, RejectsPermanentErrorsWithoutHttpResponse)
{
    using Aws::Client::CoreErrors;
    for (const auto error_type : {CoreErrors::INVALID_PARAMETER_VALUE,
                                  CoreErrors::MISSING_PARAMETER,
                                  CoreErrors::REQUEST_TIME_TOO_SKEWED,
                                  CoreErrors::CLIENT_SIGNING_FAILURE,
                                  CoreErrors::USER_CANCELLED})
    {
        EXPECT_FALSE(application_retryable_error(false, -1, static_cast<int>(error_type)));
    }
}

namespace
{

void write_config_with_ca_bundle(const std::string & path, const std::string & ca_bundle)
{
    std::ofstream out(path, std::ios::trunc);
    out << "[default]\n";
    out << "ca_bundle = " << ca_bundle << "\n";
}

void write_token(const std::string & path, const std::string & token)
{
    std::ofstream out(path, std::ios::trunc);
    out << token;
}

common::backend_api::ObjectClientConfig_t make_config(std::vector<common::backend_api::ObjectConfigParam_t> & params)
{
    // provide a region so the underlying S3 client can be constructed
    params.push_back(common::backend_api::ObjectConfigParam_t{common::s3::Credentials::REGION_KEY, "us-east-1"});

    common::backend_api::ObjectClientConfig_t config{};
    config.endpoint_url = nullptr;
    config.default_storage_chunk_size = 8 * 1024 * 1024;
    config.initial_params = params.data();
    config.num_initial_params = static_cast<unsigned>(params.size());
    return config;
}

} // namespace

// Verifies that when AWS_CA_BUNDLE is not set, the S3 client resolves the CA
// bundle from the "ca_bundle" setting in the shared AWS config profile.
TEST(CaBundle, ResolvedFromConfigProfile)
{
    // ensure the environment variable does not shadow the profile setting
    // (restored on scope exit to avoid cross-test pollution)
    utils::temp::UnsetEnv ca_bundle_env("AWS_CA_BUNDLE");

    utils::temp::Dir dir;
    const std::string config_path = dir.path + "/aws_config";
    const std::string missing_ca = dir.path + "/missing_ca.pem";
    utils::temp::File valid_ca(dir.path, "ca.pem", utils::random::buffer(32));

    // point the SDK at our temporary config file
    utils::temp::Env config_file_env("AWS_CONFIG_FILE", config_path);

    S3Init init;

    std::vector<common::backend_api::ObjectConfigParam_t> params;
    const auto config = make_config(params);

    // 1) ca_bundle points to a non-existent file -> the client rejects it.
    //    This only fires if the profile ca_bundle was actually read.
    write_config_with_ca_bundle(config_path, missing_ca);
    Aws::Config::ReloadCachedConfigFile();
    try
    {
        S3Client client(config);
        FAIL() << "expected CaFileNotFound for a missing ca_bundle from the config profile";
    }
    catch (const common::Exception & e)
    {
        EXPECT_EQ(e.error(), common::ResponseCode::CaFileNotFound);
    }

    // 2) ca_bundle points to an existing file -> accepted, client is created
    write_config_with_ca_bundle(config_path, valid_ca.path);
    Aws::Config::ReloadCachedConfigFile();
    EXPECT_NO_THROW(S3Client client(config));
}

namespace
{

// Loopback credential endpoint that records the Authorization header of every request and answers
// with credentials that are due for renewal at once.
struct CredentialEndpoint
{
    CredentialEndpoint() : _socket(::socket(AF_INET, SOCK_STREAM, 0))
    {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t size = sizeof(address);
        const timeval timeout{0, 100 * 1000};
        if (_socket < 0 ||
            ::setsockopt(_socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
            ::bind(_socket, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0 ||
            ::listen(_socket, 8) != 0 ||
            ::getsockname(_socket, reinterpret_cast<sockaddr *>(&address), &size) != 0)
        {
            throw std::runtime_error("failed to start the credential endpoint");
        }
        uri = "http://127.0.0.1:" + std::to_string(ntohs(address.sin_port)) + "/credentials";
        _thread = std::thread([this] { serve(); });
    }

    ~CredentialEndpoint()
    {
        _stop = true;
        _thread.join();
        ::close(_socket);
    }

    std::vector<std::string> tokens()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _tokens;
    }

    std::string uri;

 private:
    void serve()
    {
        while (!_stop)
        {
            const int connection = ::accept(_socket, nullptr, nullptr);
            if (connection < 0)
            {
                continue;
            }

            std::string request;
            char buffer[1024];
            while (request.find("\r\n\r\n") == std::string::npos)
            {
                const auto count = ::read(connection, buffer, sizeof(buffer));
                if (count <= 0)
                {
                    break;
                }
                request.append(buffer, static_cast<size_t>(count));
            }

            // curl sends the header name as given by the SDK, in lower case
            const std::string header = "authorization: ";
            const auto begin = request.find(header);
            if (begin != std::string::npos)
            {
                const auto end = request.find("\r\n", begin);
                const std::lock_guard<std::mutex> lock(_mutex);
                _tokens.push_back(request.substr(begin + header.size(), end - begin - header.size()));
            }

            char expiration[32];
            const std::time_t soon = std::time(nullptr) + 1;
            std::tm utc{};
            ::gmtime_r(&soon, &utc);
            std::strftime(expiration, sizeof(expiration), "%Y-%m-%dT%H:%M:%SZ", &utc);
            const std::string body = std::string("{\"AccessKeyId\":\"key\",\"SecretAccessKey\":\"secret\",\"Token\":\"session\",") +
                                     "\"Expiration\":\"" + expiration + "\"}";
            const std::string response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                                         std::to_string(body.size()) + "\r\n\r\n" + body;
            const auto written = ::write(connection, response.data(), response.size());
            static_cast<void>(written);
            ::close(connection);
        }
    }

    int _socket;
    std::atomic<bool> _stop{false};
    std::mutex _mutex;
    std::vector<std::string> _tokens;
    std::thread _thread;
};

} // namespace

// A token rotated in the file is presented on the next credential request.
TEST(CredentialEndpoint, ReadsTokenFileOnEveryRequest)
{
    utils::temp::Dir dir;
    const std::string token_path = dir.path + "/token";

    S3Init init;
    CredentialEndpoint endpoint;
    const auto provider = credential_endpoint_provider("", endpoint.uri, "", token_path);

    write_token(token_path, "first");
    EXPECT_EQ(provider->GetAWSCredentials().GetAWSAccessKeyId(), "key");

    write_token(token_path, "second");
    EXPECT_EQ(provider->GetAWSCredentials().GetAWSAccessKeyId(), "key");

    EXPECT_EQ(endpoint.tokens(), (std::vector<std::string>{"first", "second"}));
}

// A token file that cannot be read stops the request; it is not sent without a token.
TEST(CredentialEndpoint, NoRequestWithoutToken)
{
    utils::temp::Dir dir;

    S3Init init;
    CredentialEndpoint endpoint;
    const auto provider = credential_endpoint_provider("", endpoint.uri, "", dir.path + "/missing");

    EXPECT_TRUE(provider->GetAWSCredentials().GetAWSAccessKeyId().empty());
    EXPECT_TRUE(endpoint.tokens().empty());
}

// The CA file reaches the credential endpoint only for an https full URI; every other setup keeps
// the SDK's own chain.
TEST(CredentialEndpoint, ChainOnlyForHttpsEndpointWithCaFile)
{
    utils::temp::UnsetEnv relative_uri_env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI");
    utils::temp::UnsetEnv token_env("AWS_CONTAINER_AUTHORIZATION_TOKEN");
    utils::temp::Dir dir;
    utils::temp::File ca(dir.path, "ca.pem", utils::random::buffer(32));
    const std::string token_path = dir.path + "/token";
    write_token(token_path, "token");
    utils::temp::Env token_file_env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", token_path);

    S3Init init;

    {
        utils::temp::UnsetEnv uri_env("AWS_CONTAINER_CREDENTIALS_FULL_URI");
        EXPECT_EQ(credential_endpoint_chain(ca.path), nullptr);
    }
    {
        utils::temp::Env uri_env("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://127.0.0.1:1/credentials");
        EXPECT_EQ(credential_endpoint_chain(ca.path), nullptr);
    }

    utils::temp::Env uri_env("AWS_CONTAINER_CREDENTIALS_FULL_URI", "https://credentials.example.test/v1");
    EXPECT_EQ(credential_endpoint_chain(""), nullptr);

    // The SDK's provider stays in the chain, so an endpoint the CA file does not cover still
    // resolves through the system certificates.
    const auto chain = std::dynamic_pointer_cast<Aws::Auth::AWSCredentialsProviderChain>(credential_endpoint_chain(ca.path));
    ASSERT_NE(chain, nullptr);
    EXPECT_EQ(chain->GetProviders().size(), Aws::Auth::DefaultAWSCredentialsProviderChain().GetProviders().size() + 1);

    {
        utils::temp::Env relative_uri("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v1/credentials");
        EXPECT_EQ(credential_endpoint_chain(ca.path), nullptr);
    }

    utils::temp::Env ca_bundle_env("AWS_CA_BUNDLE", ca.path);
    std::vector<common::backend_api::ObjectConfigParam_t> params;
    const auto config = make_config(params);
    EXPECT_NO_THROW(S3Client client(config));
}

}; // namespace runai::llm::streamer::impl::s3
