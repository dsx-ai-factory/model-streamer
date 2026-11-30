/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/credential_endpoint/credential_endpoint.h"

#include <aws/core/auth/AWSCredentialsProviderChain.h>

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <ctime>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "s3/s3_init/s3_init.h"
#include "utils/temp/file/file.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

// Loopback credential endpoint that records the Authorization header of every request and answers
// with credentials that are due for renewal at once, or with an error while `fail` is set.
struct CredentialEndpointServer
{
    CredentialEndpointServer() : _socket(::socket(AF_INET, SOCK_STREAM, 0))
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

    ~CredentialEndpointServer()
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
    std::atomic<bool> fail{false};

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
            // Inside the SDK's renewal window, and at least a second ahead
            const std::time_t soon = std::time(nullptr) + 2;
            std::tm utc{};
            ::gmtime_r(&soon, &utc);
            std::strftime(expiration, sizeof(expiration), "%Y-%m-%dT%H:%M:%SZ", &utc);
            const std::string body = std::string("{\"AccessKeyId\":\"key\",\"SecretAccessKey\":\"secret\",\"Token\":\"session\",") +
                                     "\"Expiration\":\"" + expiration + "\"}";
            const std::string response = fail ?
                "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 0\r\n\r\n" :
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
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

void write_token(const std::string & path, const std::string & token)
{
    std::ofstream out(path, std::ios::trunc);
    out << token;
}

} // namespace

// A token rotated in the file is presented on the next credential request.
TEST(CredentialEndpoint, ReadsTokenFileOnEveryRequest)
{
    utils::temp::Dir dir;
    const std::string token_path = dir.path + "/token";

    S3Init init;
    CredentialEndpointServer endpoint;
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
    CredentialEndpointServer endpoint;
    const auto provider = credential_endpoint_provider("", endpoint.uri, "", dir.path + "/missing");

    EXPECT_TRUE(provider->GetAWSCredentials().GetAWSAccessKeyId().empty());
    EXPECT_TRUE(endpoint.tokens().empty());
}

// Credentials that could not be renewed are not returned after they expire, so a chain goes on to
// the provider after this one.
TEST(CredentialEndpoint, NoCredentialsAfterExpiryWithoutRenewal)
{
    S3Init init;
    CredentialEndpointServer endpoint;
    const auto provider = credential_endpoint_provider("", endpoint.uri, "token", "");

    EXPECT_EQ(provider->GetAWSCredentials().GetAWSAccessKeyId(), "key");

    endpoint.fail = true;
    std::this_thread::sleep_for(std::chrono::seconds(3));

    EXPECT_TRUE(provider->GetAWSCredentials().IsEmpty());
}

// The CA file reaches the credential endpoint only for an https full URI; every other setup keeps
// the SDK's own chain.
TEST(CredentialEndpoint, ChainOnlyForHttpsEndpointWithCaFile)
{
    utils::temp::UnsetEnv relative_uri_env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI");
    utils::temp::UnsetEnv token_env("AWS_CONTAINER_AUTHORIZATION_TOKEN");
    utils::temp::Dir dir;
    utils::temp::File ca(dir.path, "ca.pem");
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
}

}; // namespace runai::llm::streamer::impl::s3
