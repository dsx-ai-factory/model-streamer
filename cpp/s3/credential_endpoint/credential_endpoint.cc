/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/credential_endpoint/credential_endpoint.h"

#include <aws/core/auth/AWSCredentialsProviderChain.h>
#include <aws/core/auth/GeneralHTTPCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/client/DefaultRetryStrategy.h>
#include <aws/core/internal/AWSHttpResourceClient.h>
#include <aws/core/utils/StringUtils.h>

#include <fstream>
#include <iterator>
#include <memory>
#include <string>

#include "utils/env/env.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

// The SDK reads a token file only for a client it builds itself, and that client has no CA file.
struct CredentialEndpointClient : Aws::Internal::ECSCredentialsClient
{
    CredentialEndpointClient(const Aws::Client::ClientConfiguration & config,
                             const Aws::String & uri,
                             const Aws::String & token,
                             const Aws::String & token_file) :
        Aws::Internal::ECSCredentialsClient(config, "", uri.c_str(), token.c_str()),
        _uri(uri),
        _token(token),
        _token_file(token_file)
    {}

    Aws::String GetECSCredentials() const override
    {
        if (_token_file.empty())
        {
            return GetResource(_uri.c_str(), "", _token.empty() ? nullptr : _token.c_str());
        }

        std::ifstream file(_token_file);
        const Aws::String token((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (token.empty() || token.find("\r\n") != Aws::String::npos)
        {
            LOG(ERROR) << "Credential endpoint token file is missing, empty or invalid: " << _token_file;
            return {};
        }
        return GetResource(_uri.c_str(), "", token.c_str());
    }

 private:
    const Aws::String _uri;
    const Aws::String _token;
    const Aws::String _token_file;
};

// The SDK's provider keeps the credentials of its last successful request after they expire, and a
// chain does not go past a provider that returns credentials.
struct UnexpiredCredentialsProvider : Aws::Auth::AWSCredentialsProvider
{
    explicit UnexpiredCredentialsProvider(const std::shared_ptr<Aws::Auth::AWSCredentialsProvider> & provider) :
        _provider(provider)
    {}

    Aws::Auth::AWSCredentials GetAWSCredentials() override
    {
        const auto credentials = _provider->GetAWSCredentials();
        return credentials.IsExpired() ? Aws::Auth::AWSCredentials() : credentials;
    }

 private:
    const std::shared_ptr<Aws::Auth::AWSCredentialsProvider> _provider;
};

struct CredentialEndpointChain : Aws::Auth::AWSCredentialsProviderChain
{
    explicit CredentialEndpointChain(const std::shared_ptr<Aws::Auth::AWSCredentialsProvider> & endpoint_provider)
    {
        const Aws::Auth::DefaultAWSCredentialsProviderChain defaults;
        for (const auto & provider : defaults.GetProviders())
        {
            if (std::dynamic_pointer_cast<Aws::Auth::GeneralHTTPCredentialsProvider>(provider) != nullptr)
            {
                AddProvider(endpoint_provider);
            }
            AddProvider(provider);
        }
    }
};

} // namespace

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> credential_endpoint_provider(const Aws::String & ca_file,
                                                                                const Aws::String & uri,
                                                                                const Aws::String & token,
                                                                                const Aws::String & token_file)
{
    // Same settings as the SDK's own credential endpoint client, plus the CA file.
    Aws::Client::ClientConfiguration config;
    config.caFile = ca_file;
    config.maxConnections = 2;
    config.proxyHost = "";
    config.proxyUserName = "";
    config.proxyPassword = "";
    config.proxyPort = 0;
    config.connectTimeoutMs = 1000;
    config.requestTimeoutMs = 1000;
    config.retryStrategy = std::make_shared<Aws::Client::DefaultRetryStrategy>(1, 1000);

    return std::make_shared<UnexpiredCredentialsProvider>(std::make_shared<Aws::Auth::GeneralHTTPCredentialsProvider>(
        std::make_shared<CredentialEndpointClient>(config, uri, token, token_file)));
}

std::shared_ptr<Aws::Auth::AWSCredentialsProvider> credential_endpoint_chain(const Aws::String & ca_file)
{
    using Provider = Aws::Auth::GeneralHTTPCredentialsProvider;
    const Aws::String https = "https://";

    const auto uri = utils::getenv<std::string>(Provider::AWS_CONTAINER_CREDENTIALS_FULL_URI, "");
    const auto relative_uri = utils::getenv<std::string>(Provider::AWS_CONTAINER_CREDENTIALS_RELATIVE_URI, "");
    const auto scheme = Aws::Utils::StringUtils::ToLower(uri.substr(0, https.size()).c_str());
    if (ca_file.empty() || !relative_uri.empty() || scheme != https)
    {
        return nullptr;
    }

    return std::make_shared<CredentialEndpointChain>(credential_endpoint_provider(
        ca_file,
        uri,
        utils::getenv<std::string>(Provider::AWS_CONTAINER_AUTHORIZATION_TOKEN, ""),
        utils::getenv<std::string>(Provider::AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE, "")));
}

}; // namespace runai::llm::streamer::impl::s3
