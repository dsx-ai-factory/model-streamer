/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aws/core/Aws.h>
#include <aws/core/auth/AWSCredentialsProvider.h>

#include <memory>

namespace runai::llm::streamer::impl::s3
{

// Credentials from the endpoint at uri, requested with the CA file. The token file, when set, is read
// on every request. Credentials that could not be renewed are not returned after they expire.
std::shared_ptr<Aws::Auth::AWSCredentialsProvider> credential_endpoint_provider(const Aws::String & ca_file,
                                                                                const Aws::String & uri,
                                                                                const Aws::String & token,
                                                                                const Aws::String & token_file);

// The default credential chain with credential_endpoint_provider ahead of the SDK's provider for an
// https AWS_CONTAINER_CREDENTIALS_FULL_URI. Null without a CA file or such an endpoint.
std::shared_ptr<Aws::Auth::AWSCredentialsProvider> credential_endpoint_chain(const Aws::String & ca_file);

}; // namespace runai::llm::streamer::impl::s3
