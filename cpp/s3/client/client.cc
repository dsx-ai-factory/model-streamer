/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sherif Waly
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sai Nivedh
 * SPDX-License-Identifier: Apache-2.0
 */


#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/CoreErrors.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/Scheme.h>
#include <aws/s3-crt/model/GetObjectRequest.h>
#include <aws/s3-crt/model/ListObjectsV2Request.h>
#include <aws/s3-crt/model/PutObjectRequest.h>

#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <utility>
#include <optional>

#include "common/backend_api/object_storage/object_storage.h"
#include "s3/client/client.h"

#include "common/exception/exception.h"

#include "utils/logging/logging.h"
#include "utils/env/env.h"
#include "utils/fd/fd.h"

namespace runai::llm::streamer::impl::s3
{

static bool starts_with_ci(const Aws::String & str, const Aws::String & prefix)
{
    if (str.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(str[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i])))
            return false;
    }
    return true;
}

EndpointParseResult parse_endpoint_scheme(const Aws::String & endpoint)
{
    const Aws::String https_prefix("https://");
    const Aws::String http_prefix("http://");

    if (starts_with_ci(endpoint, https_prefix))
    {
        return { endpoint.substr(https_prefix.size()), Aws::Http::Scheme::HTTPS };
    }
    if (starts_with_ci(endpoint, http_prefix))
    {
        return { endpoint.substr(http_prefix.size()), Aws::Http::Scheme::HTTP };
    }
    return { endpoint, std::nullopt };
}

bool application_retryable_error(bool aws_should_retry, int http_status, int error_type)
{
    if (http_status < 0)
    {
        using Aws::Client::CoreErrors;
        switch (error_type)
        {
        case static_cast<int>(CoreErrors::INVALID_PARAMETER_VALUE):
        case static_cast<int>(CoreErrors::MISSING_PARAMETER):
        case static_cast<int>(CoreErrors::REQUEST_TIME_TOO_SKEWED):
        case static_cast<int>(CoreErrors::CLIENT_SIGNING_FAILURE):
        case static_cast<int>(CoreErrors::USER_CANCELLED):
            return false;
        default:
            return true;
        }
    }
    if (http_status >= 500)
    {
        return true;
    }
    if (http_status >= 400 && http_status < 500)
    {
        return http_status == 408 || http_status == 429;
    }
    return aws_should_retry;
}

std::optional<Aws::String> convert(const char * input)
{
    std::optional<Aws::String> result = std::nullopt;
    if (input)
    {
        result = Aws::String(input);
    }
    return result;
}

bool parse_use_virtual_addressing(const char * value)
{
    if (value != nullptr && strcmp(value, "1") == 0)
    {
        return true;
    }
    if (value != nullptr && strcmp(value, "0") == 0)
    {
        return false;
    }

    LOG(ERROR) << "Invalid " << common::s3::Credentials::USE_VIRTUAL_ADDRESSING_KEY << " value '"
               << (value != nullptr ? value : "") << "'; expected 0 or 1";
    throw common::Exception(common::ResponseCode::InvalidParameterError);
}

S3ClientBase::S3ClientBase(const common::backend_api::ObjectClientConfig_t & config, bool write) :
    common::IClient(write),
    _endpoint(convert(config.endpoint_url)),
    _chunk_bytesize(config.default_storage_chunk_size)
{
    auto ptr = config.initial_params;
    if (ptr)
    {
        for (size_t i = 0; i < config.num_initial_params; ++i, ++ptr)
        {
            const char* key = ptr->key;
            const char* value = ptr->value;
            if (strcmp(key, common::s3::Credentials::ACCESS_KEY_ID_KEY) == 0)
            {
                _key = convert(value);
            }
            else if (strcmp(key, common::s3::Credentials::SECRET_ACCESS_KEY_KEY) == 0)
            {
                _secret = convert(value);
            }
            else if (strcmp(key, common::s3::Credentials::SESSION_TOKEN_KEY) == 0)
            {
                _token = convert(value);
            }
            else if (strcmp(key, common::s3::Credentials::REGION_KEY) == 0)
            {
                _region = convert(value);
            }
            else if (strcmp(key, common::s3::Credentials::USE_VIRTUAL_ADDRESSING_KEY) == 0)
            {
                _use_virtual_addressing = parse_use_virtual_addressing(value);
            }
            else
            {
                LOG(WARNING) << "Unknown initial parameter: " << key;
            }
        }
    }

    // Build explicit credentials when an access key was provided; otherwise leave
    // _client_credentials null so the client falls back to the AWS default
    // credential provider chain (environment, profile, SSO, IMDS, etc.)
    if (_key.has_value() && _secret.has_value())
    {
        _client_credentials = std::make_unique<Aws::Auth::AWSCredentials>(
            _key.value(),
            _secret.value(),
            _token.has_value() ? _token.value() : Aws::String(""));
    }
}

bool S3ClientBase::verify_credentials_member(const std::optional<Aws::String>& member, const std::optional<Aws::String>& value, const char * name) const
{
    if (member.has_value())
    {
        if (!value.has_value())
        {
            LOG(DEBUG) << "credentials member " << name << " is set, but provided member is nullptr";
            return false;
        }
        if (member.value() != value.value())
        {
            LOG(DEBUG) << "credentials member " << name << " doesn't match the provided value";
            return false;
        }
    }
    else if (value.has_value()) // must be nullptr and not empty string
    {
        LOG(DEBUG) << "credentials member " << name << " is not set, but provided member is not nullptr";
        return false;
    }
    LOG(DEBUG) << "credentials member " << name << " verified";
    return true;
}

bool S3ClientBase::verify_credentials(const common::backend_api::ObjectClientConfig_t & config) const
{
    S3ClientBase other(config);
    return (verify_credentials_member(_key, other._key, "access key") &&
            verify_credentials_member(_secret, other._secret, "secret") &&
            verify_credentials_member(_token, other._token, "session token") &&
            verify_credentials_member(_region, other._region, "region") &&
            verify_credentials_member(_endpoint, other._endpoint, "endpoint") &&
            // a client keeps the addressing style it was created with
            _use_virtual_addressing == other._use_virtual_addressing);
}

S3Client::S3Client(const common::backend_api::ObjectClientConfig_t & config, bool write) :
    S3ClientBase(config, write),
    _stop(false),
    _application_retries_enabled(utils::getenv<unsigned long>("RUNAI_STREAMER_S3_TIMEOUT", 0UL) > 0),
    _zero_copy(utils::getenv<bool>("RUNAI_STREAMER_S3_ZERO_COPY", true)),
    _client_config(write),
    _responder(nullptr)
{
    if (!_zero_copy)
    {
        LOG(INFO) << "S3 zero-copy downloads disabled (RUNAI_STREAMER_S3_ZERO_COPY=0)";
    }

    if (_endpoint.has_value()) // endpoint passed as parameter by user application (in credentials)
    {
        // Strip the scheme from the endpoint and set it separately.
        // Including http:// in endpointOverride causes the CRT to produce
        // absolute-form request lines (GET http://host/path) which most
        // S3-compatible servers reject.
        auto parsed = parse_endpoint_scheme(_endpoint.value());
        if (parsed.host.empty() || parsed.host[0] == ':')
        {
            LOG(ERROR) << "Invalid endpoint (no host): " << _endpoint.value();
            throw common::Exception(common::ResponseCode::FileAccessError);
        }
        _client_config.config.endpointOverride = parsed.host;
        if (parsed.scheme.has_value())
        {
            _client_config.config.scheme = parsed.scheme.value();
            LOG(DEBUG) << "Setting endpoint override to " << parsed.host
                       << " with scheme " << (parsed.scheme.value() == Aws::Http::Scheme::HTTPS ? "HTTPS" : "HTTP");
        }
        else
        {
            LOG(DEBUG) << "Setting endpoint override to " << parsed.host << " (no explicit scheme)";
        }
    }

    if (_use_virtual_addressing.has_value()) // passed by the user application (in credentials)
    {
        _client_config.config.useVirtualAddressing = _use_virtual_addressing.value();
        LOG(DEBUG) << "Setting s3 configuration useVirtualAddressing to " << _client_config.config.useVirtualAddressing << " for this client";
    }
    else if (utils::try_getenv("RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING", _client_config.config.useVirtualAddressing))
    {
        LOG(DEBUG) << "Setting s3 configuration useVirtualAddressing to " << _client_config.config.useVirtualAddressing;
    }

    if (_region.has_value())
    {
        LOG(DEBUG) << "Setting s3 region to " << _region.value();
        _client_config.config.region = _region.value();
    }

    // Resolve the TLS CA bundle: the AWS_CA_BUNDLE environment variable takes
    // precedence; otherwise fall back to the "ca_bundle" setting in the shared
    // AWS config profile (~/.aws/config), matching boto3/aws-cli behavior. The
    // config file is already parsed and cached by Aws::InitAPI (see s3_init).
    if (!utils::try_getenv("AWS_CA_BUNDLE", _client_config.config.caFile))
    {
        const auto ca_bundle = Aws::Config::GetCachedConfigValue(Aws::Auth::GetConfigProfileName(), "ca_bundle");
        if (!ca_bundle.empty())
        {
            _client_config.config.caFile = ca_bundle;
        }
    }

    if (!_client_config.config.caFile.empty())
    {
        LOG(DEBUG) << "Setting s3 configuration ca certificate file to " << _client_config.config.caFile;

        // verify file exists
        if (!utils::Fd::exists(_client_config.config.caFile))
        {
            LOG(ERROR) << "CA cert file not found: " << _client_config.config.caFile;
            throw common::Exception(common::ResponseCode::CaFileNotFound);
        }
    }

    if (_client_credentials == nullptr)
    {
        _client = std::make_unique<Aws::S3Crt::S3CrtClient>(_client_config.config);
        LOG(DEBUG) << "Using default authentication";
    }
    else
    {
        LOG(DEBUG) << "Creating S3 client with given credentials";
        _client = std::make_unique<Aws::S3Crt::S3CrtClient>(*_client_credentials, _client_config.config);
    }

    // Compute the in-flight window from the already-configured chunk size
    // (default_storage_chunk_size, stored as _chunk_bytesize) and the effective
    // throughputTargetGbps - no env re-reading of the chunk size.
    _max_inflight_bytes = inflight_window_bytes(_chunk_bytesize, _client_config.config.throughputTargetGbps);
}

// returns response object that contains the index of the range in ranges vector  which was passed in the request (0... number of ranges - 1)
common::backend_api::Response S3Client::async_read_response()
{
    if (_responder == nullptr)
    {
        LOG(WARNING) << "Requesting response with uninitialized responder";
        return common::ResponseCode::FinishedError;
    }

    return _responder->pop();
}


common::backend_api::ResponseCode_t S3Client::async_read(const char* path,
                                                         common::backend_api::ObjectRange_t range,
                                                         char* destination_buffer,
                                                         common::backend_api::ObjectRequestId_t request_id)
{
    // Nothing new once stopping. The request would be sent and paid for, then reported FinishedError
    // like every other read on a stopped client - and until it lands it writes into a staging buffer
    // the pool has already taken back. Before the increment, so no response is expected for a read
    // never issued.
    if (_stop)
    {
        return common::ResponseCode::FinishedError;
    }

    if (_responder == nullptr)
    {
        _responder = std::make_shared<Responder>(1);
    }
    else
    {
        _responder->increment(1);
    }

    const auto uri = common::s3::StorageUri(path);
    Aws::String bucket_name(uri.bucket);
    Aws::String path_name(uri.path);

    // The caller (worker) already split the object into chunks and manages the in-flight
    // window; submit this chunk as a single ranged GET and report exactly one completion
    // for it. request_id is a unique per-chunk id - the worker maps it back to the owning
    // task and reports the task done once all of its chunks have completed.
    char * buffer = destination_buffer;
    const size_t bytesize = range.length;

    auto request = std::make_shared<Aws::S3Crt::Model::GetObjectRequest>();
    request->SetBucket(bucket_name);
    request->SetKey(path_name);
    std::string range_str = "bytes=" + std::to_string(range.offset) + "-" + std::to_string(range.offset + bytesize - 1);
    request->SetRange(range_str.c_str());

    if (_zero_copy)
    {
        // The CRT writes the range straight into buffer (aws-c-s3 recv_buffer), no copy through
        // the SDK response stream. buffer must stay valid, and not be reused for another in-flight
        // request, until the outcome callback below runs; on failure its content is undefined.
        request->SetRecvBuffer(Aws::Crt::ByteBufFromEmptyArray(reinterpret_cast<uint8_t*>(buffer), bytesize));
    }
    else
    {
        request->SetResponseStreamFactory(
            [buffer, bytesize]()
            {
                std::unique_ptr<Aws::StringStream>
                        stream(Aws::New<Aws::StringStream>("RunaiBuffer"));

                stream->rdbuf()->pubsetbuf(buffer, bytesize);

                return stream.release();
            });
    }

    _client->GetObjectAsync(*request, [request, responder = _responder, request_id, bytesize,
                                      application_retries_enabled = _application_retries_enabled](const Aws::S3Crt::S3CrtClient*, const Aws::S3Crt::Model::GetObjectRequest&,
                                                                    const Aws::S3Crt::Model::GetObjectOutcome& outcome,
                                                                    const std::shared_ptr<const Aws::Client::AsyncCallerContext>&) {
        if (outcome.IsSuccess())
        {
            // A success outcome does not guarantee the body matched the requested range: a
            // mis-serving endpoint (e.g. a 200 full-object response instead of a 206 partial)
            // can under- or over-fill the caller's fixed buffer, leaving stale bytes in the
            // tail. Verify the reported length before reporting the chunk done.
            const long long content_length = outcome.GetResult().GetContentLength();
            if (content_length != static_cast<long long>(bytesize))
            {
                LOG(ERROR) << "Async read chunk of request " << request_id << " returned "
                           << content_length << " bytes, expected " << bytesize;
                responder->push(common::backend_api::Response(request_id, common::ResponseCode::FileTruncatedError));
                return;
            }
            LOG(SPAM) << "Async read chunk of request " << request_id << " succeeded";
            responder->push(common::backend_api::Response(request_id, common::ResponseCode::Success));
        }
        else
        {
            const auto & err = outcome.GetError();
            const int http_status = static_cast<int>(err.GetResponseCode());
            const int error_type = static_cast<int>(err.GetErrorType());
            const bool retryable = application_retries_enabled &&
                application_retryable_error(err.ShouldRetry(), http_status, error_type);
            if (retryable)
            {
                LOG(DEBUG) << "Failed to download s3 object of request " << request_id << " "
                           << err.GetExceptionName() << ": " << err.GetMessage()
                           << " (http_status=" << http_status << ", error_type=" << error_type
                           << ", retryable=true)";
            }
            else
            {
                LOG(ERROR) << "Failed to download s3 object of request " << request_id << " "
                           << err.GetExceptionName() << ": " << err.GetMessage()
                           << " (http_status=" << http_status << ", error_type=" << error_type
                           << ", retryable=false)";
            }
            responder->push(common::backend_api::Response(
                request_id,
                retryable ? common::ResponseCode::RetryableFileAccessError
                          : common::ResponseCode::FileAccessError));
        }
    });

    return _stop ? common::ResponseCode::FinishedError : common::ResponseCode::Success;
}

namespace
{

// The body of an upload: forward only, each read asks the source callback for the bytes.
class SourceBuf : public std::streambuf
{
 public:
    SourceBuf(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size) :
        _source_callback(source_callback),
        _source_context(source_context),
        _left(total_size == 0 ? static_cast<size_t>(-1) : total_size)
    {}

 protected:
    std::streamsize xsgetn(char * destination, std::streamsize count) override
    {
        const auto wanted = std::min(static_cast<size_t>(count), _left);
        if (wanted == 0)
        {
            return 0;
        }

        const auto copied = _source_callback(_source_context, destination, wanted);
        if (copied == common::backend_api::OBJECT_WRITE_FAILED || copied > wanted)
        {
            // The istream catches it and reports a failed read; a short read would end the object instead.
            throw std::runtime_error("upload source failed");
        }
        if (copied < wanted)
        {
            _left = 0;
        }
        else if (_left != static_cast<size_t>(-1))
        {
            _left -= copied;
        }
        return static_cast<std::streamsize>(copied);
    }

    int_type underflow() override
    {
        if (xsgetn(&_one, 1) != 1)
        {
            return traits_type::eof();
        }
        setg(&_one, &_one, &_one + 1);
        return traits_type::to_int_type(_one);
    }

 private:
    const common::backend_api::ObjectWriteSource_t _source_callback;
    void * const _source_context;
    size_t _left;
    char _one = 0;
};

struct SourceStream : Aws::IOStream
{
    SourceStream(common::backend_api::ObjectWriteSource_t source_callback, void * source_context, size_t total_size) :
        Aws::IOStream(nullptr),
        buffer(source_callback, source_context, total_size)
    {
        rdbuf(&buffer);
    }

    SourceBuf buffer;
};

} // namespace

common::ResponseCode S3Client::upload_start(const char* path, size_t total_size,
                                            common::backend_api::ObjectWriteSource_t source_callback, void* source_context,
                                            common::backend_api::ObjectWriteDone_t done_callback, void* done_context)
{
    if (!write_client() || path == nullptr || source_callback == nullptr || done_callback == nullptr)
    {
        return common::ResponseCode::InvalidParameterError;
    }

    if (_stop)
    {
        return common::ResponseCode::FinishedError;
    }

    const auto uri = common::s3::StorageUri(path);

    Aws::S3Crt::Model::PutObjectRequest request;
    request.SetBucket(Aws::String(uri.bucket));
    request.SetKey(Aws::String(uri.path));
    if (total_size != 0)
    {
        request.SetContentLength(static_cast<long long>(total_size));
    }
    request.SetBody(Aws::MakeShared<SourceStream>("RunaiUpload", source_callback, source_context, total_size));
    if (_client_config.write_checksum != Aws::S3Crt::Model::ChecksumAlgorithm::NOT_SET)
    {
        request.SetChecksumAlgorithm(_client_config.write_checksum);
    }

    if (_uploading->exchange(true))
    {
        LOG(ERROR) << "Cannot upload " << path << ": the client has an upload that has not ended";
        return common::ResponseCode::BusyError;
    }

    const auto handler =
        [done_callback, done_context, uploading = _uploading, name = std::string(path)](const Aws::S3Crt::S3CrtClient *,
                                                                 const Aws::S3Crt::Model::PutObjectRequest &,
                                                                 const Aws::S3Crt::Model::PutObjectOutcome & outcome,
                                                                 const std::shared_ptr<const Aws::Client::AsyncCallerContext> &)
        {
            auto result = common::ResponseCode::Success;
            if (!outcome.IsSuccess())
            {
                const auto & err = outcome.GetError();
                LOG(ERROR) << "Failed to upload " << name << " " << err.GetExceptionName() << ": " << err.GetMessage()
                           << " (http_status=" << static_cast<int>(err.GetResponseCode()) << ")";
                result = common::ResponseCode::FileAccessError;
            }
            // Before the callback: its receiver may start the client's next upload from it.
            uploading->store(false);
            done_callback(done_context, result);
        };

    try
    {
        _client->PutObjectAsync(request, handler);
    }
    catch (...)
    {
        _uploading->store(false);
        throw;
    }

    return common::ResponseCode::Success;
}

void S3Client::stop()
{
    _stop = true;
    if (_responder != nullptr)
    {
        _responder->stop();
    }
}

common::ResponseCode S3Client::list_files(
    const char* prefix,
    int is_recursive,
    std::vector<std::pair<std::string, size_t>>& results)
{
    const auto uri = common::s3::StorageUri(prefix);

    Aws::S3Crt::Model::ListObjectsV2Request request;
    request.SetBucket(uri.bucket.c_str());
    request.SetPrefix(uri.path.c_str());
    if (!is_recursive)
    {
        request.SetDelimiter("/");
    }

    const std::string uri_prefix = uri.scheme + "://" + uri.bucket + "/";

    bool done = false;
    while (!done)
    {
        auto outcome = _client->ListObjectsV2(request);
        if (!outcome.IsSuccess())
        {
            const auto& err = outcome.GetError();
            LOG(ERROR) << "S3 ListObjectsV2 failed: " << err.GetExceptionName() << ": " << err.GetMessage();
            return common::ResponseCode::FileAccessError;
        }

        const auto& result = outcome.GetResult();
        for (const auto& obj : result.GetContents())
        {
            const auto& key = obj.GetKey();
            // skip zero-byte directory marker objects (keys ending with "/")
            if (!key.empty() && key.back() == '/')
            {
                continue;
            }
            results.emplace_back(uri_prefix + std::string(key), static_cast<size_t>(obj.GetSize()));
        }

        if (result.GetIsTruncated())
        {
            request.SetContinuationToken(result.GetNextContinuationToken());
        }
        else
        {
            done = true;
        }
    }

    return common::ResponseCode::Success;
}

}; // namespace runai::llm::streamer::impl::s3
