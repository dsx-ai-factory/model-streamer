/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hari
 * SPDX-License-Identifier: Apache-2.0
 */

#include <regex>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <type_traits>

#include "common/backend_api/object_storage/utils.h"
#include "common/s3_wrapper/s3_wrapper.h"
#include "common/s3_credentials/s3_credentials.h"
#include "common/exception/exception.h"

#include "utils/env/env.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::common::s3
{

static std::mutex contexts_mutex;
static std::vector<std::weak_ptr<BackendContext>> contexts;

S3ClientWrapper::Params::Params(std::shared_ptr<StorageUri> uri, const Credentials & credentials, size_t chunk_bytesize,
                                unsigned concurrent_readers) :
    chunk_bytesize(chunk_bytesize),
    uri(uri),
    credentials(credentials),
    concurrent_readers(concurrent_readers)
{
    if (auto ep = credentials.endpoint(); ep.has_value()) // endpoint passed as parameter by user application (in credentials)
    {
        _endpoint = ep.value();
        LOG(DEBUG) <<"Using credentials endpoint " << ep.value();
    }
    else
    {
        // endpoint passed as environment variable: the S3-specific AWS_ENDPOINT_URL_S3 takes precedence over the
        // global AWS_ENDPOINT_URL, as in the AWS SDKs. An empty value counts as unset.
        std::string endpoint = utils::getenv<std::string>("AWS_ENDPOINT_URL_S3", "");
        if (endpoint.empty())
        {
            endpoint = utils::getenv<std::string>("AWS_ENDPOINT_URL", "");
        }

        if (!endpoint.empty())
        {
            bool override_endpoint_flag = utils::getenv<bool>("RUNAI_STREAMER_OVERRIDE_ENDPOINT_URL", true);
            if (override_endpoint_flag)
            {
                _endpoint = endpoint;
            }
            LOG(DEBUG) << "Using environment variable endpoint " << endpoint << (override_endpoint_flag ? " , using configuration parameter endpointOverride" : "");
        }
    }
}

const common::backend_api::ObjectClientConfig_t S3ClientWrapper::Params::to_config(std::vector<common::backend_api::ObjectConfigParam_t> & initial_params) const
{
    common::backend_api::ObjectClientConfig_t config;
    config.endpoint_url = _endpoint.empty() ? nullptr : _endpoint.c_str();

    credentials.to_object_client_config(initial_params);
    config.num_initial_params = initial_params.size();
    config.initial_params = initial_params.data();
    config.default_storage_chunk_size = chunk_bytesize;
    config.concurrent_readers = concurrent_readers;
    return config;
}

size_t S3ClientWrapper::max_inflight_bytes()
{
    constexpr size_t unbounded = static_cast<size_t>(-1);

    char buf[32] = {0};
    unsigned int len = sizeof(buf);
    auto ret = _context->api().get_backend_config(_context->backend_handle(), "max_inflight_bytes", buf, &len);
    if (ret != ResponseCode::Success)
    {
        return unbounded;
    }
    buf[sizeof(buf) - 1] = '\0';
    return static_cast<size_t>(std::strtoull(buf, nullptr, 10));
}

const utils::Semver min_glibc_semver = utils::Semver(description(static_cast<int>(ResponseCode::GlibcPrerequisite)));

const ObjectPluginType ObjectPluginType::ObjStorageGCS(PluginID::GCS, obj_plugin_gcs_name, lib_streamer_gcs_so_name);
const ObjectPluginType ObjectPluginType::ObjStorageS3(PluginID::S3, obj_plugin_s3_name, lib_streamer_s3_so_name);
const ObjectPluginType ObjectPluginType::ObjStorageAzure(PluginID::AZURE, obj_plugin_azure_name, lib_streamer_azure_so_name);

static std::shared_ptr<utils::Dylib> open_object_storage_impl(const ObjectPluginType & plugin_type)
{
    try
    {
        return std::make_shared<utils::Dylib>(plugin_type.so_name().c_str());
    }
    catch (...)
    {
        LOG(ERROR) << "Failed to open storage backend for " << plugin_type.name() << ": " << plugin_type.so_name();
    }
    switch(plugin_type.id()) {
        case PluginID::GCS:
            throw Exception(ResponseCode::GCSNotSupported);
        case PluginID::S3:
            throw Exception(ResponseCode::S3NotSupported);
        case PluginID::AZURE:
            throw Exception(ResponseCode::AzureBlobNotSupported);
    }
    throw Exception(ResponseCode::UnknownError);
}

PluginLibrary::PluginLibrary(const ObjectPluginType & type) :
    type(type),
    dylib_ptr(open_object_storage_impl(type))
{
    ASSERT(dylib_ptr != nullptr) << "Failed to open libstreamer shared library"; // should never happen

    resolve_api();
    LOG(DEBUG) << "Loaded object storage plugin " << type.name();
}

void PluginLibrary::resolve_api()
{
    // Resolve every plugin entry point once, here, instead of per call. dlsym takes the process-wide
    // dynamic-linker lock, so resolving on the hot read/response path would serialize all workers on it.
    //
    // Every entry point outside a feature is required, so a missing one fails the load - fail fast, before
    // any client is created or any read is submitted (this makes resolve_api a conformance check on the
    // plugin).
    // dlsym throws a bare std::exception for a missing symbol, which the client-build catch (in
    // ObjectStorageWorker) would only see as a generic UnknownError; wrap it as a typed ObjPluginLoadError so
    // the failure is attributed to the plugin (an incomplete / ABI-mismatched library).
    auto require = [this](auto & fn, const char * name)
    {
        using Fn = typename std::remove_reference<decltype(fn)>::type;
        try
        {
            fn = dylib_ptr->dlsym<Fn>(name);
        }
        catch (...)
        {
            LOG(ERROR) << "Object storage plugin is missing required symbol '" << name << "'";
            throw Exception(ResponseCode::ObjPluginLoadError);
        }
    };

    require(api.open_backend,                "obj_open_backend");
    require(api.close_backend,               "obj_close_backend");
    require(api.create_manager,              "obj_create_manager");
    require(api.manager_get_client,          "obj_manager_get_client");
    require(api.release_client,              "obj_release_client");
    require(api.destroy_manager,             "obj_destroy_manager");
    require(api.manager_stop,                "obj_manager_stop");
    require(api.request_read,                "obj_request_read");
    require(api.wait_for_completions,        "obj_wait_for_completions");
    require(api.list_files,                  "obj_list_files");
    require(api.free_file_list,              "obj_free_file_list");
    require(api.get_backend_shutdown_policy, "obj_get_backend_shutdown_policy");
    require(api.get_backend_config,          "obj_get_backend_config");

    // An entry point of a feature: a plugin that lacks it loads without the feature, see PluginApi.
    auto optional = [this](auto & fn, const char * name)
    {
        using Fn = typename std::remove_reference<decltype(fn)>::type;
        try
        {
            fn = dylib_ptr->dlsym<Fn>(name);
        }
        catch (...)
        {
            fn = nullptr;
        }
    };

    optional(api.manager_get_write_client, "obj_manager_get_write_client");
    optional(api.upload_start,             "obj_upload_start");
}

PluginRegistry::PluginRegistry() :
    _loader([](const ObjectPluginType & type) { return std::make_shared<PluginLibrary>(type); })
{}

PluginRegistry & PluginRegistry::instance()
{
    static PluginRegistry registry;
    return registry;
}

void PluginRegistry::set_process_exit_cleanup(void (*cleanup)())
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    _exit_cleanup = cleanup;
}

common::ResponseCode PluginRegistry::register_process_exit_cleanup(const std::shared_ptr<PluginLibrary> & library)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    if (_exit_cleanup != nullptr && !library->_exit_cleanup_registered)
    {
        // Register after backend initialization so streamers close before the SDK shuts down.
        if (std::atexit(_exit_cleanup) != 0)
        {
            return common::ResponseCode::UnknownError;
        }
        library->_exit_cleanup_registered = true;
    }
    return common::ResponseCode::Success;
}

void PluginRegistry::set_loader(Loader loader)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    _loader = loader ? std::move(loader)
                     : Loader([](const ObjectPluginType & type) { return std::make_shared<PluginLibrary>(type); });
}

void PluginRegistry::reset()
{
    std::map<PluginID, std::shared_ptr<Entry>> entries;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        entries.swap(_entries);
    }
    // the libraries unload here, outside the lock, when no context holds them
}

std::shared_ptr<PluginLibrary> PluginRegistry::acquire(const ObjectPluginType & type)
{
    std::shared_ptr<Entry> entry;
    Loader loader;
    {
        // Held only to find the entry, never across the load: a slow load of one plugin must not block another.
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        auto & slot = _entries[type.id()];
        if (slot == nullptr)
        {
            slot = std::make_shared<Entry>();
        }
        entry = slot;
        loader = _loader;
    }

    // One caller loads while the others of this entry wait. A throw leaves the library unset, so the next
    // caller loads again. Not std::call_once: its retry after an exception hangs on the toolchain's libstdc++.
    const auto load_guard = std::unique_lock<std::mutex>(entry->mutex);
    if (entry->library == nullptr)
    {
        entry->library = loader(type);
    }
    auto library = entry->library;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);
        entry->ready = library;
    }
    return library;
}

std::vector<std::shared_ptr<PluginLibrary>> PluginRegistry::loaded()
{
    std::vector<std::shared_ptr<PluginLibrary>> libraries;
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    for (const auto & [id, entry] : _entries)
    {
        // a plugin that is loading now is not ready yet; the entry mutex is never taken here
        if (auto library = entry->ready.lock())
        {
            libraries.push_back(std::move(library));
        }
    }
    return libraries;
}

void PluginRegistry::release_if_unused(const ObjectPluginType & type)
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    const auto it = _entries.find(type.id());
    if (it == _entries.end())
    {
        return;
    }

    const auto & entry = it->second;
    // The registry is the only holder: no acquire is in flight (it holds the entry) and no context or client
    // holds the library.
    if (entry.use_count() != 1)
    {
        return;
    }
    // keeps the entry, and so its mutex, alive past the erase below
    const std::shared_ptr<Entry> keep_alive = entry;
    const auto entry_guard = std::unique_lock<std::mutex>(keep_alive->mutex, std::try_to_lock);
    if (!entry_guard.owns_lock() || keep_alive->library == nullptr || keep_alive->library.use_count() != 1)
    {
        return;
    }

    const auto policy = entry->library->api.get_backend_shutdown_policy();
    if (policy == common::backend_api::ObjectShutdownPolicy_t::OBJECT_SHUTDOWN_POLICY_ON_STREAMER_SHUTDOWN)
    {
        LOG(DEBUG) << "Unloading object storage plugin " << type.name();
        _entries.erase(it);
    }
    else if (policy == common::backend_api::ObjectShutdownPolicy_t::OBJECT_SHUTDOWN_POLICY_ON_PROCESS_EXIT)
    {
        LOG(DEBUG) << "Object storage plugin " << type.name() << " will be closed on process exit";
    }
    else
    {
        LOG(ERROR) << "Unknown object storage backend shutdown policy";
    }
}

const ObjectPluginType BackendContext::get_libstreamers_plugin_type(const std::shared_ptr<common::s3::StorageUri> & uri) {
    if (uri != nullptr && uri->is_gcs()) {
        return ObjectPluginType::ObjStorageGCS;
    } else if (uri != nullptr && uri->is_azure()) {
        return ObjectPluginType::ObjStorageAzure;
    } else {
        return ObjectPluginType::ObjStorageS3;
    }
}

std::shared_ptr<BackendContext> BackendContext::make(const ObjectPluginType & type)
{
    auto context = std::make_shared<BackendContext>(PluginRegistry::instance().acquire(type));
    const auto guard = std::unique_lock<std::mutex>(contexts_mutex);
    contexts.erase(std::remove_if(contexts.begin(), contexts.end(),
        [](const auto & entry) { return entry.expired(); }), contexts.end());
    contexts.push_back(context);
    return context;
}

BackendContext::BackendContext(std::shared_ptr<PluginLibrary> library) :
    _library(std::move(library))
{
    ASSERT(_library != nullptr) << "Object storage plugin is not loaded";

    auto ret = _library->api.open_backend(&_backend_handle);
    if (ret != ResponseCode::Success)
    {
        LOG(ERROR) << "Failed to open object storage";
        const auto type = _library->type;
        _library.reset();
        PluginRegistry::instance().release_if_unused(type);
        throw Exception(ret);
    }
    ret = PluginRegistry::instance().register_process_exit_cleanup(_library);
    if (ret == ResponseCode::Success)
    {
        ret = _library->api.create_manager(&_manager_handle);
    }
    if (ret != ResponseCode::Success)
    {
        _library->api.close_backend(_backend_handle);
        const auto type = _library->type;
        _library.reset();
        PluginRegistry::instance().release_if_unused(type);
        throw Exception(ret);
    }
    LOG(DEBUG) << "Opened object storage";
}

BackendContext::~BackendContext()
{
    const auto type = _library->type;
    try
    {
        cleanup();
        if (_library->api.close_backend(_backend_handle) != ResponseCode::Success)
        {
            LOG(ERROR) << "Failed to close object storage";
        }
    }
    catch (const std::exception &)
    {
        LOG(ERROR) << "Caught exception while closing object storage";
    }

    _library.reset();
    try
    {
        PluginRegistry::instance().release_if_unused(type);
    }
    catch(...)
    {
    }
}

void BackendContext::stop()
{
    const auto guard = std::unique_lock<std::mutex>(_manager_mutex);
    if (_manager_handle != nullptr)
    {
        _library->api.manager_stop(_manager_handle);
    }
}

void BackendContext::cleanup()
{
    const auto guard = std::unique_lock<std::mutex>(_manager_mutex);
    if (_manager_handle != nullptr)
    {
        auto ret = _library->api.destroy_manager(_manager_handle);
        if (ret != ResponseCode::Success)
        {
            throw Exception(ret);
        }
        _manager_handle = nullptr;
    }
}

void S3ClientWrapper::shutdown()
{
    try
    {
        LOG(DEBUG) << "Shutting down S3 client wrapper";
        auto libraries = PluginRegistry::instance().loaded();
        std::vector<ObjectPluginType> types;
        for (const auto & library : libraries)
        {
            types.push_back(library->type);
        }

        // release_if_unused needs this function's own references gone
        libraries.clear();
        for (const auto & type : types)
        {
            PluginRegistry::instance().release_if_unused(type);
        }
    }
    catch(...)
    {
    }
}

void S3ClientWrapper::stop()
{
    try
    {
        std::vector<std::shared_ptr<BackendContext>> active;
        {
            const auto guard = std::unique_lock<std::mutex>(contexts_mutex);
            for (const auto & entry : contexts)
            {
                if (auto context = entry.lock())
                {
                    active.push_back(std::move(context));
                }
            }
        }
        for (const auto & context : active)
        {
            context->stop();
        }
    }
    catch(...)
    {
    }
}

S3ClientWrapper::S3ClientWrapper(std::shared_ptr<BackendContext> context, const Params & params, bool write) :
    _context(std::move(context)),
    _s3_client(nullptr)
{
    ASSERT(_context != nullptr) << "Backend context is missing";
    _s3_client = create_client(params, write);
    LOG(SPAM) << "Created client for uri " << *params.uri;
}

S3ClientWrapper::S3ClientWrapper(const Params & params) :
    S3ClientWrapper(BackendContext::make(BackendContext::get_libstreamers_plugin_type(params.uri)), params)
{}

S3ClientWrapper::~S3ClientWrapper()
{
    try
    {
        ASSERT(_context != nullptr) << "Backend context is missing";
        const auto ret = static_cast<common::ResponseCode>(_context->api().release_client(_s3_client));
        if (ret != common::ResponseCode::Success)
        {
            LOG(ERROR) << "The object storage plugin kept a client that was released: " << ret;
        }
    }
    catch(...)
    {
        LOG(ERROR) << "Caught exception while deleting s3 client";
    }
}


void * S3ClientWrapper::create_client(const Params & params, bool write)
{
    if (write && !_context->api().supports_write())
    {
        LOG(ERROR) << "The " << _context->type().name() << " plugin does not support writing";
        throw Exception(ResponseCode::InvalidParameterError);
    }

    auto start = std::chrono::steady_clock::now();

    common::backend_api::ObjectClientHandle_t client;

    std::vector<common::backend_api::ObjectConfigParam_t> initial_params;
    const auto config = params.to_config(initial_params);

    const auto get_client = write ? _context->api().manager_get_write_client : _context->api().manager_get_client;
    auto ret = get_client(_context->manager_handle(), _context->backend_handle(), &config, &client);
    if (ret != ResponseCode::Success)
    {
        LOG(ERROR) << "Failed to create S3 client for uri " << *params.uri << " and endpoint " << common::backend_api::endpoint_url_for_logging(config);
        throw Exception(ret);
    }
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOG(SPAM) << "created s3 client in " << duration.count() << " ms";
    return client;
}

ResponseCode S3ClientWrapper::async_read(const Params & params, common::backend_api::ObjectRequestId_t request_id, const Range & range, char * buffer)
{
    return _context->api().request_read(_s3_client, params.uri->uri.c_str(), range.to_backend_api_range(), buffer, request_id);
}

common::ResponseCode S3ClientWrapper::async_read_response(std::vector<backend_api::ObjectCompletionEvent_t> & event_buffer, unsigned max_events_to_retrieve)
{
    if (max_events_to_retrieve == 0)
    {
        LOG(WARNING) << "Max events to retrieve is 0";
        return common::ResponseCode::Success;
    }

    event_buffer.resize(max_events_to_retrieve);
    unsigned int out_num_events_retrieved;
    auto ret = _context->api().wait_for_completions(_s3_client, event_buffer.data(), max_events_to_retrieve, &out_num_events_retrieved, common::backend_api::OBJECT_WAIT_MODE_BLOCK);

    if (ret == common::ResponseCode::Success)
    {
        ASSERT(out_num_events_retrieved >= 0 && out_num_events_retrieved <= max_events_to_retrieve);
        event_buffer.resize(out_num_events_retrieved);
    }
    return ret;
}

common::ResponseCode S3ClientWrapper::upload_start(const char * path, size_t total_size,
                                                   backend_api::ObjectWriteSource_t source_callback, void * source_context,
                                                   backend_api::ObjectWriteDone_t done_callback, void * done_context)
{
    if (!_context->api().supports_write())
    {
        return common::ResponseCode::InvalidParameterError;
    }
    return _context->api().upload_start(_s3_client, path, total_size, source_callback, source_context, done_callback, done_context);
}

common::ResponseCode S3ClientWrapper::list_files(
    const char* prefix,
    int is_recursive,
    common::backend_api::ObjectFileEntry_t** out_entries,
    unsigned* out_num_entries)
{
    return _context->api().list_files(_s3_client, prefix, is_recursive, out_entries, out_num_entries);
}

void S3ClientWrapper::free_file_list(
    common::backend_api::ObjectFileEntry_t* entries,
    unsigned num_entries)
{
    _context->api().free_file_list(entries, num_entries);
}

}; // namespace runai::llm::streamer::common::s3
