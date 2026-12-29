/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 Hari
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include "common/range/range.h"
#include "common/response_code/response_code.h"
#include "common/storage_uri/storage_uri.h"
#include "common/backend_api/object_storage/object_storage.h"
#include "common/backend_api/response/response.h"
#include "common/s3_credentials/s3_credentials.h"

#include "utils/dylib/dylib.h"
#include "utils/semver/semver.h"

namespace runai::llm::streamer::common::s3
{

static const std::string lib_streamer_s3_so_name = "libstreamers3.so";
static const std::string lib_streamer_gcs_so_name = "libstreamergcs.so";
static const std::string lib_streamer_azure_so_name = "libstreamerazure.so";
static const std::string obj_plugin_s3_name = "s3";
static const std::string obj_plugin_gcs_name = "gcs";
static const std::string obj_plugin_azure_name = "azure";

enum struct PluginID {
    GCS,
    S3,
    AZURE
};

/**
 * Type-safe enum for encapsulating plugin information (name, shared library)
 */
class ObjectPluginType {
private:
    PluginID _id;
    std::string _name;
    std::string _so_name;

    ObjectPluginType(PluginID id, std::string name, std::string so_name)
        : _id(id), _name(name), _so_name(so_name) {}

public:
    static const ObjectPluginType ObjStorageGCS;
    static const ObjectPluginType ObjStorageS3;
    static const ObjectPluginType ObjStorageAzure;

    std::string name() const { return _name; }
    std::string so_name() const { return _so_name; }
    constexpr PluginID id() const { return _id; }

    bool operator==(const ObjectPluginType& other) const {
        return _id == other._id;
    }
};

// Plugin C-ABI entry points. Resolved once per loaded library (see PluginLibrary), because dlsym takes the
// process-wide dynamic-linker lock: resolving per call would serialize every worker on the hot read/response path.
// The pointers live and die with the owning PluginLibrary's dylib_ptr.
struct PluginApi
{
   common::ResponseCode (*open_backend)(common::backend_api::ObjectBackendHandle_t*) = nullptr;
   common::ResponseCode (*close_backend)(common::backend_api::ObjectBackendHandle_t) = nullptr;
   common::ResponseCode (*create_manager)(common::backend_api::ObjectManagerHandle_t*) = nullptr;
   common::ResponseCode (*manager_get_client)(common::backend_api::ObjectManagerHandle_t, common::backend_api::ObjectBackendHandle_t, const common::backend_api::ObjectClientConfig_t*, common::backend_api::ObjectClientHandle_t*) = nullptr;
   common::ResponseCode (*release_client)(common::backend_api::ObjectClientHandle_t) = nullptr;
   common::ResponseCode (*destroy_manager)(common::backend_api::ObjectManagerHandle_t) = nullptr;
   common::ResponseCode (*manager_stop)(common::backend_api::ObjectManagerHandle_t) = nullptr;
   common::ResponseCode (*request_read)(common::backend_api::ObjectClientHandle_t, const char*, common::backend_api::ObjectRange_t, char*, common::backend_api::ObjectRequestId_t) = nullptr;
   common::ResponseCode (*wait_for_completions)(common::backend_api::ObjectClientHandle_t, common::backend_api::ObjectCompletionEvent_t*, unsigned int, unsigned int*, common::backend_api::ObjectWaitMode_t) = nullptr;
   common::backend_api::ResponseCode_t (*list_files)(common::backend_api::ObjectClientHandle_t, const char*, int, common::backend_api::ObjectFileEntry_t**, unsigned*) = nullptr;
   void (*free_file_list)(common::backend_api::ObjectFileEntry_t*, unsigned) = nullptr;
   common::backend_api::ObjectShutdownPolicy_t (*get_backend_shutdown_policy)() = nullptr;
   common::backend_api::ResponseCode_t (*get_backend_config)(common::backend_api::ObjectBackendHandle_t, const char*, char*, unsigned int*) = nullptr;

   // The write feature. A pointer is null when the plugin lacks the entry point.
   common::ResponseCode (*manager_get_write_client)(common::backend_api::ObjectManagerHandle_t, common::backend_api::ObjectBackendHandle_t, const common::backend_api::ObjectClientConfig_t*, common::backend_api::ObjectClientHandle_t*) = nullptr;
   common::ResponseCode (*upload_start)(common::backend_api::ObjectClientHandle_t, const char*, size_t, common::backend_api::ObjectWriteSource_t, void*, common::backend_api::ObjectWriteDone_t, void*) = nullptr;

   bool supports_write() const { return manager_get_write_client != nullptr && upload_start != nullptr; }
};

// One loaded object storage plugin library and its resolved entry points. Immutable after construction.
struct PluginLibrary
{
   // Loads the library and resolves every entry point. Throws Exception: S3NotSupported / GCSNotSupported /
   // AzureBlobNotSupported when the library cannot be opened, ObjPluginLoadError when an entry point is missing.
   explicit PluginLibrary(const ObjectPluginType & type);

   const ObjectPluginType type;
   std::shared_ptr<utils::Dylib> dylib_ptr;
   PluginApi api;

 private:
   friend struct PluginRegistry;
   bool _exit_cleanup_registered = false;

   // Every entry point but the upload ones is required: a missing one fails the load, before any client is
   // created or any read is submitted (a full-API conformance check on the plugin).
   void resolve_api();
};

// Process-wide registry: one PluginLibrary per plugin type, loaded on first use and shared by every streamer.
// Plugin types are independent: a slow or failed load of one never blocks another.
struct PluginRegistry
{
   using Loader = std::function<std::shared_ptr<PluginLibrary>(const ObjectPluginType &)>;

   static PluginRegistry & instance();

   void set_process_exit_cleanup(void (*cleanup)());
   common::ResponseCode register_process_exit_cleanup(const std::shared_ptr<PluginLibrary> & library);

   // Returns the loaded library of this type, loading it on first call. Concurrent callers of one type load
   // it once; callers of other types do not wait. A load that throws is not recorded: the next caller retries.
   std::shared_ptr<PluginLibrary> acquire(const ObjectPluginType & type);

   // The libraries loaded now. Never loads.
   std::vector<std::shared_ptr<PluginLibrary>> loaded();

   // Applies the plugin's shutdown policy once no context or client holds the library: unloads it under
   // OBJECT_SHUTDOWN_POLICY_ON_STREAMER_SHUTDOWN, keeps it loaded under ..._ON_PROCESS_EXIT. A library that
   // something still holds is left alone. Never loads.
   void release_if_unused(const ObjectPluginType & type);

   // Replaces the function that loads a library (tests only); an empty function restores the default.
   void set_loader(Loader loader);

   // Forgets every loaded library, whatever its policy (tests only).
   void reset();

 private:
   struct Entry
   {
      std::mutex mutex;   // held across the load of this plugin only
      std::shared_ptr<PluginLibrary> library;
      std::weak_ptr<PluginLibrary> ready;   // set under the registry mutex once library is loaded
   };

   PluginRegistry();

   std::mutex _mutex;
   std::map<PluginID, std::shared_ptr<Entry>> _entries;
   Loader _loader;
   void (*_exit_cleanup)() = nullptr;
};

// Owns one streamer's backend and manager; client wrappers share the context.
struct BackendContext
{
   // Acquires the library from the registry and opens the backend. Throws Exception.
   static std::shared_ptr<BackendContext> make(const ObjectPluginType & type);

   static const ObjectPluginType get_libstreamers_plugin_type(const std::shared_ptr<common::s3::StorageUri> & uri);

   // Destroys the manager and closes the backend; the shutdown policy governs the library lifetime.
   ~BackendContext();

   BackendContext(const BackendContext &) = delete;
   BackendContext & operator=(const BackendContext &) = delete;

   const ObjectPluginType & type() const { return _library->type; }
   const PluginApi & api() const { return _library->api; }
   common::backend_api::ObjectBackendHandle_t backend_handle() const { return _backend_handle; }

   // Stops this streamer's clients and wakes callers waiting for completions.
   void stop();

   // Destroys this manager after the workers have returned their clients.
   void cleanup();

   common::backend_api::ObjectManagerHandle_t manager_handle() const { return _manager_handle; }

   // Use make().
   explicit BackendContext(std::shared_ptr<PluginLibrary> library);

 private:
   std::shared_ptr<PluginLibrary> _library;
   common::backend_api::ObjectBackendHandle_t _backend_handle = nullptr;
   common::backend_api::ObjectManagerHandle_t _manager_handle = nullptr;
   std::mutex _manager_mutex;
};

struct S3ClientWrapper
{
      struct Params
      {
         Params()
         {}

         // concurrent_readers has no default: the streamer resolves it once, in Config, and every
         // caller states it. A plugin must never have to decide it.
         Params(std::shared_ptr<StorageUri> uri, const Credentials & credentials, size_t chunk_bytesize,
                unsigned concurrent_readers);

         Params(std::shared_ptr<StorageUri> uri, size_t chunk_bytesize, unsigned concurrent_readers) :
             Params(uri, Credentials(), chunk_bytesize, concurrent_readers)
         {}

         bool valid() const { return (uri.get() != nullptr); }

         size_t chunk_bytesize;
         std::shared_ptr<StorageUri> uri;
         Credentials credentials;

         // How many clients the caller will run at once.
         unsigned concurrent_readers;
         const common::backend_api::ObjectClientConfig_t to_config(std::vector<common::backend_api::ObjectConfigParam_t> & initial_params) const;

       private:
         std::string _endpoint;
      };

      // Builds a client from the streamer's backend context.
      // write: a client that uploads; throws InvalidParameterError when the plugin does not support writing.
      S3ClientWrapper(std::shared_ptr<BackendContext> context, const Params & params, bool write = false);

      // Builds a client from a context of its own, made for the plugin that params.uri selects.
      S3ClientWrapper(const Params & params);
      ~S3ClientWrapper();

      // request to read a continous range into a buffer
      // the range is divided into sub ranges, which will generate response whenever a full sub range is fully read
      // ranges - list of sub ranges
      // chunk_bytesize - size of chunk for reading in multi parts (minimal size is 5 MB)

      common::ResponseCode async_read(const Params & params, backend_api::ObjectRequestId_t request_id, const Range & ranges, char * buffer);
      common::ResponseCode async_read_response(std::vector<backend_api::ObjectCompletionEvent_t> & event_buffer, unsigned max_events_to_retrieve);

      // Starts the upload of the object at path, see obj_upload_start. Only on a client built for writing.
      common::ResponseCode upload_start(const char * path, size_t total_size,
                                        backend_api::ObjectWriteSource_t source_callback, void * source_context,
                                        backend_api::ObjectWriteDone_t done_callback, void * done_context);

      // This streamer's advertised in-flight window, or SIZE_MAX when the key is unavailable.
      size_t max_inflight_bytes();

      common::ResponseCode list_files(const char* prefix, int is_recursive,
                                      backend_api::ObjectFileEntry_t** out_entries,
                                      unsigned* out_num_entries);
      void free_file_list(backend_api::ObjectFileEntry_t* entries, unsigned num_entries);

      // stop - stops the responder of each client of every loaded plugin, in order to notify callers which sent a request and are waiting for a response
      //        required for stopping the threadpool workers, which are bloking on the client responder
      static void stop();

      // Release loaded plugins with no live contexts
      static void shutdown();

      static constexpr size_t min_chunk_bytesize = 5 * 1024 * 1024;
      static constexpr size_t default_chunk_bytesize = 8 * 1024 * 1024;

 private:
      void * create_client(const Params & params, bool write);

 private:
      std::shared_ptr<BackendContext> _context;

      // Handle to s3 client
      void * _s3_client;
};

}; //namespace runai::llm::streamer::common::s3
