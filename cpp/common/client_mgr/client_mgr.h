/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <set>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <type_traits>

#include "common/exception/exception.h"
#include "common/backend_api/object_storage/object_storage.h"
#include "common/backend_api/object_storage/utils.h"
#include "utils/logging/logging.h"
#include "utils/scope_guard/scope_guard.h"

namespace runai::llm::streamer::common
{

template <typename T, const char *ClientType> struct ClientMgr;

class IClient
{
public:
    // write_client: a client that uploads. Its manager lends it for uploads only.
    explicit IClient(bool write_client = false) : _write_client(write_client) {}
    virtual ~IClient() = default;

    backend_api::ObjectManagerHandle_t manager() const { return _manager; }
    bool write_client() const { return _write_client; }

    virtual bool verify_credentials(const common::backend_api::ObjectClientConfig_t& config) const = 0;

 private:
    template <typename T, const char *ClientType> friend struct ClientMgr;
    backend_api::ObjectManagerHandle_t _manager = nullptr;
    const bool _write_client;
};

// Owns the clients borrowed by one streamer.

template <typename T, const char *ClientType>
struct ClientMgr
{
    static_assert(std::is_base_of<IClient, T>::value, 
                  "Template parameter T must be a class derived from IClient.");

    ClientMgr() = default;
    ~ClientMgr() = default;
    ClientMgr(const ClientMgr &) = delete;

    ClientMgr<T, ClientType> & operator=(const ClientMgr<T, ClientType> &) = delete;

    T* pop(const common::backend_api::ObjectClientConfig_t & config);

    // A client built for uploads, T(config, true). pop never returns one.
    T* pop_write(const common::backend_api::ObjectClientConfig_t & config);

    void push(T* client);

    static ResponseCode destroy(ClientMgr* manager);

    void clear();

    void stop();

    unsigned size();
    unsigned unused();

 private:
    mutable std::mutex _mutex;
    bool _stopped = false;
    unsigned _creating_clients = 0;

    template <typename Factory>
    T* borrow(const common::backend_api::ObjectClientConfig_t & config, std::set<T*> & unused, Factory create);

    unsigned idle() const { return _unused_clients.size() + _unused_write_clients.size(); }

    std::set<T*> _unused_clients;
    std::set<T*> _unused_write_clients;
    std::map<T*, std::unique_ptr<T>> _clients;
};

template <typename T, const char* ClientType>
unsigned ClientMgr<T, ClientType>::size()
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return _clients.size();
}

template <typename T, const char* ClientType>
unsigned ClientMgr<T, ClientType>::unused()
{
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    return idle();
}

template <typename T, const char* ClientType>
T* ClientMgr<T, ClientType>::pop(const common::backend_api::ObjectClientConfig_t & config)
{
    return borrow(config, _unused_clients, [&config]() { return std::make_unique<T>(config); });
}

template <typename T, const char* ClientType>
T* ClientMgr<T, ClientType>::pop_write(const common::backend_api::ObjectClientConfig_t & config)
{
    return borrow(config, _unused_write_clients, [&config]()
    {
        auto client = std::make_unique<T>(config, true);
        ASSERT(client->write_client()) << ClientType << " client made for uploads does not say that it is one";
        return client;
    });
}

template <typename T, const char* ClientType>
template <typename Factory>
T* ClientMgr<T, ClientType>::borrow(const common::backend_api::ObjectClientConfig_t & config, std::set<T*> & unused, Factory create)
{
    std::optional<utils::ScopeGuard> creation_finished;
    {
        const auto guard = std::unique_lock<std::mutex>(_mutex);

        if (_stopped)
        {
            throw Exception(ResponseCode::FinishedError);
        }

        while (!unused.empty())
        {
            auto ptr = *unused.begin();
            unused.erase(unused.begin());

            bool verified = false;
            try
            {
                verified = ptr->verify_credentials(config);
            }
            catch (...)
            {
                // an invalid configuration says nothing about this client: keep it idle
                unused.insert(ptr);
                throw;
            }

            if (verified)
            {
                LOG(DEBUG) << "Reusing " << ClientType << " client";
                return ptr;
            }

            _clients.erase(ptr);
        }
        creation_finished.emplace([this]()
        {
            const auto guard = std::unique_lock<std::mutex>(_mutex);
            --_creating_clients;
        });
        ++_creating_clients;
    }

    LOG(DEBUG) << "Creating client for endpoint " << backend_api::endpoint_url_for_logging(config);
    auto client = create();

    const auto guard = std::unique_lock<std::mutex>(_mutex);
    if (_stopped)
    {
        throw Exception(ResponseCode::FinishedError);
    }
    auto ptr = client.get();
    ptr->_manager = this;
    _clients[ptr] = std::move(client);
    return ptr;
}

template <typename T, const char* ClientType>
void ClientMgr<T, ClientType>::push(T* client)
{
    LOG(DEBUG) << "Releasing " << ClientType << " client";
    const auto guard = std::unique_lock<std::mutex>(_mutex);
    ASSERT(client != nullptr && client->manager() == this);
    (client->write_client() ? _unused_write_clients : _unused_clients).insert(client);
}

template <typename T, const char* ClientType>
ResponseCode ClientMgr<T, ClientType>::destroy(ClientMgr* manager)
{
    if (manager == nullptr)
    {
        return ResponseCode::Success;
    }
    {
        const auto guard = std::unique_lock<std::mutex>(manager->_mutex);
        if (manager->_creating_clients != 0 || manager->_clients.size() != manager->idle())
        {
            LOG(ERROR) << "Cannot destroy " << ClientType << " manager with borrowed clients or clients being created";
            return ResponseCode::BusyError;
        }
        manager->_stopped = true;
    }
    delete manager;
    return ResponseCode::Success;
}

template <typename T, const char* ClientType>
void ClientMgr<T, ClientType>::clear()
{
    LOG(DEBUG) << "Releasing all " << ClientType << " clients";

    const auto guard = std::unique_lock<std::mutex>(_mutex);

    unsigned count = idle();

    if (count != _clients.size())
    {
        LOG(ERROR) << "There are used " << ClientType << " clients - number of clients is " << _clients.size() << " while number of unused clients is " << count;
        return;
    }

    _clients.clear();
    _unused_clients.clear();
    _unused_write_clients.clear();
}

template <typename T, const char* ClientType>
void ClientMgr<T, ClientType>::stop()
{
    LOG(DEBUG) << "Stopping all " << ClientType << " clients";

    const auto guard = std::unique_lock<std::mutex>(_mutex);

    _stopped = true;
    for (auto & pair : _clients)
    {
        pair.second->stop();
    }
}

}; //namespace runai::llm::streamer::common
