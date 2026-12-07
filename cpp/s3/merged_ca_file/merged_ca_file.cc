/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/merged_ca_file/merged_ca_file.h"

#include <linux/memfd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <exception>
#include <utility>

#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

// Changes when the file is replaced or written.
std::string stamp(const std::string & path)
{
    struct stat status;
    if (::stat(path.c_str(), &status) != 0)
    {
        return path + ":missing";
    }
    return path + ":" + std::to_string(status.st_ino) + ":" + std::to_string(status.st_size) + ":" +
        std::to_string(status.st_mtim.tv_sec) + "." + std::to_string(status.st_mtim.tv_nsec);
}

} // namespace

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

MergedCaFile::MergedCaFile(const std::vector<std::string> & system_bundles) :
    _system_bundles(system_bundles)
{
}

std::string MergedCaFile::path(const std::string & ca_file)
{
    std::string system_bundle;
    for (const auto & bundle : _system_bundles)
    {
        if (utils::Fd::exists(bundle))
        {
            system_bundle = bundle;
            break;
        }
    }
    if (system_bundle.empty() || system_bundle == ca_file)
    {
        return ca_file;
    }

    const auto sources = stamp(system_bundle) + "|" + stamp(ca_file);

    const std::lock_guard<std::mutex> lock(_mutex);
    if (sources == _sources)
    {
        return _path;
    }

    try
    {
        auto certificates = utils::Fd::read(system_bundle);
        if (!certificates.empty() && certificates.back() != '\n')
        {
            certificates.push_back('\n');
        }
        const auto ca_certificates = utils::Fd::read(ca_file);
        certificates.insert(certificates.end(), ca_certificates.begin(), ca_certificates.end());

        // In memory, so nothing is left on disk when the process is killed, and no writable directory is needed.
        // The system call, because the glibc wrapper would raise the minimal glibc version of the library.
        utils::Fd merged(static_cast<int>(::syscall(SYS_memfd_create, "runai-streamer-ca", MFD_CLOEXEC)));
        PASSERT(merged.fd() != -1) << "memfd_create failed";
        merged.write(certificates);

        const std::string path = "/proc/self/fd/" + std::to_string(merged.fd());
        PASSERT(::access(path.c_str(), R_OK) == 0) << path << " is not readable";

        _files.push_back(std::move(merged));
        _path = path;
        _sources = sources;
        LOG(DEBUG) << "Merged " << system_bundle << " and " << ca_file << " for the credential requests";
        return _path;
    }
    catch (const std::exception & e)
    {
        LOG(WARNING) << "Failed to merge " << system_bundle << " with " << ca_file << ": " << e.what() << "; credential requests get " << ca_file << " alone";
        return ca_file;
    }
}

}; // namespace runai::llm::streamer::impl::s3
