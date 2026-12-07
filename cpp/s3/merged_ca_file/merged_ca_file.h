/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <mutex>
#include <string>
#include <vector>

#include "utils/fd/fd.h"

namespace runai::llm::streamer::impl::s3
{

// Debian/Ubuntu, RHEL/Fedora, openSUSE, OpenELEC, RHEL/CentOS 7+, Alpine: the files the AWS CRT checks.
const std::vector<std::string> & system_ca_bundles();

// The system certificates and a CA file as one file. curl takes a single CA file, so a CA file with
// only private certificates takes the place of the system bundle, and public endpoints are trusted
// only where the certificate directory of curl holds the system certificates.
struct MergedCaFile
{
    explicit MergedCaFile(const std::vector<std::string> & system_bundles = system_ca_bundles());

    // The path of a file with the first system bundle that exists followed by ca_file, made again
    // when either of them changes. ca_file itself when there is no system bundle or the two cannot
    // be merged.
    std::string path(const std::string & ca_file);

 private:
    const std::vector<std::string> _system_bundles;

    std::mutex _mutex;
    std::string _sources;
    std::string _path;
    // Kept open: clients created before a change still name these files through /proc.
    std::vector<utils::Fd> _files;
};

}; // namespace runai::llm::streamer::impl::s3
