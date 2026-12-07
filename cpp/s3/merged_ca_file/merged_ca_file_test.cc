/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/merged_ca_file/merged_ca_file.h"

#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "utils/fd/fd.h"
#include "utils/temp/file/file.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

const std::vector<std::string> NoSystemBundles;

std::vector<uint8_t> bytes(const std::string & text)
{
    return std::vector<uint8_t>(text.begin(), text.end());
}

std::string read(const std::string & path)
{
    const auto data = utils::Fd::read(path);
    return std::string(data.begin(), data.end());
}

} // namespace

TEST(MergedCaFile, SystemBundleThenCaFile)
{
    utils::temp::Dir dir;
    utils::temp::File system_bundle(dir.path, "system.pem", bytes("SYSTEM"));
    utils::temp::File ca_file(dir.path, "ca.pem", bytes("CA\n"));

    // the first system bundle that exists
    MergedCaFile merged({dir.path + "/missing.pem", system_bundle.path, ca_file.path});
    const auto path = merged.path(ca_file.path);

    EXPECT_NE(path, ca_file.path);
    EXPECT_EQ(read(path), "SYSTEM\nCA\n");
    EXPECT_EQ(merged.path(ca_file.path), path);
}

TEST(MergedCaFile, CaFileWithoutSystemBundle)
{
    utils::temp::Dir dir;
    utils::temp::File ca_file(dir.path, "ca.pem", bytes("CA\n"));

    EXPECT_EQ(MergedCaFile(NoSystemBundles).path(ca_file.path), ca_file.path);
    EXPECT_EQ(MergedCaFile({dir.path + "/missing.pem"}).path(ca_file.path), ca_file.path);

    // the CA file is the system bundle
    EXPECT_EQ(MergedCaFile({ca_file.path}).path(ca_file.path), ca_file.path);
}

TEST(MergedCaFile, MergedAgainWhenAFileChanges)
{
    utils::temp::Dir dir;
    utils::temp::File system_bundle(dir.path, "system.pem", bytes("SYSTEM\n"));
    utils::temp::File ca_file(dir.path, "ca.pem", bytes("CA\n"));

    MergedCaFile merged({system_bundle.path});
    const auto before = merged.path(ca_file.path);
    EXPECT_EQ(read(before), "SYSTEM\nCA\n");

    std::ofstream(ca_file.path, std::ios::trunc) << "ROTATED CA\n";
    const auto after = merged.path(ca_file.path);
    EXPECT_NE(after, before);
    EXPECT_EQ(read(after), "SYSTEM\nROTATED CA\n");

    std::ofstream(system_bundle.path, std::ios::trunc) << "ROTATED SYSTEM\n";
    EXPECT_EQ(read(merged.path(ca_file.path)), "ROTATED SYSTEM\nROTATED CA\n");

    // a client created before the changes still reads its file
    EXPECT_EQ(read(before), "SYSTEM\nCA\n");
}

TEST(MergedCaFile, CaFileWhenMergeFails)
{
    utils::temp::Dir dir;
    utils::temp::File ca_file(dir.path, "ca.pem", bytes("CA\n"));

    // a directory exists, and cannot be read
    EXPECT_EQ(MergedCaFile({dir.path}).path(ca_file.path), ca_file.path);
}

}; // namespace runai::llm::streamer::impl::s3
