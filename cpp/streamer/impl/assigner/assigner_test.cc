/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>
#include <string>
#include <map>
#include <set>
#include "streamer/impl/assigner/assigner.h"
#include "streamer/impl/config/config/config.h"
#include "common/exception/exception.h"
#include "common/response_code/response_code.h"
#include "utils/random/random.h"
#include "utils/logging/logging.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl {

struct AssignerTest : public ::testing::Test
{
 protected:
    void SetUp() override
    {
        config = std::make_shared<Config>();
        config->concurrency = utils::random::number(1, 20);
        config->s3_concurrency = utils::random::number(1, 20);
    }

    // A file whose ranges tile [offset, offset + sum(sizes)) and are packed consecutively from dst -
    // the layout the previous single-destination API implied. Coalesces to exactly one transfer.
    static FileRanges contiguous_file(const std::string & path, size_t offset, const std::vector<size_t> & sizes, char * dst)
    {
        FileRanges file;
        file.path = path;
        file.ranges.reserve(sizes.size());

        size_t o = offset;
        char * d = dst;
        for (const auto size : sizes)
        {
            file.ranges.push_back(ReadRange{ o, size, d });
            o += size;
            d += size;
        }
        return file;
    }

    static FileRanges file_with(const std::string & path, const std::vector<ReadRange> & ranges)
    {
        FileRanges file;
        file.path = path;
        file.ranges = ranges;
        return file;
    }

    // The Assigner never dereferences a destination - it only does pointer arithmetic and comparison -
    // so tests that care only about layout can use a fabricated base.
    static char * fake_base()
    {
        return reinterpret_cast<char *>(static_cast<uintptr_t>(utils::random::number(1, 1000)) * 4096);
    }

    std::shared_ptr<Config> config;
};

TEST_F(AssignerTest, Empty_Inputs)
{
    const std::vector<FileRanges> request;

    // Empty input should not throw, just produce no transfers
    EXPECT_NO_THROW(Assigner(request, config));

    const Assigner assigner(request, config);
    EXPECT_TRUE(assigner.transfers().empty());
    EXPECT_EQ(assigner.num_workloads(), 0);
}

TEST_F(AssignerTest, File_Without_Ranges)
{
    // A file carrying no ranges is legal: it owes no responses and contributes no transfer
    std::vector<FileRanges> request(1);
    request[0].path = utils::random::string();

    const Assigner assigner(request, config);
    EXPECT_TRUE(assigner.transfers().empty());
}

// ---------------------------------------------------------------------------------------------
// Grouping by pool - a submission's filesystem files can be served by two pools (S6b)
// ---------------------------------------------------------------------------------------------

// Every byte assigned exactly once, whatever the grouping. The internal asserts check this too, but
// they only fire in the Assigner's own terms - this checks it from outside, per workload.
static size_t bytes_in_workload(const Assigner & assigner, unsigned workload_index)
{
    size_t total = 0;
    for (const auto & transfer : assigner.transfers())
    {
        for (const auto & task : transfer.tasks)
        {
            if (task.workload_index == workload_index)
            {
                total += task.size;
            }
        }
    }
    return total;
}

// The default is what every caller but the streamer passes, and it must divide exactly as before -
// otherwise the existing tests around it stop meaning anything.
TEST_F(AssignerTest, No_Async_Files_Divides_As_Before)
{
    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, { 4 << 20, 4 << 20 }, base));

    const Assigner with_default(request, config);
    const Assigner with_empty(request, config, {});

    EXPECT_EQ(with_default.num_workloads(), with_empty.num_workloads());
    for (unsigned i = 0; i < with_default.num_workloads(); ++i)
    {
        EXPECT_LT(with_default.group_of_workload(i), 0);
    }
}

// By default an async mount has two readers per process, so its files need two workloads.
TEST_F(AssignerTest, Async_Files_Get_The_Default_Readers_Workloads)
{
    config->concurrency = 16;
    utils::temp::UnsetEnv readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"));

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(64, 4 << 20), base));   // 256 MiB

    const Assigner assigner(request, config, { 0 });

    EXPECT_EQ(assigner.num_workloads(), Config::default_fs_workers_per_process)
        << "one workload per default reader";
    EXPECT_EQ(assigner.group_of_workload(0), 0);
}

// SEVERAL READERS ON ONE MOUNT NEED SEVERAL WORKLOADS. The pools build this many threads for the
// mount; cutting its work into one piece leaves the rest with nothing to pull.
TEST_F(AssignerTest, Async_Files_Split_Across_The_Mounts_Readers)
{
    config->concurrency = 16;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(64, 4 << 20), base));   // 256 MiB

    const Assigner assigner(request, config, { 0 });

    EXPECT_EQ(assigner.num_workloads(), 4u) << "four readers, four workloads";
    for (unsigned i = 0; i < assigner.num_workloads(); ++i)
    {
        EXPECT_EQ(assigner.group_of_workload(i), 0) << "every workload belongs to the one mount";
    }
}

// Pins that the test above is the SETTING and not the byte count: the same request with one reader
// is still one workload, so a split that ignored the setting would fail here.
TEST_F(AssignerTest, One_Reader_Still_Gets_One_Workload)
{
    config->concurrency = 16;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(64, 4 << 20), base));

    const Assigner assigner(request, config, { 0 });

    EXPECT_EQ(assigner.num_workloads(), 1u);
}

// THE ASYNC GROUP IS CUT BY THE ASYNC CHUNK, which is what its readers read at. The synchronous
// block is a different setting - it also sizes an object storage chunk - so cutting by it would tie
// a mount's reader count to a number that has nothing to do with the mount.
TEST_F(AssignerTest, Async_Workloads_Ignore_The_Synchronous_Block)
{
    config->concurrency = 16;
    config->fs_async_chunk_bytesize = 8 << 20;
    config->fs_sync_read_block_bytesize = 16 << 20;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(16, 4 << 20), base));   // 64 MiB

    const Assigner assigner(request, config, { 0 });

    EXPECT_EQ(assigner.num_workloads(), 8u) << "eight chunks of work, eight readers, eight workloads";
}

// A READER NEEDS A WHOLE CHUNK. Below that the group is cut into as many workloads as it holds
// chunks, and the readers left over have nothing to read.
TEST_F(AssignerTest, A_Group_Smaller_Than_Its_Readers_Gets_One_Workload_Per_Chunk)
{
    config->concurrency = 16;
    config->fs_async_chunk_bytesize = 8 << 20;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(8, 4 << 20), base));    // 32 MiB

    const Assigner assigner(request, config, { 0 });

    EXPECT_EQ(assigner.num_workloads(), 4u) << "32 MiB holds four chunks, so four of the eight readers";
}

// The synchronous group keeps the synchronous block. Pins that the change above reached the async
// branch only - cutting every group by the async chunk would give this one eight workloads.
TEST_F(AssignerTest, The_Synchronous_Group_Is_Cut_By_Its_Own_Block)
{
    config->concurrency = 16;
    config->fs_async_chunk_bytesize = 8 << 20;
    config->fs_sync_read_block_bytesize = 16 << 20;

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, std::vector<size_t>(16, 4 << 20), base));   // 64 MiB

    const Assigner assigner(request, config, {});

    EXPECT_EQ(assigner.num_workloads(), 4u) << "64 MiB over a 16 MiB block is four workloads";
}

// THE CEILING TERM, which nothing else pins. _worker_assignments is sized for the most workloads
// a submission can need and then shrunk; with readers per mount that ceiling has to count them.
//
// A FULL SYNCHRONOUS GROUP AND TWO ASYNC ONES, deliberately: the tests above leave the synchronous
// group empty, so its _num_workers term alone covers the async workloads however the ceiling is
// written, and a ceiling that forgot the readers would still pass. Here 16 + 4 + 4 = 24 workloads
// need a ceiling that counts 4 per mount; one that counts 1 sizes for 19 and writes past the end.
TEST_F(AssignerTest, The_Ceiling_Counts_Every_Mounts_Readers)
{
    config->concurrency = 16;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/sync", 0, std::vector<size_t>(64, 4 << 20), base));
    request.push_back(contiguous_file("/a", 1, std::vector<size_t>(64, 4 << 20), base + (1 << 30)));
    request.push_back(contiguous_file("/b", 2, std::vector<size_t>(64, 4 << 20), base + (2UL << 30)));

    // File 0 synchronous, files 1 and 2 on two different async mounts.
    const Assigner assigner(request, config, { -1, 0, 1 });

    unsigned async_workloads = 0;
    for (unsigned i = 0; i < assigner.num_workloads(); ++i)
    {
        if (assigner.group_of_workload(i) >= 0)
        {
            ++async_workloads;
        }
    }
    EXPECT_EQ(async_workloads, 8u) << "two mounts with four readers each";
    EXPECT_GT(assigner.num_workloads(), 19u) << "the synchronous group must also be spread";
}

// The two groups are divided separately, and their workload indices must not collide - the dispatcher
// routes by index, so a collision would send a file to the wrong pool.
TEST_F(AssignerTest, Mixed_Submission_Splits_Into_Two_Groups)
{
    config->concurrency = 4;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/sync", 0, std::vector<size_t>(8, 4 << 20), base));            // file 0
    request.push_back(contiguous_file("/async", 0, std::vector<size_t>(8, 4 << 20), base + (1 << 30)));  // file 1

    const Assigner assigner(request, config, { -1, 0 });

    ASSERT_GT(assigner.num_workloads(), 1u);

    unsigned sync_workloads = 0;
    unsigned async_workloads = 0;
    for (unsigned i = 0; i < assigner.num_workloads(); ++i)
    {
        ((assigner.group_of_workload(i) >= 0) ? async_workloads : sync_workloads) += 1;
    }

    EXPECT_EQ(async_workloads, 1u) << "the async pool has one worker";
    EXPECT_GT(sync_workloads, 1u) << "the synchronous group should still spread";

    // Every task of a workload must belong to the group that workload was assigned to - a task of the
    // wrong file in an async workload would be read by the wrong pool.
    for (const auto & transfer : assigner.transfers())
    {
        for (const auto & task : transfer.tasks)
        {
            EXPECT_EQ((assigner.group_of_workload(task.workload_index) >= 0), transfer.file_index == 1)
                << "file " << transfer.file_index << " landed in the wrong group";
        }
    }

    // And nothing was lost between the groups.
    size_t total = 0;
    for (unsigned i = 0; i < assigner.num_workloads(); ++i)
    {
        total += bytes_in_workload(assigner, i);
    }
    EXPECT_EQ(total, static_cast<size_t>(16) * (4 << 20));
}

// The reason groups are per mount rather than one for all async files: a workload goes to exactly one
// engine, so two mounts sharing a workload would defeat the isolation the split exists for.
TEST_F(AssignerTest, Each_Mount_Gets_Its_Own_Workload)
{
    config->concurrency = 8;
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);

    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/mnt/a/f", 0, std::vector<size_t>(4, 4 << 20), base));
    request.push_back(contiguous_file("/mnt/b/f", 0, std::vector<size_t>(4, 4 << 20), base + (1 << 30)));

    const Assigner assigner(request, config, { 0, 1 });   // two distinct mounts

    EXPECT_EQ(assigner.num_async_groups(), 2u);

    // Every workload belongs to exactly one group, and each group has exactly one workload.
    std::map<int, unsigned> workloads_per_group;
    for (unsigned i = 0; i < assigner.num_workloads(); ++i)
    {
        workloads_per_group[assigner.group_of_workload(i)] += 1;
    }
    EXPECT_EQ(workloads_per_group[0], 1u);
    EXPECT_EQ(workloads_per_group[1], 1u);

    // And no workload holds tasks from two mounts - the assertion that actually matters.
    std::map<unsigned, std::set<unsigned>> files_per_workload;
    for (const auto & transfer : assigner.transfers())
    {
        for (const auto & task : transfer.tasks)
        {
            files_per_workload[task.workload_index].insert(transfer.file_index);
        }
    }
    for (const auto & [workload, files] : files_per_workload)
    {
        EXPECT_EQ(files.size(), 1u) << "workload " << workload << " mixes mounts";
    }
}

// Several files on the SAME mount share one workload - the group is per mount, not per file.
TEST_F(AssignerTest, Files_Sharing_A_Mount_Share_A_Workload)
{
    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/mnt/a/one", 0, { 4 << 20 }, base));
    request.push_back(contiguous_file("/mnt/a/two", 0, { 4 << 20 }, base + (1 << 30)));
    request.push_back(contiguous_file("/mnt/a/three", 0, { 4 << 20 }, base + (2 << 30)));

    const Assigner assigner(request, config, { 0, 0, 0 });

    EXPECT_EQ(assigner.num_async_groups(), 1u);

    std::set<unsigned> async_workloads;
    for (const auto & transfer : assigner.transfers())
    {
        for (const auto & task : transfer.tasks)
        {
            if (assigner.group_of_workload(task.workload_index) >= 0)
            {
                async_workloads.insert(task.workload_index);
            }
        }
    }
    EXPECT_EQ(async_workloads.size(), 1u) << "one mount, one engine, one workload";
}

// A file's original index is what response attribution uses, so grouping must not renumber files.
TEST_F(AssignerTest, Grouping_Preserves_File_Indices)
{
    char * const base = fake_base();
    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, { 1 << 20 }, base));
    request.push_back(contiguous_file("/b", 0, { 1 << 20 }, base + (1 << 30)));
    request.push_back(contiguous_file("/c", 0, { 1 << 20 }, base + (2 << 30)));

    const Assigner assigner(request, config, { -1, 0, -1 });

    std::set<unsigned> file_indices;
    for (const auto & transfer : assigner.transfers())
    {
        file_indices.insert(transfer.file_index);
    }
    EXPECT_EQ(file_indices, (std::set<unsigned>{ 0, 1, 2 }));
}

// ---------------------------------------------------------------------------------------------
// Coalescing - runs before any work is divided between workers
// ---------------------------------------------------------------------------------------------

TEST_F(AssignerTest, Coalesce_Adjacent_Ranges)
{
    char * const base = fake_base();
    const std::vector<size_t> sizes = { 100, 200, 300, 400 };

    std::vector<FileRanges> request;
    request.push_back(contiguous_file(utils::random::string(), 4096, sizes, base));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 1);

    const auto & transfer = assigner.transfers()[0];
    EXPECT_EQ(transfer.file_index, 0);
    EXPECT_EQ(transfer.offset, 4096);
    EXPECT_EQ(transfer.size, 1000);
    EXPECT_EQ(transfer.destination, base);
    EXPECT_EQ(transfer.first_range_index, 0);
    EXPECT_EQ(transfer.range_sizes, sizes);
}

TEST_F(AssignerTest, Coalesce_Broken_By_File_Gap)
{
    char * const base = fake_base();

    // adjacent in the destination, but a hole in the file
    std::vector<FileRanges> request;
    request.push_back(file_with(utils::random::string(), {
        ReadRange{ 0,    100, base },
        ReadRange{ 500,  100, base + 100 },   // file gap: 100 != 500
    }));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 2);
    EXPECT_EQ(assigner.transfers()[0].first_range_index, 0);
    EXPECT_EQ(assigner.transfers()[0].offset, 0);
    EXPECT_EQ(assigner.transfers()[1].first_range_index, 1);
    EXPECT_EQ(assigner.transfers()[1].offset, 500);
    EXPECT_EQ(assigner.transfers()[1].destination, base + 100);
}

TEST_F(AssignerTest, Coalesce_Broken_By_Destination_Gap)
{
    char * const base = fake_base();

    // adjacent in the file, but a hole in the destination - one read cannot fill two buffers
    std::vector<FileRanges> request;
    request.push_back(file_with(utils::random::string(), {
        ReadRange{ 0,   100, base },
        ReadRange{ 100, 100, base + 4096 },   // destination gap
    }));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 2);
    EXPECT_EQ(assigner.transfers()[0].destination, base);
    EXPECT_EQ(assigner.transfers()[1].destination, base + 4096);
    EXPECT_EQ(assigner.transfers()[1].first_range_index, 1);
}

TEST_F(AssignerTest, Coalesce_Never_Spans_Files)
{
    char * const base = fake_base();

    // two files whose ranges would look adjacent if the file boundary were ignored
    std::vector<FileRanges> request;
    request.push_back(contiguous_file(utils::random::string(), 0, { 100 }, base));
    request.push_back(contiguous_file(utils::random::string(), 100, { 100 }, base + 100));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 2);
    EXPECT_EQ(assigner.transfers()[0].file_index, 0);
    EXPECT_EQ(assigner.transfers()[1].file_index, 1);
    EXPECT_EQ(assigner.transfers()[1].first_range_index, 0);
}

TEST_F(AssignerTest, Coalesce_Unordered_Ranges_Are_Not_Merged)
{
    char * const base = fake_base();

    // the same two ranges as Coalesce_Adjacent_Ranges, listed back to front. Coalescing works on the
    // order given, so nothing merges - the DEBUG log records the lost coalescing.
    std::vector<FileRanges> request;
    request.push_back(file_with(utils::random::string(), {
        ReadRange{ 100, 100, base + 100 },
        ReadRange{ 0,   100, base },
    }));

    const Assigner assigner(request, config);

    EXPECT_EQ(assigner.transfers().size(), 2);
}

TEST_F(AssignerTest, Coalesce_With_Single_Worker)
{
    // Coalescing must not depend on the worker count: it happens before any assignment, so a
    // single-worker streamer still reads a coalesced group with one read rather than one per range.
    config->concurrency = 1;
    config->s3_concurrency = 1;

    char * const base = fake_base();
    const std::vector<size_t> sizes = { 10, 20, 30, 40, 50 };

    std::vector<FileRanges> request;
    request.push_back(contiguous_file(utils::random::string(), 0, sizes, base));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 1);
    EXPECT_EQ(assigner.transfers()[0].range_sizes.size(), sizes.size());

    // one worker, so the transfer is never split
    ASSERT_EQ(assigner.transfers()[0].tasks.size(), 1);
    EXPECT_EQ(assigner.transfers()[0].tasks[0].size, 150);
    EXPECT_EQ(assigner.num_workloads(), 1);
}

TEST_F(AssignerTest, Transfer_Split_Across_Workers)
{
    // A transfer larger than a worker's target is split; the slices must tile it exactly, with the
    // offset and destination advancing together so each slice stays contiguous.
    config->concurrency = 8;

    char * const base = fake_base();
    const size_t size = config->fs_sync_read_block_bytesize * 64;

    std::vector<FileRanges> request;
    request.push_back(contiguous_file(utils::random::string(), 0, { size }, base));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 1);
    const auto & transfer = assigner.transfers()[0];
    EXPECT_GT(transfer.tasks.size(), 1);

    size_t expected_offset = 0;
    std::set<unsigned> worker_indices;
    for (const auto & task : transfer.tasks)
    {
        EXPECT_EQ(task.offset_in_file, expected_offset);
        EXPECT_EQ(task.destination, base + expected_offset);
        EXPECT_EQ(worker_indices.count(task.workload_index), 0);
        worker_indices.insert(task.workload_index);
        expected_offset += task.size;
    }
    EXPECT_EQ(expected_offset, size);
}

TEST_F(AssignerTest, First_Range_Index_Of_Later_Transfer)
{
    // The response carries the index within the FILE, so a transfer that does not start at range 0 must
    // report where it begins - otherwise every response after the first hole is misattributed.
    char * const base = fake_base();

    std::vector<FileRanges> request;
    request.push_back(file_with(utils::random::string(), {
        ReadRange{ 0,    10, base },
        ReadRange{ 10,   10, base + 10 },
        ReadRange{ 1000, 10, base + 20 },   // hole in the file: starts a new transfer
        ReadRange{ 1010, 10, base + 30 },
    }));

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), 2);
    EXPECT_EQ(assigner.transfers()[0].first_range_index, 0);
    EXPECT_EQ(assigner.transfers()[0].range_sizes.size(), 2);
    EXPECT_EQ(assigner.transfers()[1].first_range_index, 2);
    EXPECT_EQ(assigner.transfers()[1].range_sizes.size(), 2);
}

// ---------------------------------------------------------------------------------------------
// Assignment
// ---------------------------------------------------------------------------------------------

TEST_F(AssignerTest, Valid_Inputs)
{
    for (bool is_object_storage : {true, false})
    {
        const size_t num_files = utils::random::number(1, 10);

        std::vector<FileRanges> request;
        std::vector<size_t> sizes;
        std::vector<size_t> offsets;

        char * dst = fake_base();
        size_t total_size = 0;
        for (size_t i = 0; i < num_files; ++i)
        {
            const size_t file_size = utils::random::number<size_t>(100000, 100000000);
            const size_t offset = utils::random::number<size_t>(0, 100);

            request.push_back(contiguous_file((is_object_storage ? "s3://bucket/" : "") + utils::random::string(),
                                              offset, { file_size }, dst));
            sizes.push_back(file_size);
            offsets.push_back(offset);
            dst += file_size;
            total_size += file_size;
        }

        EXPECT_NO_THROW(Assigner(request, config));
        const Assigner assigner(request, config);

        // one range per file, so one transfer per file
        ASSERT_EQ(assigner.transfers().size(), num_files);

        std::set<unsigned> worker_indices;
        for (size_t i = 0; i < num_files; ++i)
        {
            const auto & transfer = assigner.transfers()[i];
            EXPECT_EQ(transfer.file_index, i);
            EXPECT_EQ(transfer.offset, offsets[i]);
            EXPECT_EQ(transfer.tasks[0].offset_in_file, offsets[i]);

            size_t total = 0;
            std::set<unsigned> file_worker_indices;
            for (const auto & task : transfer.tasks)
            {
                EXPECT_EQ(file_worker_indices.count(task.workload_index), 0);
                file_worker_indices.insert(task.workload_index);
                worker_indices.insert(task.workload_index);
                total += task.size;
            }
            EXPECT_EQ(total, sizes[i]);
        }

        // check that the number of assignment is the same as the number of workers
        EXPECT_EQ(assigner.get_num_workers(), (is_object_storage ? config->s3_concurrency : config->concurrency));

        const auto concurrency = is_object_storage ? config->s3_concurrency : config->concurrency;
        const auto block_bytesize = is_object_storage ? config->s3_block_bytesize : config->fs_sync_read_block_bytesize;
        const size_t expected_workers = std::max(std::min(total_size / block_bytesize, static_cast<size_t>(concurrency)), 1UL);
        ASSERT_EQ(worker_indices.size(), static_cast<unsigned>(expected_workers));
        ASSERT_EQ(assigner.num_workloads(), static_cast<unsigned>(expected_workers));
    }
}

TEST_F(AssignerTest, Overflow_Check)
{
    char * const base = fake_base();

    std::vector<FileRanges> request;
    request.push_back(file_with("file1", { ReadRange{ 0, std::numeric_limits<size_t>::max(), base } }));
    request.push_back(file_with("file2", { ReadRange{ 0, std::numeric_limits<size_t>::max(), base } }));

    EXPECT_THROW(Assigner(request, config), runai::llm::streamer::common::Exception);
}

TEST_F(AssignerTest, Zero_Size_Ranges)
{
    const size_t num_files = utils::random::number(1, 50);

    std::vector<FileRanges> request;
    std::vector<size_t> sizes;
    std::vector<size_t> offsets;

    char * dst = fake_base();
    size_t total_size = 0;
    for (size_t i = 0; i < num_files; ++i)
    {
        const size_t size = utils::random::boolean() ? 0 : utils::random::number<size_t>(1, 1000);
        const size_t offset = utils::random::number<size_t>(0, 100);

        request.push_back(contiguous_file(utils::random::string(), offset, { size }, dst));
        sizes.push_back(size);
        offsets.push_back(offset);
        dst += size;
        total_size += size;
    }

    const Assigner assigner(request, config);

    // every range yields a transfer, zero sized or not - each still owes exactly one response
    ASSERT_EQ(assigner.transfers().size(), num_files);

    std::set<unsigned> worker_indices;
    for (size_t i = 0; i < num_files; ++i)
    {
        const auto & transfer = assigner.transfers()[i];
        EXPECT_EQ(transfer.offset, offsets[i]);
        EXPECT_EQ(transfer.size, sizes[i]);

        // a zero sized transfer still gets exactly one task, so its range is still answered
        if (sizes[i] == 0)
        {
            ASSERT_EQ(transfer.tasks.size(), 1);
            EXPECT_EQ(transfer.tasks[0].size, 0);
            EXPECT_EQ(transfer.tasks[0].offset_in_file, offsets[i]);
        }

        size_t total = 0;
        for (const auto & task : transfer.tasks)
        {
            worker_indices.insert(task.workload_index);
            total += task.size;
        }
        EXPECT_EQ(total, sizes[i]);
    }

    EXPECT_EQ(assigner.get_num_workers(), config->concurrency);

    const size_t expected_workers = std::max(std::min(total_size / config->fs_sync_read_block_bytesize, static_cast<size_t>(config->concurrency)), 1UL);
    ASSERT_EQ(worker_indices.size(), static_cast<unsigned>(expected_workers));
    ASSERT_EQ(assigner.num_workloads(), static_cast<unsigned>(expected_workers));
}

TEST_F(AssignerTest, Only_Zero_Size_Ranges)
{
    const size_t num_files = utils::random::number(1, 10);

    std::vector<FileRanges> request;
    std::vector<size_t> offsets;

    char * const base = fake_base();
    for (size_t i = 0; i < num_files; ++i)
    {
        const size_t offset = utils::random::number<size_t>(0, 100);
        request.push_back(contiguous_file(utils::random::string(), offset, { 0 }, base));
        offsets.push_back(offset);
    }

    const Assigner assigner(request, config);

    ASSERT_EQ(assigner.transfers().size(), num_files);

    std::set<unsigned> worker_indices;
    for (size_t i = 0; i < num_files; ++i)
    {
        const auto & transfer = assigner.transfers()[i];
        ASSERT_EQ(transfer.tasks.size(), 1);
        EXPECT_EQ(transfer.tasks[0].size, 0);
        EXPECT_EQ(transfer.tasks[0].offset_in_file, offsets[i]);
        worker_indices.insert(transfer.tasks[0].workload_index);
    }

    EXPECT_EQ(assigner.get_num_workers(), config->concurrency);

    // no bytes to read, so everything lands on a single worker
    ASSERT_EQ(worker_indices.size(), 1);
    ASSERT_EQ(assigner.num_workloads(), 1);
}

// ---------------------------------------------------------------------------------------------
// Balance
// ---------------------------------------------------------------------------------------------

namespace {

std::vector<size_t> bytes_per_workload(const Assigner & assigner)
{
    std::vector<size_t> shares(assigner.num_workloads(), 0);
    for (const auto & transfer : assigner.transfers())
    {
        for (const auto & task : transfer.tasks)
        {
            shares.at(task.workload_index) += task.size;
        }
    }
    return shares;
}

} // namespace

// NO WORKLOAD CARRIES MORE THAN ONE BLOCK OVER ANY OTHER, whatever the block count, the worker count
// or the partial block at the end - and the partial block goes to the last workload.
TEST_F(AssignerTest, Shares_Differ_By_At_Most_One_Block)
{
    struct Case { size_t blocks; size_t tail_divisor; unsigned workers; };
    const std::vector<Case> cases = {
        { 31, 0, 16 },    // blocks fewer than twice the workers
        { 5, 0, 16 },     // blocks fewer than workers
        { 5, 3, 16 },     // fewer than workers, with a tail
        { 16, 0, 16 },    // blocks equal to workers
        { 16, 2, 16 },    // equal, with a tail
        { 100, 2, 16 },   // many blocks, with a tail
        { 47, 5, 7 },
        { 1, 0, 1 },
    };

    for (bool is_object_storage : {false, true})
    {
        for (const auto & c : cases)
        {
            if (is_object_storage)
            {
                config->s3_concurrency = c.workers;
            }
            else
            {
                config->concurrency = c.workers;
            }
            const size_t block = is_object_storage ? config->s3_block_bytesize : config->fs_sync_read_block_bytesize;
            const size_t tail = c.tail_divisor == 0 ? 0 : block / c.tail_divisor;
            const size_t total = c.blocks * block + tail;

            std::vector<FileRanges> request;
            request.push_back(contiguous_file(is_object_storage ? "s3://bucket/a" : "/a", 0, { total }, fake_base()));

            const Assigner assigner(request, config);
            const auto shares = bytes_per_workload(assigner);

            SCOPED_TRACE(::testing::Message() << (is_object_storage ? "object storage" : "filesystem")
                         << " blocks " << c.blocks << " tail " << tail << " workers " << c.workers);

            ASSERT_EQ(shares.size(), std::min<size_t>(c.blocks, c.workers));

            const auto [min, max] = std::minmax_element(shares.begin(), shares.end());
            EXPECT_LE(*max - *min, block);

            size_t sum = 0;
            for (const auto share : shares)
            {
                sum += share;
            }
            EXPECT_EQ(sum, total);
            EXPECT_EQ(shares.back() % block, tail);
        }
    }
}

// A single 62 MiB read over 16 workers and 2 MiB blocks: fifteen workloads read two blocks and the
// last reads one.
TEST_F(AssignerTest, Small_Read_Is_Spread_Evenly)
{
    config->concurrency = 16;
    config->fs_sync_read_block_bytesize = 2 << 20;
    const size_t block = config->fs_sync_read_block_bytesize;

    std::vector<FileRanges> request;
    request.push_back(contiguous_file("/a", 0, { 31 * block }, fake_base()));

    const Assigner assigner(request, config);
    const auto shares = bytes_per_workload(assigner);

    ASSERT_EQ(shares.size(), 16u);
    for (size_t i = 0; i < 15; ++i)
    {
        EXPECT_EQ(shares[i], 2 * block) << "workload " << i;
    }
    EXPECT_EQ(shares[15], block);
}

}  // namespace runai::llm::streamer::impl
