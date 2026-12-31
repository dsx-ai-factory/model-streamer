/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/config/config/config.h"

#include <gtest/gtest.h>

#include <unistd.h>

#include "common/exception/exception.h"
#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/s3_wrapper/s3_wrapper.h"

#include "utils/random/random.h"
#include "utils/temp/env/env.h"

namespace runai::llm::streamer::impl
{

// Every variable Config reads is cleared before each test, so a test states only what it SETS and the
// defaults are the defaults. Guarding per test was how Default and Chunk_Size came to assert the
// concurrency defaults with nothing cleared: `--test_env` or running the binary directly then failed
// them against correct code. (A plain `bazel test` scrubs the environment, so it did not.)
//
// By PREFIX rather than by a list of names. A list has to be extended whenever Config learns a
// variable, and it was missed twice - most recently for the two register-buffers variables. The
// sweep also clears variables this fixture does not read, which costs nothing: it only builds Config.
class Creation : public ::testing::Test
{
 protected:
    static constexpr std::string_view Prefix = "RUNAI_STREAMER_";

    void SetUp() override
    {
        // Collected first, then unset: unsetenv rewrites environ, so unsetting during the walk would
        // skip entries.
        std::vector<std::string> names;

        for (char ** entry = ::environ; *entry != nullptr; ++entry)
        {
            const std::string assignment(*entry);
            const auto separator = assignment.find('=');

            if (separator != std::string::npos && assignment.compare(0, Prefix.size(), Prefix) == 0)
            {
                names.push_back(assignment.substr(0, separator));
            }
        }

        for (const auto & name : names)
        {
            _cleared.push_back(std::make_unique<utils::temp::UnsetEnv>(name));
        }
    }

    void TearDown() override
    {
        _cleared.clear();
    }

 private:
    std::vector<std::unique_ptr<utils::temp::UnsetEnv>> _cleared;
};

TEST_F(Creation, Default)
{
    Config config;
    EXPECT_EQ(config.concurrency, 16UL);
    EXPECT_EQ(config.s3_concurrency, 8UL);
    EXPECT_EQ(config.s3_block_bytesize, 8 * 1024 * 1024);
    EXPECT_EQ(config.fs_sync_read_block_bytesize, 2 * 1024 * 1024);
    EXPECT_EQ(config.object_storage_retry_timeout, std::chrono::seconds(0));
}

TEST_F(Creation, ObjectStorageRetryTimeout)
{
    const auto expected = utils::random::number<unsigned long>(1, 3600);
    utils::temp::Env timeout("RUNAI_STREAMER_S3_TIMEOUT", expected);

    Config config;
    EXPECT_EQ(config.object_storage_retry_timeout, std::chrono::seconds(expected));
}

// THE ASSIGNER SIZES AN ARRAY FROM THIS NUMBER, so an uncapped one overflows that arithmetic
// before any allocation could refuse it - the ceiling wraps to zero and the writes land on an
// empty vector. The cap is lower than the concurrencies because a reader costs an io engine and a
// pinned slab as well as a thread.
TEST_F(Creation, WorkersPerMountAboveTheLimitIsCapped)
{
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 4294967295UL);
    EXPECT_EQ(Config::fs_workers_per_mount(), Config::max_fs_workers_per_mount);
    EXPECT_LT(Config::max_fs_workers_per_mount, Config::max_concurrency)
        << "a reader costs more than a thread, so its cap must be the lower one";

    const Config config;
    EXPECT_EQ(config.fs_workers_per_mount_node, Config::max_fs_workers_per_mount)
        << "the configuration log must not name a count larger than a mount is given";
}

// Capping does not floor, and a mount with no readers is a pool with no threads.
TEST_F(Creation, WorkersPerMountIsAtLeastOne)
{
    {
        utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 0UL);
        EXPECT_EQ(Config::fs_workers_per_mount(), 1u);

        const Config config;
        EXPECT_EQ(config.fs_workers_per_mount_node, 1u)
            << "zero reads as one at both ends, so the configuration reports what is used";
    }
    {
        utils::temp::UnsetEnv readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"));
        EXPECT_GE(Config::fs_workers_per_mount(), 1u);
    }
}

// NODE WIDE. The readers of one mount queue against the same device, so the setting is what the
// node asks for and each process takes its share - the same arithmetic the queue depth uses. Left
// per process, the real count would multiply with the tensor parallelism.
TEST_F(Creation, WorkersPerMountAreSharedBetweenTheProcessesOnTheNode)
{
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    for (const unsigned processes : { 1u, 2u, 4u, 8u })
    {
        utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"),
                               static_cast<unsigned long>(processes));

        // times the processes, the node reads with the same 8 however it is split
        EXPECT_EQ(Config::fs_workers_per_mount(), 8u / processes);
    }
}

// The floor still wins, and the node then reads with MORE than was asked for - which is logged.
TEST_F(Creation, MoreProcessesThanReadersStillLeavesOneEach)
{
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 2UL);
    utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 8UL);

    EXPECT_EQ(Config::fs_workers_per_mount(), 1u);
}

// A REMAINDER IS DROPPED, which the tests above cannot show because every pair in them divides. Each
// process takes the whole part, so the node reads the mount with less than was asked for. Rounding
// the division up instead would give twelve over eight two each, and the node twenty-four.
TEST_F(Creation, WorkersPerMountDropsARemainder)
{
    {
        utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 12UL);
        utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 8UL);

        // one each over eight processes, so the node reads with 8 and not the 12 asked for
        EXPECT_EQ(Config::fs_workers_per_mount(), 1u);
    }
    {
        utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 9UL);
        utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 4UL);

        // two each over four processes, so the node reads with 8 and not the 9 asked for
        EXPECT_EQ(Config::fs_workers_per_mount(), 2u);
    }
}

// THE DIVISION HAPPENS LATE, after a Config exists. Python writes the process group size while it
// streams, so a number resolved when the streamer was built would skip the division and hand every
// process the whole node's readers. What a Config holds is the node-wide figure, undivided.
TEST_F(Creation, WorkersPerMountDividesByAGroupSizeWrittenAfterTheConfig)
{
    utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 8UL);

    unsigned node_wide = 0;
    {
        utils::temp::UnsetEnv group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"));
        const Config config;
        node_wide = config.fs_workers_per_mount_node;
    }
    EXPECT_EQ(node_wide, 8u) << "a Config holds what the node was asked for";

    utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 8UL);
    EXPECT_EQ(Config::fs_workers_per_mount(), 1u)
        << "8 readers over 8 processes is one each, divided after the Config was built";
}

// The default is untouched by the division: two per process, whatever the parallelism.
TEST_F(Creation, TheDefaultIsTwoPerProcessAtEveryGroupSize)
{
    utils::temp::UnsetEnv readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"));

    const Config config;
    EXPECT_EQ(config.fs_workers_per_mount_node, 0u) << "unset uses the per-process default";

    for (const unsigned processes : { 1u, 2u, 4u, 8u })
    {
        utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"),
                               static_cast<unsigned long>(processes));
        EXPECT_EQ(Config::fs_workers_per_mount(), Config::default_fs_workers_per_process);
        EXPECT_EQ(Config::fs_workers_per_mount(), 2u);
    }
}

// Explicit settings are node-wide and override the per-process default: "1" gives one reader per
// process, and "2" over 8 processes divides down to one each (unlike unset, which stays two each).
TEST_F(Creation, ExplicitWorkersPerMountOverridesTheUnsetDefault)
{
    {
        utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 1UL);
        const Config config;
        EXPECT_EQ(config.fs_workers_per_mount_node, 1u);
        for (const unsigned processes : { 1u, 8u })
        {
            utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"),
                                   static_cast<unsigned long>(processes));
            EXPECT_EQ(Config::fs_workers_per_mount(), 1u);
        }
    }
    {
        utils::temp::Env readers(std::string("RUNAI_STREAMER_FS_WORKERS_PER_MOUNT"), 2UL);
        utils::temp::Env group(std::string("RUNAI_STREAMER_PROCESS_GROUP_SIZE"), 8UL);
        EXPECT_EQ(Config::fs_workers_per_mount(), 1u);
    }
}

TEST_F(Creation, Concurrency)
{
    const auto expected = utils::random::number<int>(1, 1000);
    utils::temp::Env size_("RUNAI_STREAMER_CONCURRENCY", expected);

    Config config;
    EXPECT_EQ(config.concurrency, expected);
    EXPECT_EQ(config.s3_concurrency, expected);
    EXPECT_EQ(config.s3_block_bytesize, 8 * 1024 * 1024);
    EXPECT_EQ(config.fs_sync_read_block_bytesize, 2 * 1024 * 1024);
}

TEST_F(Creation, Chunk_Size)
{
    const size_t min_ = common::s3::S3ClientWrapper::min_chunk_bytesize;
    for (size_t expected : { 1UL, utils::random::number<size_t>(1UL, min_ - 1UL), utils::random::number<size_t>(min_, 10UL * min_)})
    {
        utils::temp::Env size_("RUNAI_STREAMER_CHUNK_BYTESIZE", expected);
        Config config;

        EXPECT_EQ(config.concurrency, 16UL);
        EXPECT_EQ(config.s3_concurrency, 8UL);
        EXPECT_EQ(config.s3_block_bytesize, std::max(expected, min_));
        EXPECT_EQ(config.fs_sync_read_block_bytesize, std::max(expected, Config::min_fs_sync_read_block_bytesize));
    }
}

TEST_F(Creation, Zero_Chunk_Size)
{
    utils::temp::Env size_("RUNAI_STREAMER_CHUNK_BYTESIZE", 0);
    EXPECT_THROW(Config(), std::exception);
}

TEST_F(Creation, Zero_Concurrency)
{
    utils::temp::Env size_("RUNAI_STREAMER_CONCURRENCY", 0);
    EXPECT_THROW(Config(), std::exception);
}

// The queue depth is PARSED, not read as a number, so a per-type value survives into Config.
TEST_F(Creation, Queue_Depth_Is_Parsed)
{
    {
        utils::temp::Env depth(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), std::string("512,nfs=64"));

        const Config config;

        EXPECT_EQ(config.fs_async_queue_depth.default_value(), 512u);
        EXPECT_EQ(config.fs_async_queue_depth.for_type("nfs4"), 64u);
        EXPECT_EQ(config.fs_async_queue_depth.for_type("ext4"), 512u);
    }

    const Config config;

    EXPECT_EQ(config.fs_async_queue_depth.default_value(), Config::default_fs_async_queue_depth);
    EXPECT_TRUE(config.fs_async_queue_depth.entries().empty());
}

// A malformed value fails where every other malformed variable fails - building the Config, which
// runai_file_streamer_start turns into InvalidParameterError. Silently falling back would leave the typo undetected.
TEST_F(Creation, Malformed_Queue_Depth_Is_Rejected)
{
    for (const auto * bad : { "nfs=64", "abc", "0", "512,nfs=0", "512,nfs=64,nfs=32", "-1" })
    {
        utils::temp::Env depth(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), std::string(bad));

        EXPECT_THROW(Config(), common::Exception) << "accepted: '" << bad << "'";
    }
}

// Both file system readers take the queue depth, so a host that resolves the synchronous reader is
// configured by the same variable. The per-type entries are for the mounts, so the pool takes the
// leading default.
TEST_F(Creation, Queue_Depth_Serves_Both_File_System_Readers)
{
    utils::temp::Env depth(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), std::string("256,nfs=64"));

    const Config config;

    EXPECT_EQ(config.concurrency, 256u);
    EXPECT_EQ(config.fs_async_queue_depth.for_type("nfs4"), 64u);
    EXPECT_EQ(config.fs_async_queue_depth.for_type("ext4"), 256u);
}

// The legacy variable still configures the file system when the specific one is unset - otherwise an
// existing setting would stop working on upgrade, silently.
TEST_F(Creation, Concurrency_Serves_The_File_System_When_Queue_Depth_Is_Unset)
{
    utils::temp::Env legacy(std::string("RUNAI_STREAMER_CONCURRENCY"), 32UL);

    const Config config;

    EXPECT_EQ(config.concurrency, 32u);
    EXPECT_EQ(config.fs_async_queue_depth.default_value(), 32u);
    EXPECT_TRUE(config.fs_async_queue_depth.entries().empty());
}

TEST_F(Creation, Queue_Depth_Wins_Over_Concurrency)
{
    utils::temp::Env legacy(std::string("RUNAI_STREAMER_CONCURRENCY"), 32UL);
    utils::temp::Env depth(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), std::string("256"));

    const Config config;

    EXPECT_EQ(config.concurrency, 256u);
    EXPECT_EQ(config.fs_async_queue_depth.default_value(), 256u);
}

// Unset is not "set to the default": with nothing set the two readers differ, because a read costs a
// thread in one and a queue slot in the other.
TEST_F(Creation, The_Two_Readers_Default_Apart)
{
    const Config config;

    EXPECT_EQ(config.concurrency, Config::default_concurrency);
    EXPECT_EQ(config.fs_async_queue_depth.default_value(), Config::default_fs_async_queue_depth);
}

// Object storage takes the specific variable, and nothing about the file system moves with it.
TEST_F(Creation, Obj_Concurrency_Serves_Object_Storage_Only)
{
    utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 24UL);

    const Config config;

    EXPECT_EQ(config.s3_concurrency, 24u);
    EXPECT_EQ(config.concurrency, Config::default_concurrency);
    EXPECT_EQ(config.fs_async_queue_depth.default_value(), Config::default_fs_async_queue_depth);
}

TEST_F(Creation, Obj_Concurrency_Wins_Over_Concurrency)
{
    utils::temp::Env legacy(std::string("RUNAI_STREAMER_CONCURRENCY"), 4UL);
    utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 24UL);

    const Config config;

    EXPECT_EQ(config.s3_concurrency, 24u);
    EXPECT_EQ(config.concurrency, 4u) << "the legacy variable still serves the file system";
}

TEST_F(Creation, Zero_Obj_Concurrency)
{
    utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 0UL);
    EXPECT_THROW(Config(), std::exception);
}

// A negative value is already rejected when the variable is parsed. A large positive one is not, and
// each unit costs a thread - and a client with its own connections for object storage. Capped rather
// than refused, so the load still runs.
TEST_F(Creation, Concurrency_Is_Capped)
{
    utils::temp::Env fs(std::string("RUNAI_STREAMER_FS_QUEUE_DEPTH"), std::string("100000"));
    utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 100000UL);

    const Config config;

    EXPECT_EQ(config.concurrency, Config::max_concurrency);
    EXPECT_EQ(config.s3_concurrency, Config::max_concurrency);

    EXPECT_EQ(config.fs_async_queue_depth.default_value(), 100000u)
        << "the cap is on worker counts, not on the queue depth, which costs a slot rather than a thread";
}

// The cap has to be applied to the parsed 64-bit value, not to the narrowed one. A cast alone wraps:
// 4294967301 becomes 5, and 4294967296 becomes 0, which the zero assertion then reads as a deliberate
// zero and rejects. Both are silently wrong rather than merely too large.
TEST_F(Creation, Concurrency_Above_The_Word_Size_Does_Not_Wrap)
{
    {
        utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 4294967301UL);
        EXPECT_EQ(Config().s3_concurrency, Config::max_concurrency) << "must not narrow to 5";
    }

    {
        utils::temp::Env obj(std::string("RUNAI_STREAMER_OBJ_CONCURRENCY"), 4294967296UL);
        EXPECT_EQ(Config().s3_concurrency, Config::max_concurrency) << "must not narrow to 0 and throw";
    }

    {
        utils::temp::Env legacy(std::string("RUNAI_STREAMER_CONCURRENCY"), 4294967301UL);

        const Config config;
        EXPECT_EQ(config.concurrency, Config::max_concurrency);
        EXPECT_EQ(config.s3_concurrency, Config::max_concurrency);
    }
}

// The cap must not move a value that is already below it.
TEST_F(Creation, The_Cap_Leaves_A_Normal_Value_Alone)
{
    utils::temp::Env legacy(std::string("RUNAI_STREAMER_CONCURRENCY"), 32UL);

    const Config config;

    EXPECT_EQ(config.concurrency, 32u);
    EXPECT_EQ(config.s3_concurrency, 32u);
}

// A plain number is a complete value: it applies to every mount.
TEST_F(Creation, A_Plain_Number_Applies_Everywhere)
{
    const Config config(16, 8, 5 * 1024 * 1024, 2 * 1024 * 1024, false, 8 * 1024 * 1024, FsQueueDepth(64));

    EXPECT_EQ(config.fs_async_queue_depth.default_value(), 64u);
    EXPECT_EQ(config.fs_async_queue_depth.for_type("nfs"), 64u);
}


// NFS is denied by default because registration costs there rather than paying. Prefix matched, so
// nfs4 is covered without naming it.
TEST_F(Creation, Register_Buffers_Denies_Nfs_By_Default)
{
    const Config config;

    EXPECT_TRUE(config.registers_buffers("ext4"));
    EXPECT_TRUE(config.registers_buffers("virtiofs"));
    EXPECT_TRUE(config.registers_buffers("xfs"));

    EXPECT_FALSE(config.registers_buffers("nfs"));
    EXPECT_FALSE(config.registers_buffers("nfs4")) << "a prefix must cover the versioned name";
}

// The NFS descriptor count is clamped rather than rejected.
TEST_F(Creation, Direct_Fds_Are_Clamped)
{
    {
        const Config config;
        EXPECT_EQ(config.fs_direct_fds, Config::default_fs_direct_fds);
    }
    {
        const utils::temp::Env fds("RUNAI_STREAMER_FS_DIRECT_FDS", 16UL);
        const Config config;
        EXPECT_EQ(config.fs_direct_fds, 16u);
    }
    {
        const utils::temp::Env fds("RUNAI_STREAMER_FS_DIRECT_FDS", 0UL);
        const Config config;
        EXPECT_EQ(config.fs_direct_fds, 1u) << "zero still reads through the one descriptor";
    }
    {
        const utils::temp::Env fds("RUNAI_STREAMER_FS_DIRECT_FDS", 100000UL);
        const Config config;
        EXPECT_EQ(config.fs_direct_fds, static_cast<unsigned>(Config::max_fs_direct_fds));
    }
}

// We have measured three file systems and a site may have a fourth, so the list is not a constant.
TEST_F(Creation, Register_Buffers_Deny_List_Is_Configurable)
{
    {
        const utils::temp::Env env("RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS", "nfs,virtiofs");
        const Config config;

        EXPECT_FALSE(config.registers_buffers("virtiofs"));
        EXPECT_FALSE(config.registers_buffers("nfs4"));
        EXPECT_TRUE(config.registers_buffers("ext4"));
    }

    {
        // Empty means register everywhere - the way to turn the denial off without naming a type.
        const utils::temp::Env env("RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS", "");
        const Config config;

        EXPECT_TRUE(config.registers_buffers("nfs4"));
    }
}

// The master switch turns it off for every mount, whatever the deny list says. It exists so the feature
// can be measured against itself on one host, and so an operator can disable it without naming types.
TEST_F(Creation, Register_Buffers_Can_Be_Switched_Off_Entirely)
{
    {
        const Config config;
        EXPECT_TRUE(config.registers_buffers("ext4")) << "on by default";
    }

    {
        const utils::temp::Env env("RUNAI_STREAMER_FS_REGISTER_BUFFERS", "0");
        const Config config;

        EXPECT_FALSE(config.registers_buffers("ext4"));
        EXPECT_FALSE(config.registers_buffers("virtiofs"));
        EXPECT_FALSE(config.registers_buffers("nfs4"));
    }

    {
        // The switch wins over an empty deny list, which would otherwise allow everything.
        const utils::temp::Env off("RUNAI_STREAMER_FS_REGISTER_BUFFERS", "0");
        const utils::temp::Env allow("RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS", "");
        const Config config;

        EXPECT_FALSE(config.registers_buffers("ext4"));
    }
}

// RUNAI_STREAMER_FS_DIRECT_ASYNC is a kill switch: on unless set to a false value.
TEST_F(Creation, Direct_Async_Is_On_Unless_Switched_Off)
{
    {
        const Config config;
        EXPECT_TRUE(config.fs_direct_async) << "on by default";
    }

    {
        const utils::temp::Env env("RUNAI_STREAMER_FS_DIRECT_ASYNC", "0");
        const Config config;
        EXPECT_FALSE(config.fs_direct_async);
    }
}

// An unknown type registers. We deny what we have measured to be worse, not what we have not seen.
TEST_F(Creation, An_Unknown_File_System_Registers)
{
    const Config config;

    EXPECT_TRUE(config.registers_buffers("lustre"));
    EXPECT_TRUE(config.registers_buffers(""));
}

}; // namespace runai::llm::streamer::impl
