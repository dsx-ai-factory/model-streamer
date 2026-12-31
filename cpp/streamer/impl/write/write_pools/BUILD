# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "write_backend_pools",
    deps = [
        "//utils/logging",
        "//utils/semaphore",
        "//utils/threadpool",
        "//streamer/impl/write/write_request",
        "//streamer/impl/write/write_workload",
    ],
)

runai_cc_test(
    name = "write_backend_pools_test",
    srcs = ["write_backend_pools_test.cc"],
    deps = [
        ":write_backend_pools",
        "//utils/fail_allocation",
    ],
)
