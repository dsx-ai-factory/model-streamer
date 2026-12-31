# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

# For tests only: a binary that links it has its global operator new replaced.
runai_cc_auto_library(
    name = "fail_allocation",
    testonly = True,
)

runai_cc_test(
    name = "fail_allocation_test",
    srcs = ["fail_allocation_test.cc"],
    deps = [
        ":fail_allocation",
    ],
)
