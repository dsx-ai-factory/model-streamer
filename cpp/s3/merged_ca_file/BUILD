# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "merged_ca_file",
    deps = [
        "//utils/fd",
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "merged_ca_file_test",
    srcs = ["merged_ca_file_test.cc"],
    deps = [
        ":merged_ca_file",
        "//utils/fd",
        "//utils/temp/file",
    ],
)
