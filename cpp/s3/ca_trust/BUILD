# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "ca_trust",
    deps = [
        "@aws",
        "//utils/env",
        "//utils/fd",
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "ca_trust_test",
    srcs = ["ca_trust_test.cc"],
    deps = [
        ":ca_trust",
        "//s3/s3_init",
        "//utils/temp/env",
        "//utils/temp/file",
    ],
)
