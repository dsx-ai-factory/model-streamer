# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "credential_endpoint",
    deps = [
        "@aws",
        "//utils/env",
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "credential_endpoint_test",
    srcs = ["credential_endpoint_test.cc"],
    deps = [
        ":credential_endpoint",
        "//s3/s3_init",
        "//utils/temp/file",
        "//utils/temp/env",
    ],
)
