# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "fallback_http_client",
    deps = [
        "@aws",
    ],
)

runai_cc_test(
    name = "fallback_http_client_test",
    srcs = ["fallback_http_client_test.cc"],
    deps = [
        ":fallback_http_client",
        "//s3/s3_init",
    ],
)
