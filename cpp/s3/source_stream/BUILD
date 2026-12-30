# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "source_stream",
    deps = [
        "@aws",
        "//common/backend_api/object_storage",
    ],
)

runai_cc_test(
    name = "source_stream_test",
    srcs = ["source_stream_test.cc"],
    deps = [
        ":source_stream",
        "//common/backend_api/object_storage",
    ],
)
