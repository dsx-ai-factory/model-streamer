# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "s3_credentials",
    deps = [
        "//common/backend_api/object_storage",
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "s3_credentials_test",
    srcs = ["s3_credentials_test.cc"],
    deps = [
        ":s3_credentials",
    ]
)
