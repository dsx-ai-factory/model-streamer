# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "response",
    deps = [
        "//common/response_code",
        "//common/backend_api/object_storage",
    ]
)

runai_cc_test(
    name = "response_test",
    srcs = ["response_test.cc"],
    deps = [
        ":response",
    ]
)
