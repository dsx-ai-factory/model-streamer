# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "device",
    deps = [
        "//common/response_code",
        "//utils/logging",
    ],
    visibility = ["//visibility:public"],
)

runai_cc_test(
    name = "device_affinity_test",
    srcs = ["device_affinity_test.cc"],
    deps = [
        ":device",
        "//device/mock",
    ],
)
