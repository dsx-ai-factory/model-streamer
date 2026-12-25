# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_binary")

runai_cc_binary(
    name = "libstreamers3.so",
    srcs = ["legacy_plugin.cc"],
    deps = ["//common/backend_api/object_storage"],
    linkshared = True,
    testonly = True,
    visibility = ["//visibility:public"],
)
