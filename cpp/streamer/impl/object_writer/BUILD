# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library")

runai_cc_auto_library(
    name = "object_writer",
    hdrs = ["object_writer.h"],
    srcs = ["object_writer.cc"],
    deps = [
        "//common/device",
        "//common/exception",
        "//common/responder",
        "//common/response_code",
        "//common/s3_credentials",
        "//common/s3_wrapper",
        "//common/storage_uri",
        "//common/submission",
        "//device",
        "//streamer/impl/device_io/device_writer",
        "//utils/logging",
    ],
)
