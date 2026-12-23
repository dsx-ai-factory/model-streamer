# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library")

runai_cc_auto_library(
    name = "object_storage_write_worker",
    deps = [
        "//common/backend_api/object_storage",
        "//common/exception",
        "//common/responder",
        "//common/response_code",
        "//common/s3_credentials",
        "//common/s3_wrapper",
        "//common/storage_uri",
        "//streamer/impl/batch",
        "//streamer/impl/config/config",
        "//streamer/impl/write/write_pools:write_backend_pools",
        "//streamer/impl/write/write_workload",
        "//utils/logging",
        "//utils/threadpool",
    ],
)
