# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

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
        "//device",
        "//device/owned",
        "//streamer/impl/device_io/device_writer",
        "//streamer/impl/batch",
        "//streamer/impl/config/config",
        "//streamer/impl/write/write_pools:write_backend_pools",
        "//streamer/impl/write/write_workload",
        "//utils/logging",
        "//utils/threadpool",
    ],
)

runai_cc_test(
    name = "object_storage_write_worker_test",
    srcs = ["object_storage_write_worker_test.cc"],
    deps = [
        ":object_storage_write_worker",
        "//common/backend_api/object_storage",
        "//common/device",
        "//streamer/impl/request",
        "//utils/fail_allocation",
        "//utils/random",
    ],
)

runai_cc_test(
    name = "object_storage_write_worker_device_test",
    # dlopens libstreamers3.so, like streamer_s3_test
    tags = ["no_tsan"],
    srcs = ["object_storage_write_worker_device_test.cc"],
    deps = [
        ":object_storage_write_worker",
        "//device/mock",
        "//streamer/impl/request",
        "//streamer/impl/task",
        "//utils/dylib",
        "//utils/random",
        "//s3/s3_mock:libstreamers3.so",
    ],
    linkstatic = False,
    data = ["//s3/s3_mock:libstreamers3.so"],
    linkopts = [
        "-Wl,-rpath,$$ORIGIN/../../../../s3/s3_mock",
    ],
)
