# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "write_sessions",
    deps = [
        "//common/exception",
        "//common/response",
        "//common/response_code",
        "//common/submission",
        "//streamer/impl/write/write_request",
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "write_sessions_test",
    srcs = ["write_sessions_test.cc"],
    deps = [
        ":write_sessions",
        "//utils/fail_allocation",
    ],
)
