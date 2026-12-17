# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_portable_so", "runai_cc_test")

runai_portable_so(
    name = "libstreamers3.so",
    srcs = ["s3.h",
            "s3.cc",
    ],
    deps = [
        "//common/exception",
        "//common/range",
        "//common/client_mgr",
        "//utils/semver",
        "//s3/client",
        "//s3/s3_init",
    ],
    ldscript = ":s3.ldscript",
)

runai_cc_test(
    name = "backend_test",
    srcs = ["backend_test.cc", "s3.cc", "s3.h"],
    deps = [
        "//common/exception",
        "//common/range",
        "//common/client_mgr",
        "//utils/semver",
        "//utils/temp/env",
        "//s3/client",
        "//s3/s3_init",
    ],
)
