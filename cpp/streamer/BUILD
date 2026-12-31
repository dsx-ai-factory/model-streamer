# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_portable_so", "runai_cc_test", "runai_cc_auto_library")

runai_portable_so(
    name = "libstreamer.so",
    srcs = ["streamer.cc"],
    deps = ["//streamer/impl", "//streamer/api", "//common/device", "//common/submission", "//common/s3_wrapper", "//posix_io/alignment"],
    ldscript = ":streamer.ldscript",
    linkopts = ["-lpthread", "-Wl,-rpath,$$ORIGIN"],
    # So //streamer/api:c_api_so_test can link the shipped artifact - the only way to exercise
    # streamer.ldscript, which applies to this target alone. Granted to that package only: linking
    # the streamer anywhere else would put a second copy of it in the same process.
    visibility = ["//streamer/api:__pkg__"],
)

runai_cc_auto_library(
    name = "streamer",
    deps = ["//streamer/impl", "//streamer/api", "//common/device", "//common/submission", "//common/s3_wrapper", "//posix_io/alignment"],
)

runai_cc_test(
    name = "streamer_test",
    srcs = ["streamer_test.cc"],
    deps = [":streamer",
            "//utils/random",
            "//utils/temp/file",
            "//utils/temp/env",
            "//utils/fd",
            "//utils/logging",
            "//utils/thread",
    ],
    linkstatic=False,
)

runai_cc_test(
    name = "streamer_s3_test",
    # Excluded from --config=tsan: this test dlopens libstreamers3.so, and the sanitized
    # binary does not resolve the $ORIGIN in its RUNPATH, so the plugin is not found.
    tags = ["no_tsan"],
    srcs = ["streamer_s3_test.cc"],
    deps = [":streamer",
            "//common/backend_api/object_storage",
           "//utils/random",
            "//utils/temp/env",
            "//utils/temp/file",
            "//utils/dylib",
            "//utils/logging",
            "//utils/fdlimit",
            "//s3/s3_mock:libstreamers3.so",
    ],
    linkstatic=False,
    data = [
        "//s3/s3_mock:libstreamers3.so",
        "//s3/s3_mock:libstreamergcs.so",
    ],
    linkopts = [
        "-Wl,-rpath,$$ORIGIN/../s3/s3_mock",
    ],
)

runai_cc_test(
    name = "streamer_write_test",
    # dlopens libstreamers3.so, like streamer_s3_test
    tags = ["no_tsan"],
    srcs = ["streamer_write_test.cc"],
    deps = [":streamer",
            "//common/exception",
            "//common/response_code",
            "//common/s3_credentials",
            "//common/s3_wrapper",
            "//utils/fail_allocation",
            "//utils/random",
            "//utils/temp/env",
            "//utils/dylib",
            "//s3/s3_mock:libstreamers3.so",
    ],
    linkstatic=False,
    data = [
        "//s3/s3_mock:libstreamers3.so",
        "//s3/s3_mock:libstreamergcs.so",
    ],
    linkopts = [
        "-Wl,-rpath,$$ORIGIN/../s3/s3_mock",
    ],
)

exports_files(["streamer.ldscript"])
