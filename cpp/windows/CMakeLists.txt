# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.15)
project(streamer LANGUAGES CXX)

add_library(streamer SHARED streamer.cc
    ../common/exception/exception.cc
    ../common/response_code/response_code.cc
    ../common/s3_credentials/s3_credentials.cc
    ../posix_io/strategy/strategy.cc
    ../streamer/impl/strategy_resolver/strategy_resolver.cc
    ../streamer/impl/submissions/submissions_mgr.cc
    ../utils/logging/logging.cc)
target_compile_features(streamer PRIVATE cxx_std_17)
target_compile_definitions(streamer PRIVATE RUNAI_FILE_STREAMER_BUILD_DLL WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_include_directories(streamer PRIVATE .. ../streamer/api)

set(package ../../py/runai_model_streamer)
# Stage a wheel source tree without relying on Git symlinks on Windows.
install(FILES "$<TARGET_FILE:streamer>" DESTINATION runai_model_streamer/libstreamer/lib)
install(DIRECTORY ${package}/runai_model_streamer DESTINATION . FILES_MATCHING PATTERN "*.py"
    PATTERN "__pycache__" EXCLUDE)
install(FILES ../../LICENSE ${package}/NOTICE ${package}/setup.py ${package}/pyproject.toml DESTINATION .)
