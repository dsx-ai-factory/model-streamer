# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-License-Identifier: Apache-2.0

.PHONY: build test clean lint

# Pinned so local runs and CI report the same findings. Bump it on purpose,
# in its own change, and fix whatever the new version flags.
RUFF_VERSION := 0.17.8
RUFF := .ruff-venv/bin/ruff

build:
	make -C runai_model_streamer build
	make -C runai_model_streamer_gcs build
	make -C runai_model_streamer_s3 build
	make -C runai_model_streamer_azure build

test:
	make -C runai_model_streamer test
	make -C runai_model_streamer_gcs test
	make -C runai_model_streamer_s3 test
	make -C runai_model_streamer_azure test

# Line length and function size/complexity for every Python package here
# (rules in ruff.toml). Ruff runs from its own venv at the pinned version, so
# nothing has to be installed first and no other environment is touched.
lint:
	@if [ ! -x "$(RUFF)" ] || ! "$(RUFF)" --version | grep -qx "ruff $(RUFF_VERSION)"; then \
		python3 -m venv .ruff-venv && .ruff-venv/bin/pip install -q "ruff==$(RUFF_VERSION)"; \
	fi
	$(RUFF) check .

clean:
	make -C runai_model_streamer clean
	make -C runai_model_streamer_gcs clean
	make -C runai_model_streamer_s3 clean
	make -C runai_model_streamer_azure clean

install:
	make -C runai_model_streamer install
	make -C runai_model_streamer_gcs install
	make -C runai_model_streamer_s3 install
	make -C runai_model_streamer_azure install
