# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-FileCopyrightText: Copyright (c) 2026 Christian Heimes
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from setuptools import setup, find_packages
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel


VERSION = os.getenv("PACKAGE_VERSION", "0.0.0")
LIB = "libstreamer/lib/libstreamer.so"


class bdist_wheel(_bdist_wheel):
    """Force platform-specific wheel without Python ABI"""

    def finalize_options(self):
        super().finalize_options()
        # create platform-specific wheel (platlib)
        self.root_is_pure = False

    def get_tag(self):
        _, _, plat = super().get_tag()
        # wheel tag, e.g. py3-none-linux_x86_64
        return "py3", "none", plat


def assert_lib_exists():
    lib_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "runai_model_streamer", LIB
    )
    if os.path.islink(lib_path):
        target_path = os.path.realpath(lib_path)
        if not os.path.exists(target_path):
            raise FileNotFoundError(
                f"{target_path} (target of the symlink) not found. Aborting build."
            )
    else:
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"{lib_path} not found. Aborting build.")


if "bdist_wheel" in sys.argv:
    assert_lib_exists()
setup(
    name="runai-model-streamer",
    version=VERSION,
    # attribution: ships NOTICE (third-party notices, kept current by the Renovate pipeline)
    # SOURCE_OFFER.txt: where the corresponding source of the LGPL components is (a copy of the repository's)
    license_files=("LICENSE", "NOTICE", "SOURCE_OFFER.txt"),
    packages=find_packages(),
    package_data={"runai_model_streamer": [LIB]},
    install_requires=["torch>=2.0.0, <3.0.0", "humanize", "numpy"],
    extras_require={
        "s3": [f"runai_model_streamer_s3=={VERSION}"],
        "gcs": [f"runai_model_streamer_gcs=={VERSION}"],
        "azure": [f"runai_model_streamer_azure=={VERSION}"],
        # What the Python unit tests need beyond the runtime requirements.
        # `make install_dev_dep` installs this extra; it is the one place
        # these test dependencies are declared.
        "test": ["numpy==1.24.4", "safetensors==0.5.3", "humanize==4.9.0"],
    },
    cmdclass={"bdist_wheel": bdist_wheel},
)
