# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-FileCopyrightText: Copyright (c) 2026 Christian Heimes
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from setuptools import setup, find_packages
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel


VERSION = os.getenv("PACKAGE_VERSION", "0.0.0")
LIB = "libstreamerazure.so"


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
    lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), LIB)
    if os.path.islink(lib_path):
        target_path = os.path.realpath(lib_path)
        if not os.path.exists(target_path):
            raise FileNotFoundError(
                f"{target_path} (target of the symlink) not found. Aborting build."
            )
    else:
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"{lib_path} not found. Aborting build.")


# Only a wheel build needs the native library; reading metadata (the editable
# install in `make install_dev_dep`) must work before it is built, and an
# editable install must not copy the library through data_files either.
BUILDING_WHEEL = "bdist_wheel" in sys.argv
if BUILDING_WHEEL:
    assert_lib_exists()
setup(
    name="runai-model-streamer-azure",
    version=VERSION,
    # attribution: ships NOTICE (third-party notices, kept current by the Renovate pipeline)
    # SOURCE_OFFER.txt: where the corresponding source of the LGPL components is (a copy of the repository's)
    license_files=("LICENSE", "NOTICE", "SOURCE_OFFER.txt"),
    packages=find_packages(),
    install_requires=["azure-storage-blob", "azure-identity"],
    data_files=[("/runai_model_streamer/libstreamer/lib/", [LIB])] if BUILDING_WHEEL else [],
    cmdclass={"bdist_wheel": bdist_wheel},
)
