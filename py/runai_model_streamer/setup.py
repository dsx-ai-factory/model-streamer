# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-FileCopyrightText: Copyright (c) 2026 Christian Heimes
# SPDX-License-Identifier: Apache-2.0

import os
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


def read_requirements(name="requirements.txt"):
    """The requirements of this package, one per line (comments and blank lines are ignored)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)) as f:
        lines = (line.split("#")[0].strip() for line in f)
        return [line for line in lines if line]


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


assert_lib_exists()
setup(
    name="runai-model-streamer",
    version=VERSION,
    # attribution: ships NOTICE (third-party notices, kept current by the Renovate pipeline)
    license_files=("LICENSE", "NOTICE"),
    packages=find_packages(),
    package_data={"runai_model_streamer": [LIB]},
    install_requires=read_requirements(),
    extras_require={
        "s3": [f"runai_model_streamer_s3=={VERSION}"],
        "gcs": [f"runai_model_streamer_gcs=={VERSION}"],
        "azure": [f"runai_model_streamer_azure=={VERSION}"],
    },
    cmdclass={"bdist_wheel": bdist_wheel},
)
