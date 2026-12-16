# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import inspect
import os
import unittest

import runai_model_streamer
from runai_model_streamer.s3_utils.s3_utils import S3Credentials

_PLUGIN_MODULE = "runai_model_streamer_s3.credentials.credentials"
# The S3 plugin depends only on boto3, so it keeps its own copy of the class. Compare against the copy
# in this checkout when there is one, so an edit to it is tested even if an older plugin is installed.
_PLUGIN_SOURCE = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..",
    "runai_model_streamer_s3", "runai_model_streamer_s3", "credentials", "credentials.py",
)


def _plugin_s3_credentials_class():
    """The plugin's class, or None. Loading the plugin imports boto3, so a core-only environment
    without boto3 also gets None."""
    try:
        if os.path.exists(_PLUGIN_SOURCE):
            spec = importlib.util.spec_from_file_location("_plugin_s3_credentials", _PLUGIN_SOURCE)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.S3Credentials
        return importlib.import_module(_PLUGIN_MODULE).S3Credentials
    except ModuleNotFoundError:
        return None


class TestS3Credentials(unittest.TestCase):
    def test_exported_from_the_package_root(self):
        self.assertIs(runai_model_streamer.S3Credentials, S3Credentials)
        self.assertIn("S3Credentials", runai_model_streamer.__all__)

    def test_core_and_plugin_classes_stay_interchangeable(self):
        """The public signatures take the core class, and the plugin reads the attributes by name, so the
        two classes must accept the same arguments and carry the same attributes."""
        plugin_class = _plugin_s3_credentials_class()
        if plugin_class is None:
            self.skipTest("runai_model_streamer_s3 or boto3 is not available")

        core_params = inspect.signature(S3Credentials.__init__).parameters
        plugin_params = inspect.signature(plugin_class.__init__).parameters
        self.assertEqual(
            [(name, p.kind, p.default) for name, p in core_params.items()],
            [(name, p.kind, p.default) for name, p in plugin_params.items()],
        )

        values = {name: f"value-{name}" for name in core_params if name != "self"}
        core = S3Credentials(**values)
        plugin = plugin_class(**values)
        self.assertEqual(vars(core), vars(plugin))
        self.assertEqual(vars(S3Credentials()), vars(plugin_class()))


if __name__ == "__main__":
    unittest.main()
