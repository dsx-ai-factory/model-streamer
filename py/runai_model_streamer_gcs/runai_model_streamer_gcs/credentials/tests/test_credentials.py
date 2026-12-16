# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import patch

from runai_model_streamer_gcs.credentials.credentials import (
    get_credentials,
    CredentialType,
    GCSCredentials,
    GCS_CREDENTIAL_TYPE,
    GCS_SA_KEY_PATH,
    RUNAI_STREAMER_GCS_CREDENTIAL_FILE as KEY_FILE,
    RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS as ANON,
)

MODULE = "runai_model_streamer_gcs.credentials.credentials"


class TestGetCredentials(unittest.TestCase):
    def test_credential_type_from_env(self):
        cases = [
            ({}, CredentialType.DEFAULT_CREDENTIALS, None),
            ({ANON: "true"}, CredentialType.ANONYMOUS_CREDENTIALS, None),
            ({ANON: "1"}, CredentialType.ANONYMOUS_CREDENTIALS, None),
            ({ANON: "0"}, CredentialType.DEFAULT_CREDENTIALS, None),
            ({KEY_FILE: "/sa.json"}, CredentialType.SERVICE_ACCOUNT_JSON, "/sa.json"),
            ({ANON: "1", KEY_FILE: "/sa.json"}, CredentialType.ANONYMOUS_CREDENTIALS, None),
        ]
        for env, expected_type, expected_path in cases:
            with self.subTest(env=env):
                clean = {k: v for k, v in os.environ.items() if k not in (ANON, KEY_FILE)}
                with patch.dict(os.environ, {**clean, **env}, clear=True):
                    creds = get_credentials()
                self.assertEqual(creds.credential_type, expected_type)
                self.assertEqual(creds.sa_key_path, expected_path)


class TestGCSCredentials(unittest.TestCase):
    @patch(f"{MODULE}.google.auth")
    def test_gcp_credentials(self, auth):
        auth.load_credentials_from_file.return_value = ("sa", None)
        auth.default.return_value = ("default", None)
        self.assertIs(GCSCredentials(CredentialType.ANONYMOUS_CREDENTIALS).gcp_credentials(),
                      auth.credentials.AnonymousCredentials.return_value)
        self.assertEqual(GCSCredentials(CredentialType.SERVICE_ACCOUNT_JSON, "/sa.json").gcp_credentials(), "sa")
        auth.load_credentials_from_file.assert_called_once_with("/sa.json")
        self.assertEqual(GCSCredentials(CredentialType.DEFAULT_CREDENTIALS).gcp_credentials(), "default")

    def test_serialized_credentials(self):
        self.assertEqual(GCSCredentials(CredentialType.SERVICE_ACCOUNT_JSON, "/sa.json").serialized_credentials(),
                         {GCS_CREDENTIAL_TYPE: "SERVICE_ACCOUNT_JSON", GCS_SA_KEY_PATH: "/sa.json"})
        self.assertEqual(GCSCredentials(CredentialType.DEFAULT_CREDENTIALS).serialized_credentials(),
                         {GCS_CREDENTIAL_TYPE: "DEFAULT_CREDENTIALS", GCS_SA_KEY_PATH: None})

    def test_key_file_requires_service_account_type(self):
        with self.assertRaises(AssertionError):
            GCSCredentials(CredentialType.DEFAULT_CREDENTIALS, "/sa.json")


if __name__ == "__main__":
    unittest.main()
