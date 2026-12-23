# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import patch, sentinel

import runai_model_streamer_azure.credentials.credentials as credentials
from runai_model_streamer_azure.credentials.credentials import AzureCredentials, get_credentials

_AZURE_VARS = (
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_STORAGE_ACCOUNT_NAME",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_SAS_TOKEN",
    "AZURE_STORAGE_ENDPOINT_SUFFIX",
)


class TestAzureCredentials(unittest.TestCase):
    def setUp(self):
        # Start every test from an environment with no Azure settings, so a variable set on
        # the machine running the tests cannot change the result.
        self._saved = {name: os.environ.pop(name) for name in _AZURE_VARS if name in os.environ}
        patcher = patch.object(credentials, "DefaultAzureCredential", return_value=sentinel.default)
        self.default_credential = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        for name in _AZURE_VARS:
            os.environ.pop(name, None)
        os.environ.update(self._saved)

    def test_no_connection_string_or_account_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Azure credentials required"):
            AzureCredentials()

    def test_account_key_without_account_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Azure credentials required"):
            AzureCredentials(account_key="key")

    def test_connection_string_alone_is_enough(self):
        creds = AzureCredentials(connection_string="UseDevelopmentStorage=true")
        self.assertEqual(creds.connection_string, "UseDevelopmentStorage=true")
        self.assertIsNone(creds.account_name)
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_account_name_alone_uses_default_azure_credential(self):
        creds = AzureCredentials(account_name="acct")
        self.assertEqual(creds.account_name, "acct")
        self.assertIs(creds.credential, sentinel.default)
        self.default_credential.assert_called_once_with()

    def test_account_key_skips_default_azure_credential(self):
        creds = AzureCredentials(account_name="acct", account_key="key")
        self.assertEqual(creds.account_key, "key")
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_sas_token_skips_default_azure_credential(self):
        creds = AzureCredentials(account_name="acct", sas_token="sv=token")
        self.assertEqual(creds.sas_token, "sv=token")
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_sas_token_from_the_environment_skips_default_azure_credential(self):
        os.environ["AZURE_STORAGE_SAS_TOKEN"] = "env-sas"
        creds = AzureCredentials(account_name="acct")
        self.assertEqual(creds.sas_token, "env-sas")
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_account_key_from_the_environment_skips_default_azure_credential(self):
        os.environ["AZURE_STORAGE_ACCOUNT_KEY"] = "env-key"
        creds = AzureCredentials(account_name="acct")
        self.assertEqual(creds.account_key, "env-key")
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_explicit_credential_is_kept(self):
        creds = AzureCredentials(account_name="acct", credential=sentinel.explicit)
        self.assertIs(creds.credential, sentinel.explicit)
        self.default_credential.assert_not_called()

    def test_values_are_read_from_the_environment(self):
        os.environ.update({
            "AZURE_STORAGE_CONNECTION_STRING": "env-conn",
            "AZURE_STORAGE_ACCOUNT_NAME": "env-acct",
            "AZURE_STORAGE_ACCOUNT_KEY": "env-key",
            "AZURE_STORAGE_SAS_TOKEN": "env-sas",
            "AZURE_STORAGE_ENDPOINT_SUFFIX": "blob.core.chinacloudapi.cn",
        })
        creds = AzureCredentials()
        self.assertEqual(creds.connection_string, "env-conn")
        self.assertEqual(creds.account_name, "env-acct")
        self.assertEqual(creds.account_key, "env-key")
        self.assertEqual(creds.sas_token, "env-sas")
        self.assertEqual(creds.endpoint_suffix, "blob.core.chinacloudapi.cn")

    def test_explicit_values_take_precedence_over_the_environment(self):
        os.environ.update({
            "AZURE_STORAGE_CONNECTION_STRING": "env-conn",
            "AZURE_STORAGE_ACCOUNT_NAME": "env-acct",
            "AZURE_STORAGE_ACCOUNT_KEY": "env-key",
            "AZURE_STORAGE_SAS_TOKEN": "env-sas",
            "AZURE_STORAGE_ENDPOINT_SUFFIX": "env.suffix",
        })
        creds = AzureCredentials(
            account_name="acct",
            account_key="key",
            sas_token="sas",
            connection_string="conn",
            endpoint_suffix="suffix",
        )
        self.assertEqual(creds.connection_string, "conn")
        self.assertEqual(creds.account_name, "acct")
        self.assertEqual(creds.account_key, "key")
        self.assertEqual(creds.sas_token, "sas")
        self.assertEqual(creds.endpoint_suffix, "suffix")

    def test_endpoint_suffix_defaults_to_public_azure(self):
        creds = AzureCredentials(account_name="acct")
        self.assertEqual(creds.endpoint_suffix, "blob.core.windows.net")

    def test_account_key_from_environment_skips_default_azure_credential(self):
        os.environ.update({"AZURE_STORAGE_ACCOUNT_NAME": "acct", "AZURE_STORAGE_ACCOUNT_KEY": "key"})
        creds = AzureCredentials()
        self.assertIsNone(creds.credential)
        self.default_credential.assert_not_called()

    def test_get_credentials_reads_the_environment(self):
        os.environ["AZURE_STORAGE_ACCOUNT_NAME"] = "env-acct"
        creds = get_credentials()
        self.assertIsInstance(creds, AzureCredentials)
        self.assertEqual(creds.account_name, "env-acct")
        self.assertIs(creds.credential, sentinel.default)

    def test_get_credentials_without_settings_raises(self):
        with self.assertRaisesRegex(ValueError, "Azure credentials required"):
            get_credentials()


if __name__ == "__main__":
    unittest.main()
