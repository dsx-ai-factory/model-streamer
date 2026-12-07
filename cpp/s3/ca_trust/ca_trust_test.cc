/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/ca_trust/ca_trust.h"

#include <aws/core/Globals.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/HttpClient.h>

#include <gtest/gtest.h>

#include <fstream>
#include <string>
#include <vector>

#include "s3/s3_init/s3_init.h"
#include "utils/fd/fd.h"
#include "utils/temp/env/env.h"
#include "utils/temp/file/file.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

const std::vector<std::string> NoSystemBundles;

std::vector<uint8_t> bytes(const std::string & text)
{
    return std::vector<uint8_t>(text.begin(), text.end());
}

std::string read(const std::string & path)
{
    const auto data = utils::Fd::read(path);
    return std::string(data.begin(), data.end());
}

// Pins the environment that decides the configured CA file, and keeps a client configuration from
// looking up the region at the instance metadata service.
struct Environment
{
    Environment() :
        ca_bundle("AWS_CA_BUNDLE"),
        profile("AWS_PROFILE"),
        default_profile("AWS_DEFAULT_PROFILE"),
        ssl_cert_file("SSL_CERT_FILE"),
        config_file("AWS_CONFIG_FILE", (dir.path + "/aws_config").c_str()),
        metadata("AWS_EC2_METADATA_DISABLED", "true")
    {}

    void profile_ca_bundle(const std::string & path)
    {
        std::ofstream out(dir.path + "/aws_config", std::ios::trunc);
        out << "[default]\nca_bundle = " << path << "\n";
        out.close();
        Aws::Config::ReloadCachedConfigFile();
    }

    utils::temp::Dir dir;
    utils::temp::UnsetEnv ca_bundle;
    utils::temp::UnsetEnv profile;
    utils::temp::UnsetEnv default_profile;
    utils::temp::UnsetEnv ssl_cert_file;
    utils::temp::Env config_file;
    utils::temp::Env metadata;
};

} // namespace

TEST(ConfiguredCaFile, EnvironmentThenProfile)
{
    Environment environment;
    S3Init init;

    EXPECT_TRUE(configured_ca_file().empty());

    environment.profile_ca_bundle("/profile/ca.pem");
    EXPECT_EQ(configured_ca_file(), "/profile/ca.pem");

    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", "/environment/ca.pem");
    EXPECT_EQ(configured_ca_file(), "/environment/ca.pem");
}

// Clients of the SDK keep their own default when no CA file is configured.
TEST(CaTrust, NoCaFileWithoutConfiguredFile)
{
    Environment environment;
    S3Init init;

    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM\n"));

    const CaTrust trust({system_bundle.path});
    EXPECT_TRUE(trust.ca_file().empty());
    EXPECT_TRUE(with_ca_file(Aws::Client::ClientConfiguration(), trust.ca_file()).caFile.empty());
}

TEST(CaTrust, SystemCertificatesThenConfiguredFile)
{
    Environment environment;
    S3Init init;

    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM"));
    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", configured.path.c_str());

    const CaTrust trust({system_bundle.path});
    EXPECT_NE(trust.ca_file(), system_bundle.path);
    EXPECT_NE(trust.ca_file(), configured.path);
    EXPECT_EQ(read(trust.ca_file()), "SYSTEM\nCONFIGURED\n");

    // without a system bundle, the configured file alone
    EXPECT_EQ(read(CaTrust(NoSystemBundles).ca_file()), "CONFIGURED\n");
}

// In addition to the system bundle, not in its place: the AWS CRT trusts both by default.
TEST(CaTrust, SslCertFileThenSystemBundle)
{
    Environment environment;
    S3Init init;

    utils::temp::File ssl_cert_file(environment.dir.path, "ssl_cert_file.pem", bytes("SSL_CERT_FILE\n"));
    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM\n"));
    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", configured.path.c_str());

    {
        utils::temp::Env env("SSL_CERT_FILE", ssl_cert_file.path.c_str());
        EXPECT_EQ(read(CaTrust({system_bundle.path}).ca_file()), "SSL_CERT_FILE\nSYSTEM\nCONFIGURED\n");
        EXPECT_EQ(read(CaTrust(NoSystemBundles).ca_file()), "SSL_CERT_FILE\nCONFIGURED\n");

        // the same file is not merged twice
        EXPECT_EQ(read(CaTrust({ssl_cert_file.path}).ca_file()), "SSL_CERT_FILE\nCONFIGURED\n");
    }

    utils::temp::Env missing("SSL_CERT_FILE", (environment.dir.path + "/missing.pem").c_str());
    EXPECT_EQ(read(CaTrust({system_bundle.path}).ca_file()), "SYSTEM\nCONFIGURED\n");
}

TEST(CaTrust, ConfiguredFileFromProfile)
{
    Environment environment;
    S3Init init;

    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM\n"));
    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    environment.profile_ca_bundle(configured.path);

    EXPECT_EQ(read(CaTrust({system_bundle.path}).ca_file()), "SYSTEM\nCONFIGURED\n");
}

TEST(CaTrust, MissingConfiguredFile)
{
    Environment environment;
    S3Init init;

    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", (environment.dir.path + "/missing.pem").c_str());

    EXPECT_TRUE(CaTrust({system_bundle.path}).ca_file().empty());
}

// Not the configured file alone, which would drop the system certificates.
TEST(CaTrust, NoCaFileWhenMergeFails)
{
    Environment environment;
    S3Init init;

    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", configured.path.c_str());

    // a directory exists, and cannot be read
    EXPECT_TRUE(CaTrust({environment.dir.path}).ca_file().empty());
}

TEST(CaTrust, TemporaryFileWithoutMemory)
{
    Environment environment;
    S3Init init;

    utils::temp::File system_bundle(environment.dir.path, "system.pem", bytes("SYSTEM\n"));
    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", configured.path.c_str());
    utils::temp::Env temporary_directory("TMPDIR", environment.dir.path.c_str());

    std::string path;
    {
        const CaTrust trust({system_bundle.path}, false);
        path = trust.ca_file();
        EXPECT_EQ(path.rfind(environment.dir.path + "/", 0), 0u);
        EXPECT_EQ(read(path), "SYSTEM\nCONFIGURED\n");
    }
    EXPECT_FALSE(utils::Fd::exists(path));

    // no writable directory either
    utils::temp::Env missing_directory("TMPDIR", (environment.dir.path + "/missing").c_str());
    EXPECT_TRUE(CaTrust({system_bundle.path}, false).ca_file().empty());
}

TEST(CaTrust, TlsConnectionOptions)
{
    Environment environment;
    S3Init init;

    const auto defaults = CaTrust(NoSystemBundles).tls_connection_options();
    ASSERT_NE(defaults, nullptr);
    EXPECT_TRUE(static_cast<bool>(*defaults));

    std::string system_bundle;
    for (const auto & bundle : system_ca_bundles())
    {
        if (utils::Fd::exists(bundle))
        {
            system_bundle = bundle;
            break;
        }
    }
    if (system_bundle.empty())
    {
        GTEST_SKIP() << "no system CA bundle to use as the configured CA file";
    }

    // real certificates, because the TLS context parses them
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", system_bundle.c_str());
    const auto with_ca = CaTrust(NoSystemBundles).tls_connection_options();
    ASSERT_NE(with_ca, nullptr);
    EXPECT_TRUE(static_cast<bool>(*with_ca));

    // a file without certificates falls back to the defaults
    utils::temp::File invalid(environment.dir.path, "invalid.pem", bytes("not a certificate\n"));
    utils::temp::Env invalid_ca_bundle("AWS_CA_BUNDLE", invalid.path.c_str());
    const auto fallback = CaTrust(NoSystemBundles).tls_connection_options();
    ASSERT_NE(fallback, nullptr);
    EXPECT_TRUE(static_cast<bool>(*fallback));
}

TEST(WithCaFile, OnlyForConfigurationWithoutCa)
{
    Environment environment;
    S3Init init;

    Aws::Client::ClientConfiguration config;
    EXPECT_EQ(with_ca_file(config, "/trust/ca.pem").caFile, "/trust/ca.pem");
    EXPECT_TRUE(with_ca_file(config, "").caFile.empty());

    config.caFile = "/client/ca.pem";
    EXPECT_EQ(with_ca_file(config, "/trust/ca.pem").caFile, "/client/ca.pem");

    config.caFile = "";
    config.caPath = "/client/certs";
    EXPECT_TRUE(with_ca_file(config, "/trust/ca.pem").caFile.empty());
}

// The SDK builds its own clients through the installed factory and the default TLS options.
TEST(S3Init, InstallsTrust)
{
    Environment environment;
    utils::temp::File configured(environment.dir.path, "configured.pem", bytes("CONFIGURED\n"));
    utils::temp::Env ca_bundle("AWS_CA_BUNDLE", configured.path.c_str());

    S3Init init;

    const auto tls_options = Aws::GetDefaultTlsConnectionOptions();
    ASSERT_NE(tls_options, nullptr);
    EXPECT_TRUE(static_cast<bool>(*tls_options));

    const auto client = Aws::Http::CreateHttpClient(Aws::Client::ClientConfiguration());
    ASSERT_NE(client, nullptr);
    EXPECT_TRUE(static_cast<bool>(*client));
}

}; // namespace runai::llm::streamer::impl::s3
