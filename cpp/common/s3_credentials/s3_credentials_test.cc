/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common/s3_credentials/s3_credentials.h"

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

namespace runai::llm::streamer::common::s3
{

namespace
{

std::map<std::string, std::string> to_map(const std::vector<common::backend_api::ObjectConfigParam_t> & config)
{
    std::map<std::string, std::string> result;
    for (const auto & param : config)
    {
        result[param.key] = param.value;
    }
    return result;
}

} // namespace

TEST(Credentials, Default_Is_Empty)
{
    const Credentials credentials;

    EXPECT_TRUE(credentials.params().empty());
    EXPECT_FALSE(credentials.endpoint().has_value());
}

TEST(Credentials, Typed_Constructor_Stores_Non_Null_Arguments)
{
    const Credentials credentials("id", "secret", nullptr, "us-east-1", nullptr);

    EXPECT_EQ(credentials.get(Credentials::ACCESS_KEY_ID_KEY), "id");
    EXPECT_EQ(credentials.get(Credentials::SECRET_ACCESS_KEY_KEY), "secret");
    EXPECT_EQ(credentials.get(Credentials::REGION_KEY), "us-east-1");
    EXPECT_FALSE(credentials.has(Credentials::SESSION_TOKEN_KEY));
    EXPECT_FALSE(credentials.has(Credentials::ENDPOINT_KEY));
    EXPECT_EQ(credentials.params().size(), 3u);
}

TEST(Credentials, Typed_Constructor_Stores_Endpoint)
{
    const Credentials credentials(nullptr, nullptr, "token", nullptr, "http://localhost:9000");

    EXPECT_EQ(credentials.get(Credentials::SESSION_TOKEN_KEY), "token");
    EXPECT_EQ(credentials.endpoint(), "http://localhost:9000");
}

TEST(Credentials, Arrays_Constructor_Stores_Every_Pair)
{
    const char * keys[] = { "access_key_id", "custom_key" };
    const char * values[] = { "id", "custom_value" };

    const Credentials credentials(keys, values, 2);

    EXPECT_EQ(credentials.get("access_key_id"), "id");
    EXPECT_EQ(credentials.get("custom_key"), "custom_value");
    EXPECT_EQ(credentials.params().size(), 2u);
}

TEST(Credentials, Arrays_Constructor_Skips_Null_Key_Or_Value)
{
    const char * keys[] = { "a", nullptr, "c", "d" };
    const char * values[] = { "1", "2", nullptr, "4" };

    const Credentials credentials(keys, values, 4);

    EXPECT_EQ(credentials.params(), (std::map<std::string, std::string>{ { "a", "1" }, { "d", "4" } }));
}

TEST(Credentials, Arrays_Constructor_Ignores_All_When_An_Array_Is_Null)
{
    const char * keys[] = { "a" };
    const char * values[] = { "1" };

    EXPECT_TRUE(Credentials(keys, nullptr, 1).params().empty());
    EXPECT_TRUE(Credentials(nullptr, values, 1).params().empty());
    EXPECT_TRUE(Credentials(nullptr, nullptr, 0).params().empty());
}

TEST(Credentials, Set_Overwrites)
{
    Credentials credentials;
    credentials.set("k", "v1");
    credentials.set("k", "v2");

    EXPECT_TRUE(credentials.has("k"));
    EXPECT_EQ(credentials.get("k"), "v2");
    EXPECT_FALSE(credentials.get("missing").has_value());
}

TEST(Credentials, Equality_Compares_The_Whole_Dictionary)
{
    const Credentials typed("id", "secret", nullptr, nullptr, "http://e");

    const char * keys[] = { Credentials::ENDPOINT_KEY, Credentials::SECRET_ACCESS_KEY_KEY, Credentials::ACCESS_KEY_ID_KEY };
    const char * values[] = { "http://e", "secret", "id" };
    const Credentials from_arrays(keys, values, 3);

    EXPECT_TRUE(typed == from_arrays);
    EXPECT_FALSE(typed != from_arrays);

    Credentials other_endpoint = from_arrays;
    other_endpoint.set(Credentials::ENDPOINT_KEY, "http://other");
    EXPECT_TRUE(typed != other_endpoint);

    Credentials extra_key = from_arrays;
    extra_key.set("region", "eu-west-1");
    EXPECT_FALSE(typed == extra_key);
}

TEST(Credentials, Client_Config_Excludes_Endpoint)
{
    Credentials credentials("id", "secret", "token", "us-east-1", "http://localhost:9000");
    credentials.set(Credentials::USE_VIRTUAL_ADDRESSING_KEY, "0");

    std::vector<common::backend_api::ObjectConfigParam_t> config;
    credentials.to_object_client_config(config);

    EXPECT_EQ(to_map(config), (std::map<std::string, std::string>{
        { Credentials::ACCESS_KEY_ID_KEY, "id" },
        { Credentials::SECRET_ACCESS_KEY_KEY, "secret" },
        { Credentials::SESSION_TOKEN_KEY, "token" },
        { Credentials::REGION_KEY, "us-east-1" },
        { Credentials::USE_VIRTUAL_ADDRESSING_KEY, "0" },
    }));
}

TEST(Credentials, Client_Config_Appends)
{
    const Credentials credentials("id", nullptr, nullptr, nullptr, nullptr);

    std::vector<common::backend_api::ObjectConfigParam_t> config = { { "existing", "value" } };
    credentials.to_object_client_config(config);

    ASSERT_EQ(config.size(), 2u);
    EXPECT_STREQ(config[0].key, "existing");
    EXPECT_STREQ(config[1].key, Credentials::ACCESS_KEY_ID_KEY);
    EXPECT_STREQ(config[1].value, "id");
}

}; // namespace runai::llm::streamer::common::s3
