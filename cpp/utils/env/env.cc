/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/env/env.h"

#include <sys/syscall.h>
#include <unistd.h>

#include <stdexcept>

#include "utils/logging/logging.h"


namespace runai::llm::streamer::utils
{

namespace
{

// std::stoul accepts a NEGATIVE string and wraps it.
//
// Measured: "-1" gives 18446744073709551615, and it reports the whole string consumed - so the length
// check below cannot tell it from a deliberate huge number. Every caller of these overloads wants a
// count, and no count is negative.
//
// Rejected, not defaulted. A wrong value that is quietly replaced is a typo nobody finds.
// RUNAI_STREAMER_CONCURRENCY=-1 would ask for UINT_MAX threads, and a negative process group size
// divides Azure concurrency down to one. This throws the same exception "abc" already throws, so
// runai_file_streamer_start answers InvalidParameterError and the message names the variable.
unsigned long parse_unsigned(const std::string & variable, const std::string & s)
{
    const auto first = s.find_first_not_of(" \t\n\v\f\r");

    if (first != std::string::npos && s[first] == '-')
    {
        throw std::invalid_argument(variable + "=" + s + " is negative, and must be a count");
    }

    std::string::size_type idx = 0;
    unsigned long value = 0;

    try
    {
        value = std::stoul(s, /* out */ &idx);
    }
    catch (const std::logic_error &)
    {
        throw std::invalid_argument(variable + "=" + s + " is not an integer");
    }

    if (idx != s.size())
    {
        throw std::invalid_argument(variable + "=" + s + " is not an integer");
    }

    return value;
}

int parse_int(const std::string & variable, const std::string & s, const char * expected = "an integer")
{
    std::string::size_type idx = 0;
    int value = 0;

    try
    {
        value = std::stoi(s, /* out */ &idx);
    }
    catch (const std::logic_error &)
    {
        throw std::invalid_argument(variable + "=" + s + " is not " + expected);
    }

    if (idx != s.size())
    {
        throw std::invalid_argument(variable + "=" + s + " is not " + expected);
    }

    return value;
}

bool parse_bool(const std::string & variable, const std::string & s)
{
    constexpr auto boolean = "a boolean (1 or 0)";

    const int value = parse_int(variable, s, boolean);

    if (value != 0 && value != 1)
    {
        throw std::invalid_argument(variable + "=" + s + " is not " + boolean);
    }

    return value == 1;
}

} // namespace

template <>
bool try_getenv<std::string>(const std::string & variable, /* out */ std::string & s)
{
    char const * const raw = ::getenv(variable.c_str());

    if (raw == nullptr)
    {
        return false;
    }

    /* out */ s = std::string(raw);
    return true;
}

template <>
bool try_getenv<int>(const std::string & variable, /* out */ int & i)
{
    std::string s;
    if (!try_getenv<std::string>(variable, /* out */ s))
    {
        return false;
    }

    i = parse_int(variable, s);

    return true;
}

template <>
bool try_getenv<unsigned long>(const std::string & variable, /* out */ unsigned long & i)
{
    std::string s;
    if (!try_getenv<std::string>(variable, /* out */ s))
    {
        return false;
    }

    i = parse_unsigned(variable, s);

    return true;
}

template <>
bool try_getenv<bool>(const std::string & variable, /* out */ bool & b)
{
    std::string s;
    if (!try_getenv<std::string>(variable, /* out */ s))
    {
        return false;
    }

    /* out */ b = parse_bool(variable, s);
    return true;
}

bool env_exists(const std::string & variable)
{
    std::string value;
    return try_getenv(variable, /* out */ value);
}

template <>
std::string getenv<std::string>(const std::string & variable)
{
    std::string value;

    if (!try_getenv(variable, /* out */ value))
    {
        LOG(ERROR) << "Failed getting environment variable '" << variable << "'";
        throw std::exception();
    }

    return value;
}

template <>
int getenv<int>(const std::string & variable)
{
    return parse_int(variable, getenv<std::string>(variable));
}

template <>
unsigned long getenv<unsigned long>(const std::string & variable)
{
    return parse_unsigned(variable, getenv<std::string>(variable));
}

template <>
bool getenv<bool>(const std::string & variable)
{
    return parse_bool(variable, getenv<std::string>(variable));
}

template <>
int getenv<int>(const std::string & variable, int def)
{
    std::string raw;

    if (!try_getenv(variable, /* out */ raw))
    {
        return def;
    }

    return parse_int(variable, raw);
}

template <>
unsigned long getenv<unsigned long>(const std::string & variable, unsigned long def)
{
    std::string raw;

    if (!try_getenv(variable, /* out */ raw))
    {
        return def;
    }

    return parse_unsigned(variable, raw);
}

template <>
bool getenv<bool>(const std::string & variable, bool def)
{
    bool b = def;
    try_getenv<bool>(variable, /* out */ b);
    return b;
}

template <>
std::string getenv<std::string>(const std::string & variable, std::string def)
{
    std::string value;

    if (!try_getenv(variable, /* out */ value))
    {
        return def;
    }

    return value;
}

} // namespace runai::llm::streamer::utils
