/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/env/env.h"

#include <sys/syscall.h>
#include <unistd.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "utils/logging/logging.h"


namespace runai::llm::streamer::utils
{

namespace
{

// One parser for every numeric type the environment is read as: int, unsigned long and bool.
//
// Every failure throws std::invalid_argument naming the variable and the value, so
// runai_file_streamer_start answers InvalidParameterError and its log says which setting was wrong.
// Rejected, not defaulted: a wrong value that is quietly replaced is a typo nobody finds.
template <typename T>
T parse_value(const std::string & variable, const std::string & s)
{
    constexpr bool is_bool = std::is_same_v<T, bool>;
    constexpr bool is_unsigned = std::is_same_v<T, unsigned long>;
    const std::string expected = is_bool ? "a boolean (1 or 0)" : "an integer";

    if constexpr (is_unsigned)
    {
        // std::stoul accepts a NEGATIVE string and wraps it, and reports the whole string consumed:
        // "-1" gives 18446744073709551615, which the length check below cannot tell from a deliberate
        // huge number. Every unsigned value read here is a count, and no count is negative.
        const auto first = s.find_first_not_of(" \t\n\v\f\r");
        if (first != std::string::npos && s[first] == '-')
        {
            throw std::invalid_argument(variable + "=" + s + " is negative, and must be a count");
        }
    }

    // int for int and bool, unsigned long for unsigned long.
    using Number = std::conditional_t<is_unsigned, unsigned long, int>;

    std::string::size_type idx = 0;
    Number number = 0;

    try
    {
        if constexpr (is_unsigned)
        {
            number = std::stoul(s, /* out */ &idx);
        }
        else
        {
            number = std::stoi(s, /* out */ &idx);
        }
    }
    catch (const std::out_of_range &)
    {
        if constexpr (is_bool)
        {
            throw std::invalid_argument(variable + "=" + s + " is not " + expected);
        }
        else
        {
            throw std::invalid_argument(variable + "=" + s + " is out of range (at most " +
                                        std::to_string(std::numeric_limits<T>::max()) + ")");
        }
    }
    catch (const std::invalid_argument &)
    {
        throw std::invalid_argument(variable + "=" + s + " is not " + expected);
    }

    if (idx != s.size() || (is_bool && number != 0 && number != 1))
    {
        throw std::invalid_argument(variable + "=" + s + " is not " + expected);
    }

    return static_cast<T>(number);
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

    i = parse_value<int>(variable, s);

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

    i = parse_value<unsigned long>(variable, s);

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

    /* out */ b = parse_value<bool>(variable, s);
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
    return parse_value<int>(variable, getenv<std::string>(variable));
}

template <>
unsigned long getenv<unsigned long>(const std::string & variable)
{
    return parse_value<unsigned long>(variable, getenv<std::string>(variable));
}

template <>
bool getenv<bool>(const std::string & variable)
{
    return parse_value<bool>(variable, getenv<std::string>(variable));
}

template <>
int getenv<int>(const std::string & variable, int def)
{
    std::string raw;

    if (!try_getenv(variable, /* out */ raw))
    {
        return def;
    }

    return parse_value<int>(variable, raw);
}

template <>
unsigned long getenv<unsigned long>(const std::string & variable, unsigned long def)
{
    std::string raw;

    if (!try_getenv(variable, /* out */ raw))
    {
        return def;
    }

    return parse_value<unsigned long>(variable, raw);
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
