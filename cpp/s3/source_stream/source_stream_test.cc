/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/source_stream/source_stream.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace runai::llm::streamer::impl::s3
{

namespace
{

// A source that holds the bytes of an object and records what it was asked for.
struct Source
{
    explicit Source(size_t size) : data(size, '\0')
    {
        for (size_t i = 0; i < size; ++i)
        {
            data[i] = static_cast<char>('a' + i % 26);
        }
    }

    static size_t read(void * context, char * destination, size_t length)
    {
        auto & self = *static_cast<Source *>(context);
        self.asked.push_back(length);
        if (self.fail)
        {
            return common::backend_api::OBJECT_WRITE_FAILED;
        }
        if (self.too_many)
        {
            return length + 1;
        }

        const auto count = std::min({length, self.data.size() - self.offset, self.most});
        std::memcpy(destination, self.data.data() + self.offset, count);
        self.offset += count;
        return count;
    }

    std::string data;
    size_t offset = 0;
    size_t most = static_cast<size_t>(-1);
    bool fail = false;
    bool too_many = false;
    std::vector<size_t> asked;
};

std::string read(SourceStream & stream, size_t count)
{
    std::string out(count, '\0');
    stream.read(out.data(), static_cast<std::streamsize>(count));
    out.resize(static_cast<size_t>(stream.gcount()));
    return out;
}

} // namespace

TEST(SourceStream, Known_Size_Is_Read_In_Order)
{
    Source source(100);
    SourceStream stream(Source::read, &source, source.data.size());

    EXPECT_EQ(read(stream, 30), source.data.substr(0, 30));
    EXPECT_EQ(read(stream, 70), source.data.substr(30));
    EXPECT_TRUE(stream.good());
}

TEST(SourceStream, Known_Size_Is_Never_Exceeded)
{
    Source source(200);
    SourceStream stream(Source::read, &source, 100);

    EXPECT_EQ(read(stream, 300), source.data.substr(0, 100));
    EXPECT_TRUE(stream.eof());
    EXPECT_EQ(source.asked, std::vector<size_t>({100}));

    EXPECT_EQ(read(stream, 10), "");
    EXPECT_EQ(source.asked.size(), 1u);
}

TEST(SourceStream, Unknown_Size_Ends_At_A_Short_Answer)
{
    Source source(15);
    SourceStream stream(Source::read, &source, 0);

    EXPECT_EQ(read(stream, 10), source.data.substr(0, 10));
    EXPECT_TRUE(stream.good());
    EXPECT_EQ(read(stream, 10), source.data.substr(10));
    EXPECT_TRUE(stream.eof());

    // The source is not asked again once it has answered short.
    EXPECT_EQ(read(stream, 10), "");
    EXPECT_EQ(source.asked, std::vector<size_t>({10, 10}));
}

TEST(SourceStream, Unknown_Size_Of_An_Empty_Object)
{
    Source source(0);
    SourceStream stream(Source::read, &source, 0);

    EXPECT_EQ(read(stream, 10), "");
    EXPECT_TRUE(stream.eof());
    EXPECT_FALSE(stream.bad());
}

TEST(SourceStream, Known_Size_Ends_At_A_Short_Answer)
{
    Source source(100);
    source.most = 40;
    SourceStream stream(Source::read, &source, source.data.size());

    EXPECT_EQ(read(stream, 100), source.data.substr(0, 40));
    EXPECT_TRUE(stream.eof());
    EXPECT_FALSE(stream.bad());
    EXPECT_EQ(source.asked.size(), 1u);
}

TEST(SourceStream, Failed_Source_Is_A_Failed_Read_Not_An_End)
{
    Source source(100);
    source.fail = true;
    SourceStream stream(Source::read, &source, source.data.size());

    EXPECT_EQ(read(stream, 10), "");
    EXPECT_TRUE(stream.bad());
    EXPECT_FALSE(stream.eof());
}

TEST(SourceStream, Source_That_Copies_More_Than_Asked_Is_A_Failed_Read)
{
    Source source(100);
    source.too_many = true;
    SourceStream stream(Source::read, &source, 0);

    EXPECT_EQ(read(stream, 10), "");
    EXPECT_TRUE(stream.bad());
}

TEST(SourceStream, One_Byte_At_A_Time)
{
    Source source(5);
    SourceStream stream(Source::read, &source, source.data.size());

    std::string out;
    for (auto byte = stream.get(); byte != std::char_traits<char>::eof(); byte = stream.get())
    {
        out.push_back(static_cast<char>(byte));
    }
    EXPECT_EQ(out, source.data);
    EXPECT_TRUE(stream.eof());
}

TEST(SourceStream, A_Byte_That_Was_Looked_At_Is_Not_Lost)
{
    Source source(20);
    SourceStream stream(Source::read, &source, source.data.size());

    EXPECT_EQ(stream.peek(), source.data[0]);
    EXPECT_EQ(read(stream, 20), source.data);
}

}; // namespace runai::llm::streamer::impl::s3
