/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/streamer.h"

#include <windows.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cwctype>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/exception/exception.h"
#include "common/s3_credentials/s3_credentials.h"
#include "streamer/impl/strategy_resolver/strategy_resolver.h"
#include "streamer/impl/submissions/submissions_mgr.h"

namespace
{
namespace fs = std::filesystem;
namespace common = runai::llm::streamer::common;
using Code = common::ResponseCode;
using Id = RunaiFileStreamerSubmissionId;
using runai::llm::streamer::impl::SubmissionsMgr;

template<typename F>
int call(F operation)
{
    try { return static_cast<int>(operation()); }
    catch (const common::Exception & e) { return static_cast<int>(e.error()); }
    catch (const fs::filesystem_error &) { return static_cast<int>(Code::FileAccessError); }
    catch (const std::exception &) { return static_cast<int>(Code::UnknownError); }
}

size_t setting(const char * name, size_t fallback)
{
    const char * raw = std::getenv(name);
    if (!raw) return fallback;
    std::string_view text(raw);
    size_t value = 0;
    const auto parsed = std::from_chars(raw, raw + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != raw + text.size() || !value)
        throw common::Exception(Code::InvalidParameterError);
    return value;
}

Code backend(std::string_view path)
{
    if (path.rfind("s3://", 0) == 0) return Code::S3NotSupported;
    if (path.rfind("gs://", 0) == 0) return Code::GCSNotSupported;
    if (path.rfind("az://", 0) == 0) return Code::AzureBlobNotSupported;
    return Code::Success;
}

struct Range
{
    Id submission;
    unsigned file, index;
    size_t offset, size;
    char * dst;
    Code status = Code::Success;
};

struct File
{
    fs::path path;
    std::list<Range> ranges;
};

Code read_range(HANDLE file, const Range & range, DWORD chunk)
{
    if (file == INVALID_HANDLE_VALUE) return Code::FileAccessError;
    if (!range.size) return Code::Success;
    LARGE_INTEGER offset;
    offset.QuadPart = static_cast<LONGLONG>(range.offset);
    if (!SetFilePointerEx(file, offset, nullptr, FILE_BEGIN)) return Code::FileAccessError;
    for (size_t pos = 0; pos < range.size;)
    {
        DWORD received;
        const auto count = static_cast<DWORD>(std::min<size_t>(chunk, range.size - pos));
        if (!ReadFile(file, range.dst + pos, count, &received, nullptr)) return Code::FileAccessError;
        if (received == 0) return Code::EofError;
        pos += received;
    }
    return Code::Success;
}

struct Streamer
{
    explicit Streamer(const char * candidates) : strategy(candidates ? candidates : "sync_buffered")
    {
        if (!pool) throw std::bad_alloc();
        SetThreadpoolThreadMaximum(pool.get(), static_cast<DWORD>(
            std::min<size_t>(1024, setting("RUNAI_STREAMER_CONCURRENCY", 16))));
        TP_CALLBACK_ENVIRON env;
        InitializeThreadpoolEnvironment(&env);
        SetThreadpoolCallbackPool(&env, pool.get());
        work.reset(CreateThreadpoolWork(read_file, this, &env));
        DestroyThreadpoolEnvironment(&env);
        if (!work) throw std::bad_alloc();
    }

    ~Streamer()
    {
        // The caller can free every destination as soon as runai_file_streamer_end returns.
        WaitForThreadpoolWorkCallbacks(work.get(), TRUE);
    }

    static void CALLBACK read_file(PTP_CALLBACK_INSTANCE, void * context, PTP_WORK)
    {
        auto & s = *static_cast<Streamer *>(context);
        std::unique_ptr<File> file;
        {
            std::lock_guard lock(s.mutex);
            file = std::move(s.pending.front());
            s.pending.pop_front();
        }
        HANDLE handle = CreateFileW(file->path.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        while (!file->ranges.empty())
        {
            auto range = file->ranges.begin();
            range->status = read_range(handle, *range, s.chunk);
            {
                std::lock_guard lock(s.mutex);
                s.ready.splice(s.ready.end(), file->ranges, range);
            }
            s.available.notify_one();
        }
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }

    runai::llm::streamer::impl::StrategyResolver strategy;
    std::optional<common::s3::Credentials> credentials;
    SubmissionsMgr submissions;
    std::mutex mutex;
    std::condition_variable available;
    std::list<std::unique_ptr<File>> pending;
    std::list<Range> ready;
    const DWORD chunk = static_cast<DWORD>(std::clamp<size_t>(
        setting("RUNAI_STREAMER_CHUNK_BYTESIZE", 2 << 20), 2 << 20, MAXDWORD));
    std::unique_ptr<TP_POOL, decltype(&CloseThreadpool)> pool{CreateThreadpool(nullptr), CloseThreadpool};
    std::unique_ptr<TP_WORK, decltype(&CloseThreadpoolWork)> work{nullptr, CloseThreadpoolWork};
};

bool matches_bracket(std::wstring_view pattern, size_t & token, wchar_t ch)
{
    size_t i = token + 1;
    const bool negate = i < pattern.size() && (pattern[i] == L'!' || pattern[i] == L'^');
    i += negate;
    const size_t first = i; // A leading ']' is a member of the set.
    bool found = false;
    while (i < pattern.size() && (i == first || pattern[i] != L']'))
    {
        if (pattern.substr(i, 2) == L"[:")
        {
            std::string name;
            size_t end = i + 2;
            while (end < pattern.size() && pattern[end] >= L'a' && pattern[end] <= L'z')
                name.push_back(static_cast<char>(pattern[end++]));
            if (pattern.substr(end, 2) == L":]")
            {
                const auto type = std::wctype(name.c_str());
                if (!type) return false;
                found |= std::iswctype(ch, type) != 0;
                i = end + 2;
                continue;
            }
        }
        const auto low = pattern[i++];
        auto high = low;
        if (i + 1 < pattern.size() && pattern[i] == L'-' && pattern[i + 1] != L']')
        {
            high = pattern[i + 1];
            i += 2;
        }
        found |= low <= ch && ch <= high;
    }
    if (i == pattern.size()) return ch == L'[';
    token = i;
    return found != negate;
}

// Match the entire path, including separators, as fnmatch(..., 0) does for the Linux reader.
bool matches(std::wstring_view path, std::wstring_view pattern)
{
    size_t pos = 0, token = 0, after_star = pattern.npos, retry = 0;
    while (pos < path.size())
    {
        if (token < pattern.size() && pattern[token] == L'*')
        {
            after_star = ++token;
            retry = pos;
            continue;
        }
        bool match = token < pattern.size() && (pattern[token] == L'?' || pattern[token] == path[pos]);
        if (token < pattern.size() && pattern[token] == L'[')
            match = matches_bracket(pattern, token, path[pos]);
        if (match) { ++token; ++pos; }
        else if (after_star != pattern.npos) { token = after_star; pos = ++retry; }
        else return false;
    }
    return pattern.find_first_not_of(L'*', token) == pattern.npos;
}

std::vector<std::wstring> patterns(const char ** values, unsigned count)
{
    std::vector<std::wstring> result;
    for (unsigned i = 0; i < count; ++i)
    {
        if (!values || !values[i]) throw common::Exception(Code::InvalidParameterError);
        result.push_back(fs::u8path(values[i]).generic_wstring());
    }
    return result;
}
} // namespace

int runai_file_streamer_start(void ** out)
{
    if (!out) return static_cast<int>(Code::InvalidParameterError);
    *out = nullptr;
    return call([&] {
        *out = new Streamer(std::getenv("RUNAI_STREAMER_FS_STRATEGY"));
        return Code::Success;
    });
}

void runai_file_streamer_end(void * streamer)
{
    delete static_cast<Streamer *>(streamer);
}

const char * runai_file_streamer_response_str(int code)
{
    return common::description(code);
}

int runai_file_streamer_set_credentials(void * streamer, const char ** keys, const char ** values, unsigned n)
{
    return call([&] {
        if (!streamer || (n && (!keys || !values))) return Code::InvalidParameterError;
        auto & stored = static_cast<Streamer *>(streamer)->credentials;
        common::s3::Credentials credentials(keys, values, n);
        if (stored && *stored != credentials) return Code::CredentialsAlreadySet;
        stored = std::move(credentials);
        return Code::Success;
    });
}

int runai_file_streamer_set_fs_strategy(void * streamer, const char * candidates)
{
    return call([&] {
        if (!streamer || !candidates) return Code::InvalidParameterError;
        return static_cast<Streamer *>(streamer)->strategy.set_candidates(candidates);
    });
}

int runai_file_streamer_request(void * streamer, Id * id, unsigned n, const char ** paths,
    unsigned * counts, size_t * offsets, size_t * sizes, void ** dsts, RunaiFileStreamerDevice device)
{
    if (id) *id = 0;
    return call([&] {
        if (!streamer || (n && (!paths || !counts))) return Code::InvalidParameterError;
        if (device.type != RUNAI_FILE_STREAMER_DEVICE_CPU) return Code::UnsupportedDeviceType;
        auto & s = *static_cast<Streamer *>(streamer);
        const auto submission = s.submissions.generate();
        unsigned range_count = 0;
        size_t bytes = 0;
        std::list<std::unique_ptr<File>> jobs;
        for (unsigned f = 0; f < n; ++f)
        {
            if (!paths[f]) return Code::InvalidParameterError;
            const auto code = backend(paths[f]);
            if (code != Code::Success) return code;
            if (!counts[f]) continue;
            if (!offsets || !sizes || !dsts || counts[f] > UINT_MAX - range_count)
                return Code::InvalidParameterError;
            auto & file = jobs.emplace_back(std::make_unique<File>());
            file->path = fs::u8path(paths[f]);
            for (unsigned r = 0; r < counts[f]; ++r)
            {
                const unsigned i = range_count++;
                if ((sizes[i] && !dsts[i]) || offsets[i] > INT64_MAX || sizes[i] > INT64_MAX - offsets[i]
                    || sizes[i] > SIZE_MAX - bytes)
                    return Code::InvalidParameterError;
                bytes += sizes[i];
                file->ranges.push_back({submission, f, r, offsets[i], sizes[i], static_cast<char *>(dsts[i])});
            }
        }
        if (!jobs.empty())
        {
            const auto strategy = s.strategy.resolve();
            if (strategy != Code::Success) return strategy;
            const auto count = jobs.size();
            s.submissions.add(submission, range_count, bytes);
            std::lock_guard lock(s.mutex);
            s.pending.splice(s.pending.end(), jobs);
            for (size_t i = 0; i < count; ++i) SubmitThreadpoolWork(s.work.get());
        }
        if (id) *id = submission;
        return Code::Success;
    });
}

int runai_file_streamer_response(void * streamer, Id * id, unsigned * file, unsigned * index, int * done,
                                 unsigned timeout_ms)
{
    return call([&] {
        if (!streamer || !file || !index) return Code::InvalidParameterError;
        auto & s = *static_cast<Streamer *>(streamer);
        std::unique_lock lock(s.mutex);
        auto ready = [&] { return !s.ready.empty(); };
        if (!timeout_ms) s.available.wait(lock, ready);
        else if (!s.available.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) return Code::TimedOut;
        auto r = s.ready.front();
        s.ready.pop_front();
        lock.unlock();
        *file = r.file;
        *index = r.index;
        if (id) *id = r.submission;
        const auto result = s.submissions.consume(r.submission);
        if (done) *done = result.outcome == SubmissionsMgr::Result::Outcome::Completed;
        return r.status;
    });
}

int runai_file_streamer_probe_direct_block_size(void * streamer, const char ** paths, unsigned n, size_t * block)
{
    if (block) *block = 1; // Buffered reads do not constrain the destination address.
    return static_cast<int>(streamer && block && (!n || paths) ? Code::Success : Code::InvalidParameterError);
}

int runai_file_streamer_fs_readers_per_mount(void * streamer, const char ** paths, unsigned n, unsigned * readers)
{
    if (readers) *readers = 1;
    return static_cast<int>(streamer && readers && (!n || paths) ? Code::Success : Code::InvalidParameterError);
}

int runai_file_streamer_list_files(void * streamer, const char * prefix, int recursive,
    const char ** allow, unsigned nallow, const char ** ignore, unsigned nignore,
    RunaiFileStreamerFileListCallback callback, void * data)
{
    return call([&] {
        if (!streamer || !prefix || !callback) return Code::InvalidParameterError;
        const auto code = backend(prefix);
        if (code != Code::Success) return code;
        const auto allowed = patterns(allow, nallow), ignored = patterns(ignore, nignore);
        auto visit = [&](const fs::directory_entry & entry) {
            if (!entry.is_regular_file()) return;
            if (!allowed.empty() || !ignored.empty())
            {
                const auto path = entry.path().generic_wstring();
                auto match = [&](const auto & p) { return matches(path, p); };
                if ((!allowed.empty() && std::none_of(allowed.begin(), allowed.end(), match))
                    || std::any_of(ignored.begin(), ignored.end(), match)) return;
            }
            callback(entry.path().u8string().c_str(), entry.file_size(), data);
        };
        const auto root = fs::u8path(prefix);
        if (recursive) for (const auto & entry : fs::recursive_directory_iterator(root)) visit(entry);
        else for (const auto & entry : fs::directory_iterator(root)) visit(entry);
        return Code::Success;
    });
}
