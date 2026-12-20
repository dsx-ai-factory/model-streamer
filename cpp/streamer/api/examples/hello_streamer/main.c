/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

#include <streamer/streamer.h>

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_RANGE_BYTES (1024 * 1024)

static int file_size(const char * path, size_t * size)
{
    FILE * f = fopen(path, "rb");
    long end = -1;

    if (f == NULL)
    {
        return -1;
    }
    if (fseek(f, 0, SEEK_END) == 0)
    {
        end = ftell(f);
    }
    fclose(f);
    if (end < 0)
    {
        return -1;
    }
    *size = (size_t)end;
    return 0;
}

static int read_with_fread(const char * path, unsigned char * dst, size_t size)
{
    FILE * f = fopen(path, "rb");
    size_t got;

    if (f == NULL)
    {
        return -1;
    }
    got = fread(dst, 1, size, f);
    fclose(f);
    return got == size ? 0 : -1;
}

int main(int argc, char ** argv)
{
    const char * path;
    size_t range_bytes = DEFAULT_RANGE_BYTES;
    size_t size = 0;
    unsigned num_ranges;
    unsigned i;
    unsigned char * streamed = NULL;
    unsigned char * expected = NULL;
    size_t * offsets = NULL;
    size_t * sizes = NULL;
    void ** dsts = NULL;
    void * streamer = NULL;
    RunaiFileStreamerSubmissionId submission = 0;
    RunaiFileStreamerDevice host;
    int failed = 0;
    int rc;

    if (argc < 2 || argc > 3)
    {
        fprintf(stderr, "usage: %s <path> [range_bytes]\n", argv[0]);
        return 2;
    }
    path = argv[1];
    if (argc == 3)
    {
        char * end = NULL;
        unsigned long value;
        // strtoul accepts a leading minus sign and wraps the value, so only digits are allowed.
        if (argv[2][0] < '0' || argv[2][0] > '9')
        {
            fprintf(stderr, "range_bytes must be a positive integer\n");
            return 2;
        }
        errno = 0;
        value = strtoul(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || value == 0 || errno == ERANGE)
        {
            fprintf(stderr, "range_bytes must be a positive integer\n");
            return 2;
        }
#if ULONG_MAX > SIZE_MAX
        if (value > SIZE_MAX)
        {
            fprintf(stderr, "range_bytes must be a positive integer\n");
            return 2;
        }
#endif
        range_bytes = (size_t)value;
    }

    if (file_size(path, &size) != 0)
    {
        fprintf(stderr, "cannot read the size of %s\n", path);
        return 1;
    }

    // An empty file is still sent as one zero-sized range, to show that it gets a response too.
    if (size == 0)
    {
        num_ranges = 1;
    }
    else
    {
        const size_t count = size / range_bytes + (size % range_bytes != 0);
        if (count > UINT_MAX)
        {
            fprintf(stderr, "range_bytes %lu splits %s into more than %u ranges\n",
                    (unsigned long)range_bytes, path, UINT_MAX);
            return 2;
        }
        num_ranges = (unsigned)count;
    }

    // One extra byte so that an empty file still gets valid, distinct buffers.
    streamed = malloc(size + 1);
    expected = malloc(size + 1);
    offsets = malloc(num_ranges * sizeof(*offsets));
    sizes = malloc(num_ranges * sizeof(*sizes));
    dsts = malloc(num_ranges * sizeof(*dsts));
    if (streamed == NULL || expected == NULL || offsets == NULL || sizes == NULL || dsts == NULL)
    {
        fprintf(stderr, "out of memory\n");
        failed = 1;
        goto out;
    }

    for (i = 0; i < num_ranges; ++i)
    {
        offsets[i] = (size_t)i * range_bytes;
        sizes[i] = size - offsets[i] < range_bytes ? size - offsets[i] : range_bytes;
        dsts[i] = streamed + offsets[i];
    }

    rc = runai_file_streamer_start(&streamer);
    if (rc != RUNAI_FILE_STREAMER_RESPONSE_SUCCESS)
    {
        fprintf(stderr, "runai_file_streamer_start: %s\n", runai_file_streamer_response_str(rc));
        failed = 1;
        goto out;
    }

    host.type = RUNAI_FILE_STREAMER_DEVICE_CPU;
    host.id = 0;
    rc = runai_file_streamer_request(streamer, &submission, 1, &path, &num_ranges, offsets, sizes, dsts, host);
    if (rc != RUNAI_FILE_STREAMER_RESPONSE_SUCCESS)
    {
        fprintf(stderr, "runai_file_streamer_request: %s\n", runai_file_streamer_response_str(rc));
        failed = 1;
        goto out;
    }

    // Exactly one response per range, zero-sized ranges included. Keep reading after a per-range
    // error, so that no range is still being written when runai_file_streamer_end runs. UnknownError
    // aborts the whole load and may leave responses undelivered, so it ends the loop like teardown;
    // the destinations stay allocated until after runai_file_streamer_end.
    for (i = 0; i < num_ranges; ++i)
    {
        RunaiFileStreamerSubmissionId id = 0;
        unsigned file_index = 0;
        unsigned range_index = 0;
        int done = 0;

        rc = runai_file_streamer_response(streamer, &id, &file_index, &range_index, &done, 0);
        if (rc == RUNAI_FILE_STREAMER_RESPONSE_FINISHED_ERROR)
        {
            fprintf(stderr, "streamer finished with %u of %u responses\n", i, num_ranges);
            failed = 1;
            break;
        }
        if (rc == RUNAI_FILE_STREAMER_RESPONSE_UNKNOWN_ERROR)
        {
            fprintf(stderr, "range %u of %s: %s; stopping\n", range_index, path,
                    runai_file_streamer_response_str(rc));
            failed = 1;
            break;
        }
        if (rc != RUNAI_FILE_STREAMER_RESPONSE_SUCCESS)
        {
            fprintf(stderr, "range %u of %s: %s\n", range_index, path, runai_file_streamer_response_str(rc));
            failed = 1;
        }
        if (id != submission || file_index != 0 || range_index >= num_ranges)
        {
            fprintf(stderr, "unexpected response: submission %lu, file %u, range %u\n",
                    (unsigned long)id, file_index, range_index);
            failed = 1;
        }
    }

    if (!failed)
    {
        if (read_with_fread(path, expected, size) != 0)
        {
            fprintf(stderr, "fread of %s failed\n", path);
            failed = 1;
        }
        else if (memcmp(streamed, expected, size) != 0)
        {
            fprintf(stderr, "the streamed bytes differ from fread\n");
            failed = 1;
        }
    }

out:
    // Every destination must stay valid until this returns.
    if (streamer != NULL)
    {
        runai_file_streamer_end(streamer);
    }
    if (!failed)
    {
        printf("read %lu bytes of %s in %u range(s); bytes match fread\n", (unsigned long)size, path, num_ranges);
    }
    free(dsts);
    free(sizes);
    free(offsets);
    free(expected);
    free(streamed);
    return failed ? 1 : 0;
}
