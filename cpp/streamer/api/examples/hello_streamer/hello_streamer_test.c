/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs the hello_streamer example on files it writes, and checks its exit code: a file of several
// ranges with a partial last one, an empty file, a file smaller than one range, and a missing file.
//
//   hello_streamer_test <path to hello_streamer>

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int failures = 0;

static int write_file(const char * path, size_t size)
{
    FILE * f = fopen(path, "wb");
    size_t i;

    if (f == NULL)
    {
        return -1;
    }
    for (i = 0; i < size; ++i)
    {
        const unsigned char byte = (i * 131 + 7) % 251;
        fputc(byte, f);
    }
    return fclose(f) == 0 ? 0 : -1;
}

static void expect_exit(const char * example, const char * path, const char * range_bytes, int expected)
{
    char command[4096];
    int status;
    int code;

    snprintf(command, sizeof(command), "'%s' '%s' %s", example, path, range_bytes);
    status = system(command);
    code = (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
    if (code != expected)
    {
        printf("FAIL: %s exited %d, expected %d\n", command, code, expected);
        failures += 1;
    }
}

int main(int argc, char ** argv)
{
    const char * dir = getenv("TEST_TMPDIR");
    char multi[2048];
    char empty[2048];
    char small[2048];
    char missing[2048];

    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <path to hello_streamer>\n", argv[0]);
        return 2;
    }
    if (dir == NULL)
    {
        dir = "/tmp";
    }

    snprintf(multi, sizeof(multi), "%s/multi.bin", dir);
    snprintf(empty, sizeof(empty), "%s/empty.bin", dir);
    snprintf(small, sizeof(small), "%s/small.bin", dir);
    snprintf(missing, sizeof(missing), "%s/missing.bin", dir);

    if (write_file(multi, 3 * 1024 * 1024 + 123) != 0 || write_file(empty, 0) != 0 || write_file(small, 100) != 0)
    {
        fprintf(stderr, "cannot write the test files under %s\n", dir);
        return 1;
    }
    remove(missing);

    expect_exit(argv[1], multi, "1048576", 0);  // 4 ranges, the last one 123 bytes
    expect_exit(argv[1], empty, "", 0);         // one zero-sized range
    expect_exit(argv[1], small, "", 0);         // one range, smaller than the default range size
    expect_exit(argv[1], missing, "", 1);

    printf("%s\n", failures == 0 ? "hello_streamer_test OK" : "hello_streamer_test FAILED");
    return failures == 0 ? 0 : 1;
}
