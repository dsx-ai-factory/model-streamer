/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs the hello_streamer example on files it writes in a private directory, and checks its exit code.
//
//   hello_streamer_test <path to hello_streamer>

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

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

// range_bytes NULL runs the example without it, so it uses its default. output, when not NULL, must appear
// in what the example prints to stdout.
static void expect_exit(const char * example, const char * path, const char * range_bytes, int expected,
                        const char * output)
{
    char * argv[4];
    char printed[8192];
    size_t length = 0;
    int pipe_fds[2];
    pid_t pid;
    int status = 0;
    int code = -1;

    argv[0] = (char *)example;
    argv[1] = (char *)path;
    argv[2] = (char *)range_bytes;
    argv[3] = NULL;

    if (pipe(pipe_fds) != 0)
    {
        printf("FAIL: pipe\n");
        failures += 1;
        return;
    }

    fflush(stdout);
    pid = fork();
    if (pid == 0)
    {
        close(pipe_fds[0]);
        dup2(pipe_fds[1], STDOUT_FILENO);
        close(pipe_fds[1]);
        execv(example, argv);
        _exit(127);
    }
    close(pipe_fds[1]);
    for (;;)
    {
        const ssize_t got = read(pipe_fds[0], printed + length, sizeof(printed) - 1 - length);
        if (got <= 0)
        {
            break;
        }
        length += (size_t)got;
    }
    close(pipe_fds[0]);
    printed[length] = '\0';
    fputs(printed, stdout);

    if (pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status))
    {
        code = WEXITSTATUS(status);
    }
    if (code != expected || (output != NULL && strstr(printed, output) == NULL))
    {
        printf("FAIL: %s %s %s exited %d, expected %d%s%s\n", example, path, range_bytes ? range_bytes : "", code,
               expected, output ? " and output containing " : "", output ? output : "");
        failures += 1;
    }
}

int main(int argc, char ** argv)
{
    const char * base = getenv("TEST_TMPDIR");
    char dir[2048];
    char multi[2048 + 32];
    char empty[2048 + 32];
    char small[2048 + 32];
    char sparse[2048 + 32];
    char missing[2048 + 32];

    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <path to hello_streamer>\n", argv[0]);
        return 2;
    }
    if (base == NULL)
    {
        base = "/tmp";
    }

    snprintf(dir, sizeof(dir), "%s/hello_streamer_test.XXXXXX", base);
    if (mkdtemp(dir) == NULL)
    {
        fprintf(stderr, "cannot create a directory under %s\n", base);
        return 1;
    }

    snprintf(multi, sizeof(multi), "%s/multi.bin", dir);
    snprintf(empty, sizeof(empty), "%s/empty.bin", dir);
    snprintf(small, sizeof(small), "%s/small.bin", dir);
    snprintf(sparse, sizeof(sparse), "%s/sparse.bin", dir);
    snprintf(missing, sizeof(missing), "%s/missing.bin", dir);

    if (write_file(multi, 3 * 1024 * 1024 + 123) != 0 || write_file(empty, 0) != 0 || write_file(small, 100) != 0 ||
        write_file(sparse, 0) != 0 || truncate(sparse, 4294967296LL + 1) != 0)
    {
        fprintf(stderr, "cannot write the test files under %s\n", dir);
        failures += 1;
    }
    else
    {
        expect_exit(argv[1], multi, "1048576", 0, " in 4 range(s)"); // the last one 123 bytes
        expect_exit(argv[1], empty, NULL, 0, " in 1 range(s)");      // zero-sized
        expect_exit(argv[1], small, NULL, 0, " in 1 range(s)");      // smaller than the default range size
        expect_exit(argv[1], small, "18446744073709551615", 0, " in 1 range(s)");
        expect_exit(argv[1], sparse, "1", 2, NULL);                  // more than UINT_MAX ranges
        expect_exit(argv[1], small, "-1", 2, NULL);                  // strtoul would wrap this
        expect_exit(argv[1], small, "99999999999999999999999", 2, NULL); // beyond unsigned long
        expect_exit(argv[1], missing, NULL, 1, NULL);
    }

    remove(multi);
    remove(empty);
    remove(small);
    remove(sparse);
    rmdir(dir);

    printf("%s\n", failures == 0 ? "hello_streamer_test OK" : "hello_streamer_test FAILED");
    return failures == 0 ? 0 : 1;
}
