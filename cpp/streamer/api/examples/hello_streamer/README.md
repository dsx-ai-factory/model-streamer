# hello_streamer: the C API in one file

[`main.c`](main.c) reads a file through the public C API of `libstreamer.so` and checks the result:

1. `runai_file_streamer_start` creates a streamer.
2. `runai_file_streamer_request` submits one file, split into ranges of `range_bytes` (default 1 MiB), each with its
   own destination in one buffer. An empty file is sent as one zero-sized range.
3. `runai_file_streamer_response` is called once per range, zero-sized ranges included. Every return code is printed
   with `runai_file_streamer_response_str`.
4. `runai_file_streamer_end` destroys the streamer. The destinations stay allocated until it returns.
5. The bytes are compared with `fread` of the same file.

It exits `0` when every range was read and the bytes match, `1` on an error or a mismatch, and `2` on bad usage.
The rules it follows (one response per range, destination lifetime, `timeout_ms = 0` blocks, not thread safe) are
documented in [`streamer.h`](../../streamer/streamer.h).

## Build, test and run

Run these from `cpp/` in the development container (see the [local development guide](../../../../../docs/local-development.md)).

```bash
bazel test //streamer/api:hello_streamer_test --config=$(uname -m)
```

The test writes a file of four ranges with a short last one, an empty file and a file smaller than one range, runs
the example on each and expects exit code `0`; for a missing file it expects `1`, and for a `range_bytes` that splits
a file into more than `UINT_MAX` ranges it expects `2`.

To run it on a file of your own:

```bash
bazel build //streamer/api:hello_streamer --config=$(uname -m)
head -c 5000000 /dev/urandom > /tmp/hello.bin
./bazel-bin/streamer/api/hello_streamer /tmp/hello.bin 1048576
```

```text
read 5000000 bytes of /tmp/hello.bin in 5 range(s); bytes match fread
```

## Build it outside bazel

A C program needs only the headers under `streamer/api/streamer/`, included as `<streamer/streamer.h>`, and
`libstreamer.so`:

```bash
bazel build //streamer:libstreamer.so --config=$(uname -m)
gcc -std=c99 -Wall -Wextra -Werror -pedantic -I streamer/api \
    streamer/api/examples/hello_streamer/main.c \
    -L bazel-bin/streamer -lstreamer -Wl,-rpath,"$PWD/bazel-bin/streamer" \
    -o /tmp/hello_streamer
/tmp/hello_streamer /tmp/hello.bin
```

The SDK archive has the same layout, `include/streamer/*.h` and `lib/libstreamer.so`, so `-I <sdk>/include` and
`-L <sdk>/lib` take the place of the two bazel paths. That was not tried against a release archive.
