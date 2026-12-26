## Troubleshooting

This page starts from the text of an error and goes to its cause and the setting to change. Find the message in your
exception or log, then read its entry.

- [Turn on the logs](#turn-on-the-logs)
- [Read the log of a load](#read-the-log-of-a-load)
- [How a native error reaches Python](#how-a-native-error-reaches-python)
- [File access error](#file-access-error)
- [Every native message](#every-native-message)
- [Messages raised by the Python package](#messages-raised-by-the-python-package)
- [Memory](#memory)
- [Slower than the benchmarks](#slower-than-the-benchmarks)

### Turn on the logs

| Variable | What it does |
|---|---|
| `RUNAI_STREAMER_LOG_TO_STDERR=1` | Prints the native library's log to stderr. It also gives the Python package's logger its own stderr handler; without it, the Python INFO lines go only where the host application's logging sends them, and with no logging configured they are not printed. |
| `RUNAI_STREAMER_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. The native library defaults to `WARNING` and the Python package to `INFO`. `SPAM` gives the native library's most detailed log and sets the Python package to `DEBUG`. For a level it does not know, the Python package logs an error and uses `INFO`. |
| `RUNAI_STREAMER_LOG_FILE=<path>` | Appends the native library's log to a file, with or without `RUNAI_STREAMER_LOG_TO_STDERR`. |
| `RUNAI_STREAMER_S3_TRACE=1` | Turns on the AWS C++ SDK trace for S3. It is written to a file named `aws_sdk_<YYYY-MM-DD-HH>.log` in the current working directory of the process, not to stderr. For GCS the same variable prints the google-cloud-cpp trace to stderr (see [GCS troubleshooting](usage.md#troubleshooting)). |

Start with:

```bash
RUNAI_STREAMER_LOG_TO_STDERR=1 RUNAI_STREAMER_LOG_LEVEL=DEBUG python3 your_script.py
```

For an S3 failure, add `RUNAI_STREAMER_S3_TRACE=1` and look for the trace file in the directory the process runs in.
The trace is verbose; turn it on only to diagnose a failure.

### Read the log of a load

With `RUNAI_STREAMER_LOG_TO_STDERR=1` and the default levels, a load that works prints two lines from the Python
package:

```text
[RunAI Streamer] Rank 0: CPU ring 3 x 1.0 MiB = 3.0 MiB for 2.0 MiB in 2 file(s)
[RunAI Streamer] Overall time to stream 2.0 MiB of all files to cpu: 0.01s, 381.0 MiB/s
```

The first is the host memory the streamer uses for the load: the number of buffers, the size of each, their total,
and the bytes of tensors requested. The second is the time from the first read until the caller has taken the last
tensor, and the throughput over that time. It includes what the caller does with each tensor before asking for the
next, so a slow loop body lowers it. With
`RUNAI_STREAMER_LOG_LEVEL=INFO` the native library adds, among others:

```text
Filesystem strategy: io_uring_direct (from 'io_uring_direct,libaio_direct,sync_buffered')
Submission 3 completed: 1.05 MB in 1 ms, 1.05 GB/s
```

The strategy line says which file system reader was chosen (see
[RUNAI_STREAMER_FS_STRATEGY](env-vars.md#runai_streamer_fs_strategy)). Each `Submission N completed` line is one
request: a load makes one for the safetensors header sizes, one for the headers, then one per filled buffer. Its time
runs from the submission until Python takes the request's last response, so a slow caller lowers it too: it measures
submission to consumption, not the storage alone.

### How a native error reaches Python

An error from the native library is raised as a `ValueError` whose text ends with the native message as a bytes
literal:

```text
ValueError: Could not receive response from libstreamer due to: b'File access error'
ValueError: Could not send runai_request to libstreamer due to: b'Increase process fd limit or decrease the concurrency level. ...'
```

`Could not receive response` means a read failed. `Could not send runai_request` means the library refused the
request before reading. The message between the quotes is the one to look up in
[Every native message](#every-native-message). The log line just before it, at `ERROR`, names the file and usually the
reason, for example:

```text
Failed to open /tmp/missing.safetensors : No such file or directory
Failed to read from file /tmp/missing.safetensors ; error:  response code: File access error
```

### File access error

`File access error` means the storage refused or failed a read. It is the same message for a local file and for object
storage, so the log says which.

1. Run again with `RUNAI_STREAMER_LOG_TO_STDERR=1 RUNAI_STREAMER_LOG_LEVEL=DEBUG`.
2. For a local file, find `Failed to access file <path> : <reason>` from the synchronous reader (`sync_buffered`,
   and any file the strategy sends to it), or `Failed to open <path> : <reason>` from the asynchronous readers
   (`io_uring` and `libaio`). A missing file and a directory both give `File access error`.
3. For S3, find the line `Failed to download s3 object of request`. It has the exception name, the message from the
   server and `http_status`:

   ```text
   Failed to download s3 object of request 1 NoSuchKey: The specified key does not exist. (http_status=404, error_type=142, retryable=false)
   ```

4. For GCS, find the line `Failed to read gs://<bucket>/<object> range [<start>, <end>) of request <n>: <status>`.
   The status is the one the GCS client returned, and the line ends with the credentials it used. See
   [Streaming from Google cloud storage](usage.md#streaming-from-google-cloud-storage) for where the credentials come
   from.
5. For S3, look up `http_status` below.

| `http_status` and exception | Cause | What to check |
|---|---|---|
| `404` `NoSuchKey` or `NoSuchBucket` | The bucket or key in the path does not exist at the endpoint the streamer used. | The path, and the endpoint: at `DEBUG` the line `Using environment variable endpoint <url>` shows which one was used. |
| `403` `InvalidAccessKeyId`, `SignatureDoesNotMatch` or `AccessDenied` | The credentials are wrong or missing, or valid credentials lack permission. `AccessDenied` is what SeaweedFS answered when no credentials were set; AWS also returns it when an IAM policy or the bucket policy denies the read. | Set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` for temporary credentials from STS, as environment variables of the process that streams (#28). If the credentials are only reachable through boto3, for example an SSO or `credential_process` profile, set `RUNAI_STREAMER_NO_BOTO3_SESSION=0` (see [S3 authentication](usage.md#s3-authentication)). If the same credentials can authenticate, check that the principal's IAM policy allows `s3:GetObject` on the objects and `s3:ListBucket` on the bucket, and that the bucket policy does not deny either. Without `s3:ListBucket`, AWS answers a missing key with `403` instead of `404`, and listing a directory fails. |
| `403` from AWS when you meant another store | The requests went to AWS instead of your endpoint. | Set `AWS_ENDPOINT_URL`, or `AWS_ENDPOINT_URL_S3` when other AWS services must keep their own endpoint. In #39 the trace showed `Endpoint rules engine evaluated the endpoint: https://s3.us-east-1.amazonaws.com/...`; search the trace for `evaluated the endpoint`. The variable used in #39, `RUNAI_STREAMER_S3_ENDPOINT`, is no longer read. In #46 a global `AWS_ENDPOINT_URL` also redirected the STS call that gets web-identity credentials; `AWS_ENDPOINT_URL_S3` alone avoids that. |
| `-1` with `socket connection refused` | Nothing listens at the endpoint's host and port. | The endpoint URL, its port, and `http` against `https`. |
| `400` | The store rejected the request. In #46 and #69 the trace showed `Incoming response status: 400 (Bad Request)` and the cause was not found; the maintainers pointed at the storage backend. | Run with `RUNAI_STREAMER_S3_TRACE=1` and read the request and response in the trace. For an S3-compatible store, try the other addressing style: `RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0` sends path-style requests and `1`, the default, virtual-hosted ones (see [S3 compatible storage](usage.md#streaming-from-s3-compatible-storage)). In #81 the suggestion was to leave it at the default for a store whose own examples use virtual-hosted requests. |
| Timeouts, `5xx`, `408` and `429` | A transient failure that the AWS SDK's own retries did not get past. | Set [`RUNAI_STREAMER_S3_TIMEOUT`](env-vars.md#runai_streamer_s3_timeout) above `0` (default `0`) to retry the failed chunk for up to that many seconds. With it set, these failures are logged at `DEBUG` with `retryable=true`, including the last one, so at the default level only the `Failed to read from file` line shows. |

Other causes found in closed "File access error" issues:

- **CA bundle.** In #46 the store used a private certificate authority, set as `ca_bundle` in `~/.aws/config`. The
  streamer reads `AWS_CA_BUNDLE`, and the `ca_bundle` setting of the active profile when `AWS_CA_BUNDLE` is unset. A
  path that does not exist fails with `CA bundle file not found` and the log line `CA cert file not found: <path>`.
- **Connections closed by the store** (#55). An S3-compatible server (VersityGW) ran with HTTP keep-alive turned off,
  and the AWS SDK treated the closed connections as errors. Turning keep-alive on in the server fixed it. The same
  report found a server (s3proxy) that does not compute ETags for files served from disk.
- **Range header.** In #81 the store answered a range request with a `Content-Range` header the AWS SDK does not
  accept (`bytes=0-7/...` instead of `bytes 0-7/...`), reported as aws/aws-sdk-cpp#3490. The store fixed it. A range
  bug in the streamer was fixed in #82 at the same time.

These causes come from older versions. Check each setting against [the environment variables](env-vars.md).

### Every native message

All 29 messages of `cpp/common/response_code/response_code.cc`, in code order. "Seen from Python" says whether a
`SafetensorsStreamer` load can raise it.

| Code | Message | Seen from Python | Cause | First thing to try |
|---|---|---|---|---|
| 0 | `Request sent successfuly` | No | Success. | - |
| 1 | `Finished all responses` | No | Every response was consumed; the Python package treats it as the end of the stream. | - |
| 2 | `File access error` | Yes | The storage refused or failed a read. | [File access error](#file-access-error). |
| 3 | `End of file reached` | Yes | The file is shorter than a read: an empty file, or a file that is not safetensors. The log says `Read returned no further bytes at offset <n> with <m> still owed`. | Check the file. A safetensors file starts with an 8-byte header length. |
| 4 | `S3 not supported` | Yes | `libstreamers3.so` could not be loaded. The log says `Failed loading dylib 'libstreamers3.so' (<reason>)`. | `pip install runai-model-streamer-s3` at the same version as `runai-model-streamer`. The reason in the log names a missing file or symbol. |
| 5 | `GLIBC version should be at least 2.28` | Yes, from an object storage plugin | The host's glibc is older than 2.28. | A host or image with glibc 2.28 or newer. |
| 6 | `Increase process fd limit or decrease the concurrency level. Recommended value for the streamer alone is the concurrency multiplied by 64, in addition to your application fd usage` | Yes, object storage | The hard file descriptor limit is below 64 per object storage worker. The log says `Insufficient file descriptors limit <n> for concurrency level <c> ; increase fd limit to <m> or higher`. | Raise `ulimit -n`, or lower [`RUNAI_STREAMER_OBJ_CONCURRENCY`](env-vars.md#runai_streamer_obj_concurrency). |
| 7 | `Invalid request parameters` | Yes | A setting or argument the library rejects. A value of `RUNAI_STREAMER_FS_STRATEGY` that is not a strategy name gives this. | The `ERROR` line before it names the parameter. |
| 8 | `Empty request parameters` | No | The library skips empty work before it reaches the reader. | - |
| 9 | `Streamer is handling previous request` | No | Not returned by the current code. | - |
| 10 | `CA bundle file not found` | Yes | `AWS_CA_BUNDLE`, or `ca_bundle` in the AWS profile, names a file that does not exist. | Fix the path. |
| 11 | `Unknown Error` | Yes | A failure inside the streamer. Responses already received cannot be trusted. | The `ERROR` lines before it. Open an issue with them. |
| 12 | `Error loading object storage plugin. The plugin and core versions must match.` | Yes | The plugin loaded but is missing a function the core library needs. The log says `Object storage plugin is missing required symbol '<name>'`. | Install the core package and the plugin package at the same version. |
| 13 | `GCS not supported` | Yes | `libstreamergcs.so` could not be loaded. | `pip install runai-model-streamer-gcs` at the same version. |
| 14 | `Azure Blob not supported` | Yes | `libstreamerazure.so` could not be loaded. | `pip install runai-model-streamer-azure` at the same version. |
| 15 | `Object storage returned an unexpected number of bytes for the requested range (truncated or over-length response)` | Yes | The store returned more or fewer bytes than the range asked for. The log says `Async read chunk of request <n> returned <a> bytes, expected <b>`. | The object size and the store; run with `RUNAI_STREAMER_S3_TRACE=1`. |
| 16 | `Timed out waiting for a response` | No | Only a caller of the C API that passes a timeout gets it. The Python package waits without a timeout. | - |
| 17 | `Streamer is locked to a single object-storage backend (S3/GCS/Azure); mixing object-storage backends in one streamer or submission is not supported` | Yes | One streamer was used for two object storage types, for example S3 in one `stream_files` call and GCS in the next. | Use one `SafetensorsStreamer` per storage type. |
| 18 | `Credentials were already set to a different value; create a new streamer to use different credentials` | Not reproduced | A second, different set of credentials on one streamer. Two `stream_files` calls with different `S3Credentials` on one `SafetensorsStreamer` did not raise it. | Use a new streamer for other credentials. |
| 19 | `Retryable object storage file access error` | No | Used inside the library to schedule a retry. When the retries run out it is reported as `File access error`. | - |
| 20 | `The filesystem read strategy was already set to a different value; set RUNAI_STREAMER_FS_STRATEGY, or call runai_file_streamer_set_fs_strategy, once before the first request` | No | The Python package never sets the strategy through the C API; it is read from `RUNAI_STREAMER_FS_STRATEGY` once. | - |
| 21 | `None of the filesystem read strategies in the list can be served on this host; add sync_buffered to the list to allow the synchronous reader` | Yes | `RUNAI_STREAMER_FS_STRATEGY` lists only readers this host or mount cannot use. | Add `sync_buffered` to the end of the list. |
| 22 | `The asynchronous filesystem reader for this mount failed and will not be used again; the storage itself is healthy, and re-requesting these ranges reads them through the synchronous reader` | Yes | io_uring or libaio returned an error on this mount. The errno is in the log. | Load again. If it recurs on that mount, set `RUNAI_STREAMER_FS_STRATEGY=sync_buffered`. |
| 23 | `The requested device type is not supported by this build of the streamer; only RUNAI_FILE_STREAMER_DEVICE_CPU can be read into` | Only with a device destination | A device type the library was not built for. | Stream to `cpu`, or use a build with CUDA. |
| 24 | `No usable device is present: the device driver could not be loaded, or it reports no devices` | Only with a device destination | The device driver could not be loaded, or there is no device. | `nvidia-smi` in the same container. |
| 25 | `There is no device with the requested ordinal` | Only with a device destination | `device="cuda:N"` with no device `N`. | The device index and `CUDA_VISIBLE_DEVICES`. |
| 26 | `An allocation on the device path was refused - device memory, or host memory to be pinned; ask for less, or release what is already held` | Only with a device destination | Out of device memory, or host memory that could not be pinned. | Free memory, or lower [`RUNAI_STREAMER_DEVICE_MEMORY_LIMIT`](env-vars.md#runai_streamer_device_memory_limit). |
| 27 | `The transfer to the device failed; these ranges were not written and the destination is unchanged` | Only with a device destination | The copy to the device failed. The driver's code is in the log. | The `ERROR` lines before it. |
| 28 | `The device driver failed; the driver and the installed libraries do not agree, or the context is gone` | Only with a device destination | The driver and the installed libraries do not agree, or the context is gone. | The driver and CUDA versions. |

### Messages raised by the Python package

These come from the Python package before or after the native read, not from the table above.

| Message | Cause | First thing to try |
|---|---|---|
| `Corrupted File: '<path>' is truncated - header declares <n> total bytes but the file is only <m> bytes.` | The file is shorter than its header says: an interrupted download or copy. | Download the file again. |
| `Corrupted File: Header in <path> is not valid UTF-8.` / `... is not valid JSON. ...` | The header is not a safetensors header. | Check that the file is safetensors. |
| `Memory limit supplied: <n> cannot be smaller than: <m>` | `RUNAI_STREAMER_MEMORY_LIMIT` is below the largest read, here the largest tensor or header. | Raise it, or use `0` for one buffer the size of the largest tensor (see [CPU Memory Capping](usage.md#cpu-memory-capping)). |
| `cannot start a new stream while <n> submission(s) and <m> response(s) are still live from the previous one - consume or close get_chunks() before calling stream_files again` | `stream_files` was called again before the generator of the previous call (`get_tensors()` or `get_chunks()`) finished. Taking the last tensor is not enough: the previous call is only cleared when the generator is resumed after it, or closed. | Iterate the previous generator to its end, or call its `close()`, before the next `stream_files`. `close()` clears only a generator that has started; if the previous one was never iterated, consume it or use a new streamer. |
| `Cannot stream files from multiple source types in parallel` | One `stream_files` call mixed local paths with object storage, or two object storage types. | One call per storage type, and a separate `SafetensorsStreamer` for each object storage type: a streamer that has read from one object storage type fails on another (code 17 above). |
| `tensor_names must be a collection of names, not a single str` | `tensor_names` was one name, such as `"weight"`, which would otherwise match names by substring. | Pass a set or list, such as `{"weight"}`. |
| `tensor_names must not be empty - pass None to load every tensor` | `tensor_names` was an empty list or set. | Pass `None` to load every tensor, or the names you need. |
| `tensor_names not found in checkpoint: [...]` | A requested name is in none of the files. | See [Loading a subset of tensors](usage.md#loading-a-subset-of-tensors-tensor_names). |
| `tensor_names requested tensors that appear in more than one file: [...]` | A requested name is in two or more of the files. | Pass only the files that hold the copy you want. |

### Memory

**Process memory stays high while tensors are held** (#45). Under the default `owned=True` a tensor the streamer
yielded belongs to the caller, and the memory behind it is freed when the caller drops it, not when the streamer
closes. Holding the tensors of a whole model therefore keeps the model in host memory. `RUNAI_STREAMER_MEMORY_LIMIT`
bounds only the buffers the streamer has not yet handed over. See [CPU Memory Capping](usage.md#cpu-memory-capping)
and [RUNAI_STREAMER_MEMORY_LIMIT](env-vars.md#runai_streamer_memory_limit), which also covers the limit under
distributed streaming and in containers.

**Memory above `RUNAI_STREAMER_MEMORY_LIMIT` when reading object storage** (#68). The limit covers the streamer's
buffers. In #68 the maintainers explained that the S3 SDK clients and libcurl use memory of their own, which grows
with the number of clients and is not limited by the streamer; lowering
[`RUNAI_STREAMER_OBJ_CONCURRENCY`](env-vars.md#runai_streamer_obj_concurrency) lowers it. This was not measured again
for this page.

### Slower than the benchmarks

#13, #31 and #67 asked why a load was slower than the published numbers. The answers in those issues:

- The [benchmarks](benchmarks.md) list the hardware, storage and settings used; compare them with yours, in particular
  the network bandwidth to object storage (#13).
- Pass all the files of a model to one `stream_files()` call, which reads them in parallel (#67, see
  [Streaming from multiple files](usage.md#streaming-from-multiple-files)).
- When many processes load the same model from object storage, use
  [distributed streaming](usage.md#distributed-streaming) so each one reads only a part and the parts are shared
  (#31).
- The number of concurrent reads is set by [`RUNAI_STREAMER_FS_QUEUE_DEPTH`](env-vars.md#runai_streamer_fs_queue_depth)
  for a file system and [`RUNAI_STREAMER_OBJ_CONCURRENCY`](env-vars.md#runai_streamer_obj_concurrency) for object
  storage.

`benchmarks/bench.py` measures a load as a share of what the hardware can do; see the
[benchmarks README](../../benchmarks/README.md).
