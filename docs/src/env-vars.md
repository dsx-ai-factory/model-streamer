## Environment Variables

### RUNAI_STREAMER_CONCURRENCY

Controls the level of concurrency reading tensors into the CPU buffer.

This variable is now a fallback for both backends. It supplies `RUNAI_STREAMER_OBJ_CONCURRENCY` for
object storage, and `RUNAI_STREAMER_FS_QUEUE_DEPTH` for the file system, in each case only when that
variable is unset. 

#### Values accepted

Positive integer value, at most 1024. A larger value is capped, with a warning.

#### Default value

See `RUNAI_STREAMER_OBJ_CONCURRENCY` and `RUNAI_STREAMER_FS_QUEUE_DEPTH` - each backend keeps its own
default when nothing is set.

### RUNAI_STREAMER_OBJ_CONCURRENCY

Since version 0.17.0

Controls how much object-storage work runs at once.

Each unit is one client. For S3 a client targets 10 gigabits per second, so a concurrency of 8 targets
80 across the process.

When this variable is unset, `RUNAI_STREAMER_CONCURRENCY` supplies the value if it is set.

#### Values accepted

Positive integer value, at most 1024. A larger value is capped, with a warning.

#### Default value

8

### RUNAI_STREAMER_FS_STRATEGY

Since version 0.17.0

Chooses how files are read from a file system: an ordered list of readers, best first. Object
storage reads do not use it. The streamer uses the first reader this host can serve. It decides once,
on its first file system read, and logs the choice at `INFO` along with the reason each earlier entry
was passed over (set `RUNAI_STREAMER_LOG_TO_STDERR=1` and `RUNAI_STREAMER_LOG_LEVEL=INFO` to see
it).

| Name | How it reads |
|---|---|
| `io_uring_direct` | `io_uring`, with `O_DIRECT` |
| `io_uring_buffered` | `io_uring`, through the page cache |
| `libaio_direct` | Linux AIO (`libaio`), with `O_DIRECT` |
| `sync_buffered` | A pool of threads making ordinary reads through the page cache. `RUNAI_STREAMER_FS_QUEUE_DEPTH` sets the thread count |

Direct reads bypass the page cache. To read through it, for example so that a second load of the
same model can be served from memory, put `io_uring_buffered` or `sync_buffered` first:

```
RUNAI_STREAMER_FS_STRATEGY=sync_buffered                       # the reader used before 0.17.0
RUNAI_STREAMER_FS_STRATEGY="io_uring_buffered,sync_buffered"   # asynchronous, through the page cache
```

`io_uring` and `libaio` are probed rather than assumed: a container's seccomp profile can block
`io_uring` on a kernel that has it, and a busy node can run out of AIO contexts. `sync_buffered`
needs nothing, so a list that ends with it always resolves. A list with no entry this host can serve
fails the load instead of falling back to a reader it does not name.

A direct reader still decides file by file. Under `io_uring_direct`, a file whose mount refuses
`O_DIRECT`, or whose offsets do not line up with its destination, is read through the page cache on
the same ring. `libaio` has no asynchronous buffered mode, so under `libaio_direct` such a file goes
to the synchronous reader. Files on memory-backed mounts (`tmpfs`, `ramfs`) always go to the
synchronous reader.

A C or C++ program can set the list for one streamer with `runai_file_streamer_set_fs_strategy()`,
which takes precedence over this variable when it is called before the streamer's first file system
read. The list is set once per streamer: after a successful call, or after a first read that parsed
its list, a call with a valid list that differs returns
`RUNAI_FILE_STREAMER_RESPONSE_FS_STRATEGY_CONFLICT` and changes nothing. A string that does not parse
returns `RUNAI_FILE_STREAMER_RESPONSE_INVALID_PARAMETER_ERROR`. The strings are compared as written,
so the same list with different spacing is a different string. Use a new streamer for a different
list.

#### Values accepted

A comma separated list of `io_uring_direct`, `io_uring_buffered`, `libaio_direct` and
`sync_buffered`. An unknown name, a name given twice or an empty entry is an error.

#### Default value

`io_uring_direct,libaio_direct,sync_buffered`

### RUNAI_STREAMER_FS_QUEUE_DEPTH

Since version 0.17.0

Controls how many file system reads are in flight at once.

For the asynchronous readers the value is for the NODE, not for one process. Each streamer process
divides it by `RUNAI_STREAMER_PROCESS_GROUP_SIZE`, the process group size described below, and
drops any remainder. For a mount read by one reader, the storage then sees about the value you set,
as long as each process's share stays between 3 and 1024 (see the bounds below): a depth of 64 is 64
reads in flight with one process, and 8 in each of eight.

The value is the budget of one engine. Mounts that share an engine share it, and each further engine
has a budget of its own. Mounts that differ in whether they register buffers or issue direct reads
asynchronously never share an engine. By default NFS mounts do not register buffers, so an NFS mount
and a local one at the same depth get an engine each, even with `RUNAI_STREAMER_FS_MAX_ENGINES` at 1.
That variable sets how many engines serve the mounts that agree on the depth, on buffer registration
and on direct reads. Several readers per mount split the budget between them, as
`RUNAI_STREAMER_FS_WORKERS_PER_MOUNT` describes.

The Python SDK writes `RUNAI_STREAMER_PROCESS_GROUP_SIZE` unless the variable is already set.
`SafetensorsStreamer` does it when a load is distributed (`is_distributed=True`).
`DistributedStreamer.stream_files` does it by default, and skips it only for `discover_ranks=False`
on a load that is not distributed. The value is the number of ranks of the current PyTorch process
group that report the same host name, not every streamer process on the node, so two independent jobs
on one node each divide the depth by their own count and the node sees the sum of their budgets. It
stays set for the rest of the process. When nothing has set it, it reads as 1, and each process uses
the whole value. To share one budget between processes the SDK does not count together, such as
processes that stream without `is_distributed` or jobs that do not share a process group, set it to
their number. The same variable also divides `RUNAI_STREAMER_FS_WORKERS_PER_MOUNT` and the Azure Blob
Storage concurrency per client.

Set it before the first load. A reader takes its share when it gets its first workload, and a mount
keeps its engine for the life of the streamer, so a value that is set or changed later does not resize
the readers that exist. That includes a distributed load that follows a plain one on the same
streamer. Start a new streamer to apply it.

#### Values accepted

A positive integer, optionally followed by per-filesystem-type overrides:

```
RUNAI_STREAMER_FS_QUEUE_DEPTH=64                           # every mount
RUNAI_STREAMER_FS_QUEUE_DEPTH="64,nfs=32"                  # 32 on NFS, 64 elsewhere
RUNAI_STREAMER_FS_QUEUE_DEPTH="64,nfs=32,virtiofs=128"     # and 128 on virtiofs
```

The leading value is the default and is mandatory.
A type key matches as a prefix, so `nfs` covers both `nfs` and `nfs4`. Where two keys both match, the first one written wins.

Each asynchronous reader runs at its share of the value, never below 3 and never above 1024. A smaller
share is raised to 3 and a larger one is cut to 1024, each with a warning. A value below 3 is raised
even with one process, and a depth of 8 over 64 processes runs at 3 in each, which is 192 reads in
flight on the node rather than 8. The bounds apply to each reader after the division between the
readers of a mount and between the processes, so 16384 over eight processes is cut to 1024 in
each, and a mount with several readers can run above 1024 in all.

The leading value is also the thread count for `sync_buffered`. There it is not divided between the
processes: each process runs that many threads, capped at 1024 with a warning.

The type is the filesystem name reported by `/proc/self/mountinfo` for that mount - for example `ext4`,
`xfs`, `nfs`, `nfs4`, `virtiofs`, `overlay`. You can read the names on your own machine with:

```
findmnt -no FSTYPE /path/to/model
```

#### Default value

64 for the asynchronous readers, shared by the processes on the node

16 for `sync_buffered`, for each process

### RUNAI_STREAMER_FS_MAX_ENGINES

Since version 0.17.0

Controls how many asynchronous engines are built for each queue depth. An engine reads its mounts on
its own thread.

Every depth in `RUNAI_STREAMER_FS_QUEUE_DEPTH` gets an engine, so this variable is not needed to make
a per-filesystem-type depth work. Raise it to separate mounts that read at the same depth: above the
limit they share an engine, and a slow mount then delays the mounts sharing it.

Not used by `sync_buffered`, which serves all mounts from a single shared pool.

#### Values accepted

Positive integer, at most 1024. A larger value is capped, with a warning.

#### Default value

1

### RUNAI_STREAMER_FS_DIRECT_ASYNC

Whether `io_uring_direct` hands direct reads to the kernel's io-wq workers (`IOSQE_ASYNC`) on mounts
backed by a block device (local NVMe, RAID, EBS and other block volumes). This speeds up loads into
newly allocated host memory.

Set to `0` to issue every direct read inline, as before. Buffered reads and `libaio_direct` are not
affected.

#### Values accepted

Boolean: `1` or `0`

#### Default value

`1`

### RUNAI_STREAMER_FS_WORKERS_PER_MOUNT

Since version 0.18.0

Controls how many asynchronous readers serve each mount. A reader is a thread with its own queue.

One mount, one reader, is the default. Storage that answers many requests at once - a scale-out
filer, or a striped local array - can be read faster by several readers than by one, because a
single reader can only have its own queue's worth of requests outstanding.

The value is for the NODE, not for one process, and is divided between the streamer processes on
it the same way `RUNAI_STREAMER_FS_QUEUE_DEPTH` is. Eight readers over eight processes is one each;
over two processes it is four each.

The division drops a remainder. Each process gets the whole part of the share, so the mount is read
by that number times the processes on the node: twelve readers over eight processes is one each, and
the mount is read by eight, not twelve. A process never gets fewer than one reader, so asking for
fewer readers than there are processes also gives one each. The streamer warns whenever the mount
ends up with a number other than the one asked for.

The mount's queue depth from `RUNAI_STREAMER_FS_QUEUE_DEPTH` is SHARED between its readers, not
given to each: four readers on a depth of 64 run at 16 each. The division drops a remainder here
too, without a warning: eight readers on a depth of 60 run at 7 each, so the mount runs at 56. The
reads in flight for the mount are then about what they were; they are issued from more threads. Each
reader costs a thread and its own staging memory, so raising this is not free.

A reader never runs below a depth of 3. When the readers asked for would need more than the mount's
depth, the mount is read by fewer of them instead, and the streamer warns: eight readers on a depth
of 4 is one reader at depth 4. Raise `RUNAI_STREAMER_FS_QUEUE_DEPTH` to use more readers.

Not used by `sync_buffered`, which serves all mounts from a single shared pool.

#### Values accepted

Positive integer, at most 64. A larger value is capped, with a warning. Zero is read as one.

#### Default value

1

### RUNAI_STREAMER_CHUNK_BYTESIZE

Controls the size of each read in two places:

- Object storage: the size of each chunk requested from the store.
- File systems: the most each thread of the synchronous reader reads with one call. That is every
  read under `sync_buffered`, and the files the asynchronous readers pass to it (see
  `RUNAI_STREAMER_FS_STRATEGY`).

The asynchronous readers (`io_uring_direct`, `io_uring_buffered`, `libaio_direct`) read in chunks of
`RUNAI_STREAMER_FS_CHUNK_BYTESIZE` instead.

A value set here applies to both places, and a value below the minimum of either is raised to it
there.

#### Values accepted

Positive integer value

> [!NOTE]
> For the synchronous file system reader the minimum size is 2097152 (=2MiB)
>
> When reading from object store the minimum size is 5242880 (=5MiB)

#### Default value

2097152 (=2MiB) for the synchronous file system reader

8388608 (=8MiB) when reading from object store e.g. S3

### RUNAI_STREAMER_FS_CHUNK_BYTESIZE

Since version 0.17.0

The size of the chunks the asynchronous file system readers (`io_uring_direct`,
`io_uring_buffered`, `libaio_direct`) read. A direct read is rounded out to the mount's block
boundaries, so it can be slightly larger than its chunk. `RUNAI_STREAMER_FS_QUEUE_DEPTH` counts
reads, not bytes, so a larger chunk puts more bytes in flight at the same depth. When the
destination is GPU memory, this also sizes each pinned staging buffer the reads land in.

The synchronous reader's read size is `RUNAI_STREAMER_CHUNK_BYTESIZE`.

#### Values accepted

Positive integer value, in bytes. A value above the kernel's limit for a single read, just under
2 GiB, is capped, with a warning.

#### Default value

8388608 (=8MiB)

### RUNAI_STREAMER_FS_REGISTER_BUFFERS

Since version 0.17.0

Whether the `io_uring` readers register their pinned staging buffers with the kernel, so that a read
into them needs no per-read page mapping. Only reads into GPU memory go through staging buffers, so
reads into host memory are not affected. Neither are `libaio_direct` and `sync_buffered`, which do
not register. The saving is CPU time, not bandwidth.

Registration never costs a read: where the kernel does not support it or refuses it, for example
because of `RLIMIT_MEMLOCK`, the read is made the ordinary way.

This switch covers every mount. `RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS` turns registration off for
some file system types only.

#### Values accepted

Boolean: `1` or `0`

#### Default value

`1`

### RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS

Since version 0.17.0

File system types whose reads never use registered buffers, comma separated. The types are the names
`RUNAI_STREAMER_FS_QUEUE_DEPTH` uses. Matching ignores case, and a type matches as a prefix, so `nfs`
covers both `nfs` and `nfs4`.

NFS is listed by default: its data arrives over the network through the client stack, with no device
DMA into the buffers for registration to streamline, so there it only adds bookkeeping. A value
replaces the default list, so keep `nfs` in it to keep NFS excluded. An empty value registers on
every file system type.

#### Values accepted

Comma separated file system types with no spaces, for example `nfs,virtiofs`, or an empty string. A
space is kept as part of the name, so `nfs, virtiofs` does not match `virtiofs`.

#### Default value

`nfs`

### RUNAI_STREAMER_MEMORY_LIMIT

Controls how the CPU Memory buffer to which tensors are read from the file is being limited. Read more about it [here](usage.md#cpu-memory-capping).

#### Values accepted

`-1 - UNLIMITED`, `0 - MIN`, or `Positive integer value - LIMITED`

#### Default value

40 GB. Under distributed streaming this is a node total, divided between the ranks on that node.

#### Containers with a memory limit

The streamer's buffers never take more than this limit, and take about the model size when the model is smaller, so
with the default a single non-distributed stream buffers at most 40 GB, and less for a smaller model. Under
distributed streaming the limit is a node total: each rank on the node gets an even share of it, but never less than
the largest read range, so when that range exceeds the even share the rank budgets add up to more than the limit (4
ranks, an 8 GB limit and a 6 GB largest range give 4 x 6 GB = 24 GB). Each process that streams a model has its own
buffers, so when several processes share one container their buffers add up as well. The same holds inside one
process: each active stream builds its own ring of buffers under this limit, so two concurrent streams with an 8 GB
limit can hold about 16 GB.

In a container or pod whose memory limit (cgroup) is lower than the sum of those buffers, plus what the processes
themselves need, loading a large model can end in an out-of-memory kill. For a non-distributed read into host memory,
what the processes need includes the tensors the caller still holds: under the default `owned=True` the limit bounds
only the buffers not yet handed to the caller, so peak host memory is the limit plus the buffers behind the tensors
the caller retains. A returned tensor is a view into its buffer, so holding even a small tensor keeps that whole buffer
alive until the caller releases it (see [CPU Memory Capping](usage.md#cpu-memory-capping)).

Set `RUNAI_STREAMER_MEMORY_LIMIT` so that the sum fits under the container limit, keeping it at least as large as the
largest tensor in the file. For example, `RUNAI_STREAMER_MEMORY_LIMIT=8000000000` gives 8 GB of buffers to a container
with one non-distributed process. With 4 ranks on the node, all in one container, the same value is their total: each
rank gets 2 GB, or the largest read range if that is larger. `RUNAI_STREAMER_MEMORY_LIMIT=0` gives each process a
single buffer the size of the largest tensor, the lowest-memory setting. When the streamer runs inside vLLM, the same
value can be passed as `memory_limit` in `--model-loader-extra-config`.

A caller that knows how many processes share the host can pass its own share instead, as `memory_limit` to
`stream_file()` / `stream_files()`. It is the bytes of host buffers for that process: it overrides
`RUNAI_STREAMER_MEMORY_LIMIT`, is never divided between the ranks on the node, and, when positive, is raised to the
largest read range if it is smaller; `-1` and `0` keep their meanings above. With 4 processes, each passing `memory_limit=2_000_000_000` gives an 8 GB total buffer budget
whether or not the stream is distributed, provided the largest read range is at most 2 GB. Larger ranges raise
that budget, so leave room for them and the other memory costs described above when sizing the container.

### RUNAI_STREAMER_RING_BUFFERS

How many buffers `RUNAI_STREAMER_MEMORY_LIMIT` is divided into when reading into host memory.

Each buffer is that memory divided by this number, but never smaller than the largest single tensor,
because a tensor cannot span two buffers. A model with large tensors therefore gets fewer buffers
than asked for.

This setting does not affect a read straight into a GPU. There the buffers are sized from the
tensors themselves - see `RUNAI_STREAMER_DEVICE_MEMORY_LIMIT`.

The buffer size matters beyond read-ahead here. Under the default
`owned=True` a yielded tensor is a view into its buffer and the whole buffer is handed to the caller,
so holding one tensor keeps its whole buffer alive - see
[Tensor ownership](usage.md#tensor-ownership-owned). More, smaller buffers lower peak memory for a
caller that retains tensors.

#### Values accepted

Positive integer value

#### Default value

`18`

### RUNAI_STREAMER_DEVICE_MEMORY_LIMIT

The most device memory the streamer may use for its buffers when it reads straight into a GPU.

A maximum, and only when it is set. The streamer does not aim for this number. It sizes its buffers
from the tensors it is about to read, and this setting and `RUNAI_STREAMER_DEVICE_MEMORY_FRACTION`
can only lower the result.

#### How the size is chosen

1. One buffer is the largest single tensor in the request, because a tensor cannot span two
   buffers. It is raised to `RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB` divided by the buffer count
   if the largest tensor is smaller than that, and it is never larger than the request divided by
   the same count.
2. The number of buffers is `RUNAI_STREAMER_DEVICE_RING_SLOTS`, so one can be filled while the
   others are in use. A request with too few tensors to fill them all gets fewer.
3. Under distributed streaming each rank adds up to two more buffers of the same size, to receive
   what its peers send.
4. That total is then capped by `RUNAI_STREAMER_DEVICE_MEMORY_FRACTION`, and by this setting when
   it is set. If the cap does not leave room, the buffers shrink, down to the largest tensor.

When even two of the largest tensor do not fit, the streamer reads into host memory and copies to
the device instead.

Under distributed streaming a rank that sends its buffers to its peers does not do that. It tries
once more with a single buffer of the same size. If that does not fit either, the load fails with an
error naming the device, the size it asked for and the free memory.

Unlike `RUNAI_STREAMER_MEMORY_LIMIT`, this setting has no unlimited or minimum mode.

#### Values accepted

Unset, or a positive integer value in bytes

#### Default value

Unset

### RUNAI_STREAMER_DEVICE_MEMORY_FRACTION

The share of a device's free memory the streamer may use for the buffers above.

It leaves the rest for the model being loaded.

#### Values accepted

A number greater than `0` and at most `1`

#### Default value

`0.5`

### RUNAI_STREAMER_DEVICE_RING_SLOTS

Since version 0.18.0

How many buffers the device ring above is built from.

The total is shared between them, so more buffers means smaller ones. A buffer is never smaller
than the largest range the caller asks for.

The streamer may use fewer than asked where the device cannot hold that many, where the request has
too few ranges to fill them, or where the value is above `1024`.

> [!NOTE]
> Under distributed streaming every rank must be given the same value. It decides the buffer size
> as well as the count, and the ranks exchange data in buffers of one size. A rank that cannot hold
> the agreed count still uses fewer.

#### Values accepted

A whole number of `1` or more

#### Default value

`4`

### RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB

Since version 0.18.0

The least the device buffers above may hold in total, in gibibytes.

`RUNAI_STREAMER_DEVICE_MEMORY_LIMIT` and `RUNAI_STREAMER_DEVICE_MEMORY_FRACTION` still apply after
it: a value larger than the device allows is reduced, not refused. A buffer is also never larger
than the request's share of the buffer count, so a request smaller than this value does not reach
it.

> [!NOTE]
> Under distributed streaming every rank must be given the same value. It decides the buffer size,
> which the ranks exchange data in and must agree on.

#### Values accepted

A whole number of gibibytes, `1` or more

#### Default value

`8`

### RUNAI_STREAMER_ORDERED_YIELD

Whether tensors are handed back in file order - by the order of the files given to the streamer, and
by offset within each file - rather than in the order their reads completed.

On by default. Turning it off yields each tensor as soon as its read finishes.

> [!NOTE]
> This applies to a single process reading for itself (tensor parallel size 1). It does not yet
> affect the order under distributed streaming.

#### Values accepted

`0 - OFF`, or any other integer - ON

#### Default value

`1` (ordered)

### RUNAI_STREAMER_LOG_LEVEL

The minimum level of the streamer's logs. The native engine and the Python package read it
separately:

| Value | Native engine | Python package (`runai_model_streamer` logger) |
|---|---|---|
| Names accepted | `SPAM`, `DEBUG`, `INFO`, `WARNING`, `ERROR`, exactly as written | Level names Python's `logging` knows, such as `DEBUG` or `CRITICAL`; the standard names in any case. `SPAM` is used as `DEBUG` |
| Unset or empty | `WARNING` | `INFO` |
| `NOTSET` | `WARNING`, silently | No level of its own: the parent logger's level applies, usually the root's `WARNING` |
| Any other value | `WARNING`, silently | `INFO`, with an error naming the value |

To see either on stderr, set `RUNAI_STREAMER_LOG_TO_STDERR=1`.

#### Values accepted

Native engine: `SPAM`, `DEBUG`, `INFO`, `WARNING`, `ERROR`, exactly as written. Python package: any
level name its `logging` knows, plus `SPAM`.

#### Default value

`WARNING` for the native engine, `INFO` for the Python package

### AWS_ENDPOINT_URL

Overrides url endpoint for reading from S3 compatible object store

> [!NOTE]
> 
> Mandatory for S3 compatible e.g. gcs, seaweedfs, unless [AWS_ENDPOINT_URL_S3](#aws_endpoint_url_s3) is set
> 
> Optional if reading from AWS S3

#### Values accepted

String

#### Default value

Default S3 url endpoint

### AWS_ENDPOINT_URL_S3

Overrides url endpoint for S3 only. Takes precedence over [AWS_ENDPOINT_URL](#aws_endpoint_url)

In the AWS SDKs `AWS_ENDPOINT_URL` applies to every service, while `AWS_ENDPOINT_URL_S3` applies to S3 alone. Use it when credentials are resolved through another AWS service, e.g. STS `AssumeRoleWithWebIdentity` (EKS IRSA) or AWS GovCloud FIPS endpoints, so that those calls are not sent to the S3 endpoint

> [!NOTE]
>
> An endpoint passed explicitly in the S3 credentials takes precedence over both variables
>
> An empty value is ignored

#### Values accepted

String

#### Default value

Value of `AWS_ENDPOINT_URL`, or the default S3 url endpoint

### RUNAI_STREAMER_OVERRIDE_ENDPOINT_URL

Whether an endpoint taken from [AWS_ENDPOINT_URL_S3](#aws_endpoint_url_s3) or [AWS_ENDPOINT_URL](#aws_endpoint_url) is passed to the S3 client as its endpoint override.

Set it to `0` to leave the variable's endpoint out of the client configuration, so the endpoint is resolved by the AWS SDK's own configuration. An endpoint passed explicitly in the S3 credentials is used either way.

#### Values accepted

Integer `0` or `1`

#### Default value

`1`

### AWS_CA_BUNDLE

Specifies the path to a certificate bundle to use for HTTPS certificate validation.

If defined, this environment variable overrides the value for the profile setting ca_bundle.

The S3 requests trust only the certificates in the file. The HTTPS requests that get credentials from a credential endpoint (`AWS_CONTAINER_CREDENTIALS_FULL_URI`) or from SSO are sent with the certificates in the file, and sent again as without the file, with the system certificates, when that fails to connect. So the file does not restrict which certificate authorities those requests trust, and a request that works without the file still works.

#### Values accepted

String

### RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING

Controls parsing the url endpoint for reading from object store 

`0` sends path-style requests (`https://<endpoint>/<bucket>/<key>`), `1` sends virtual-hosted requests (`https://<bucket>.<endpoint>/<key>`)

> [!NOTE]
> Optional - No need to set this variable for reading from S3
> 
> Should be `0` for reading from compatible object store

#### Values accepted

Boolean `0` or `1`

#### Default value

`1`

### RUNAI_STREAMER_S3_UNSIGNED

Enables unsigned (anonymous) requests to S3. Use this when accessing public S3 buckets that do not require authentication.

#### Values accepted

Boolean `0` or `1`

#### Default value

`0`

### RUNAI_STREAMER_S3_TARGET_GBPS

Overrides the AWS CRT throughput target of each S3 client.

The value is per client, so the process targets it times `RUNAI_STREAMER_OBJ_CONCURRENCY`. To give a
single client the whole capacity, set the concurrency to `1` and this to the total you want.

#### Values accepted

Positive integer, in Gbps

#### Default value

The AWS CRT default of 10, per client

### RUNAI_STREAMER_S3_MAX_CONNECTIONS

Usage depends on object storage type

For S3 it caps the connections each client may open.
A resource guard, not a throughput control: the CRT already scales connections from the throughput target.
Set it only to bound resource usage, for example against a file descriptor limit.

For GCS it sets the per-client thread count directly.

For Azure it is ignored.

#### Values accepted

Positive integer

#### Default value

Unset - the AWS CRT chooses

### RUNAI_STREAMER_S3_MAX_RETRIES

Overrides the AWS S3 CRT retry limit for each ranged-read request. The value is
the maximum number of native retry attempts after the initial request. These
retries are completed by the AWS CRT before Run:ai receives the final result for
the request.

Setting this variable to `0` does not disable native retries; the AWS CRT treats
`0` as its default retry limit. Leave the variable unset to preserve the complete
AWS CRT default retry configuration.

#### Values accepted

Non-negative integer. Only a positive value overrides the AWS CRT retry limit.

#### Default value

AWS S3 CRT default retry policy

### RUNAI_STREAMER_S3_TIMEOUT

Controls the application-level retry window for each S3 chunk, in seconds. The
window starts when the chunk is first submitted to S3, so time spent waiting in
the worker queue before its first submission does not consume the retry window.

After the AWS CRT finishes its native retries and reports a retryable failure,
Run:ai schedules another attempt of only the failed chunk using exponential
backoff with full jitter. A new attempt is scheduled only when its complete
backoff ends before the chunk's deadline. The deadline does not cancel an S3
request that is already in flight.

Application retries cover transport failures, HTTP 5xx responses, HTTP 408 and
HTTP 429. Permanent client errors such as HTTP 400, 401, 403 and 404 are returned
immediately as `FileAccessError`.

Set this variable to `0`, or leave it unset, to disable application-level
retries. In that mode, the original `FileAccessError` is returned after the AWS
CRT retry policy finishes.

#### Values accepted

Non-negative integer, in seconds

#### Default value

`0` (application-level retries disabled)

### RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS

How long, in milliseconds, a transfer may stay below [RUNAI_STREAMER_S3_LOW_SPEED_LIMIT](#runai_streamer_s3_low_speed_limit) before the client aborts it and retries.

For S3 it sets the AWS CRT client's request timeout. For GCS it sets the download stall timeout, rounded down to whole seconds.

This is a per-request stall limit inside the client. [RUNAI_STREAMER_S3_TIMEOUT](#runai_streamer_s3_timeout) is separate: it is the per-chunk window, in seconds, for the streamer's own retries after the client has given up on a request.

#### Values accepted

Non-negative integer, in milliseconds. `0` keeps the client's default.

#### Default value

`1000` for S3, `600000` for GCS

### RUNAI_STREAMER_S3_LOW_SPEED_LIMIT

The minimum transfer speed, in bytes per second. A transfer that stays below it for [RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS](#runai_streamer_s3_request_timeout_ms) is aborted and retried.

For S3 it sets the AWS CRT client's low speed limit. For GCS it sets the download stall minimum rate.

#### Values accepted

Non-negative integer, in bytes per second. `0` keeps the client's default.

#### Default value

Unset - the client's default (1 byte per second for the AWS SDK)

### RUNAI_STREAMER_S3_MAX_INFLIGHT_MIB

Caps how many bytes of S3 reads may be in flight at once, in MiB.

When unset, the window is derived from the throughput target ([RUNAI_STREAMER_S3_TARGET_GBPS](#runai_streamer_s3_target_gbps)) as a bandwidth-delay product over about 100 ms, and is never smaller than two read chunks.

The streamer turns the window into a whole number of chunks of [RUNAI_STREAMER_CHUNK_BYTESIZE](#runai_streamer_chunk_bytesize), rounding down, and always allows at least one. A value smaller than one chunk therefore still allows one full chunk in flight.

#### Values accepted

Positive integer, in MiB

#### Default value

Unset - derived from the throughput target

### RUNAI_STREAMER_S3_CLIENT_PART_SIZE

Sets the part size, in bytes, that the AWS CRT client splits a ranged read into; the parts are fetched in parallel.

Intended for benchmarking only. Raising it towards the read size removes that parallelism and makes reads much slower, so leave it unset for normal use.

#### Values accepted

Positive integer, in bytes

#### Default value

Unset - the AWS SDK default

### RUNAI_STREAMER_S3_ZERO_COPY

Since version 0.19.0

Downloads each S3 chunk straight into the destination buffer, skipping the extra copy out of the
AWS CRT's own response buffer. Lowers CPU use; most useful when the host is CPU-bound rather than
network-bound (for example, few cores relative to link speed, or several NICs in use per #327).

On by default. Set to `0` to fall back to the previous response-stream copy path, for example if
zero-copy downloads are suspected of causing a regression.

#### Values accepted

Boolean `0` or `1`

#### Default value

`1`

### RUNAI_STREAMER_GCS_CREDENTIAL_FILE

Specifies the path to a credential file to use for GCS authentication.

If not defined (default) Application Default Credentials are used.

#### Values accepted

String

### RUNAI_STREAMER_GCS_USE_ANONYMOUS_CREDENTIALS

Reads GCS objects without credentials, for public buckets.

Takes precedence over [RUNAI_STREAMER_GCS_CREDENTIAL_FILE](#runai_streamer_gcs_credential_file) and Application Default Credentials. Read by both the Python GCS package and the native GCS client, with the same values.

#### Values accepted

`true` or `1`, case-insensitive. Any other value, or unset, means credentials are used.

#### Default value

Unset - credentials are used

### AZURE_STORAGE_ACCOUNT_NAME

Azure Storage account name. Required for all Azure Blob Storage authentication methods.

#### Values accepted

String

#### Default value

None

### AZURE_STORAGE_SAS_TOKEN

Shared Access Signature (SAS) token for Azure Blob Storage authentication. Used with AZURE_STORAGE_ACCOUNT_NAME.

The value should be the query string portion of the SAS URI (with or without leading `?`), e.g. `sv=2021-08-06&ss=b&srt=co&sp=rl&se=...&sig=...`

#### Values accepted

String

#### Default value

None

### AZURE_STORAGE_ENDPOINT_SUFFIX

Azure Blob Storage endpoint suffix. Override for sovereign clouds (China, US Government) or Azure Stack.

#### Values accepted

String (e.g. `blob.core.chinacloudapi.cn`, `blob.core.usgovcloudapi.net`)

#### Default value

`blob.core.windows.net`

### RUNAI_STREAMER_EXPERIMENTAL_AZURE_CACHE_ENABLED

> **Experimental** — This feature is under active development and may change in future releases.

Controls whether the Azure Blob cache provider is enabled. When a compatible cache provider package (e.g., `dacs-client`) is installed alongside `runai-model-streamer`, the streamer auto-discovers and loads it at runtime to accelerate model loading from Azure Blob Storage via a distributed cache.

Set to `0` to disable the cache provider entirely, even if the package is installed. This is the recommended way to disable caching in case of issues.

See [Azure Blob Cache Provider (Experimental)](usage.md#azure-blob-cache-provider-experimental) in the usage guide for details.

#### Values accepted

`0`, `1`, `auto`

#### Default value

Unset — cache is auto-enabled when a compatible cache provider package is installed

### RUNAI_STREAMER_EXPERIMENTAL_AZURE_CACHE_LIB

Path to the Azure Blob cache-provider shared library. A nonempty value overrides the default ImageVolume path. An unset or empty value uses the default. Missing paths and non-regular files are ignored, and the streamer tries package auto-discovery instead. This path is not checked when caching is disabled.

Specify the full filesystem path; bare library names are not supported.

In auto mode, if no usable library is found, reads use the Azure SDK. Required mode (`RUNAI_STREAMER_EXPERIMENTAL_AZURE_CACHE_ENABLED=1`) still reports an error if no usable cache library is found.

#### Values accepted

Shared library path

#### Default value

`/opt/cache-client/usr/local/lib/python3.10/dist-packages/py_dacs_client/libStorageDirect.so`

### RUNAI_STREAMER_DIST

Enables distributed streaming for multiple devices

`auto` enables distributed streaming only when the distributed backend that serves the target device is `nccl` (CUDA) or `xccl` (XPU).
A group initialized with a device-prefixed backend such as `cuda:nccl,cpu:gloo` or `xpu:xccl,cpu:gloo` qualifies for its CUDA or XPU devices.
For a CPU device that group uses `gloo`, so distributed streaming then needs `RUNAI_STREAMER_DIST=1`.

#### Values accepted

String `0` or `1` or `auto`

#### Default value

`auto`

### RUNAI_STREAMER_DIST_GLOBAL

Enables global distributed streaming for multiple devices, dividing the workload between multiple nodes

If not defined (default) distributed streaming is local - dividing the workload between processes of the same node 

#### Values accepted

String `0` or `1`

#### Default value

`0`

### RUNAI_STREAMER_PARTITION_POLICY

How distributed streaming divides the tensors between the ranks that read them.

- `spans`: the files are taken in order as one stream, and each rank reads one contiguous span of
  it. The cuts fall between tensors and keep the largest span as small as possible. Each rank's
  reads stay close together on disk.
- `chunks`: tensors are handed out one at a time, largest first, each to the rank with the fewest
  bytes so far.
- `files`: whole files are handed out, largest first, each to the rank with the fewest bytes so far.
  Keeps each file on one rank, at the cost of balance.

Every rank must be given the same value. Any other value raises `ValueError`.

#### Values accepted

`spans`, `chunks` or `files`

#### Default value

`spans`. It was `chunks` before version 0.17.0.

### RUNAI_STREAMER_GCS_USE_GRPC

Enables the gRPC transport for the GCS client, which utilizes direct connectivity for higher throughput and lower latency when running within Google Cloud.

If not defined (default) the GCS client uses the standard HTTP/JSON transport.

#### Values accepted

String `0` or `1`

#### Default value

`0`

### RUNAI_STREAMER_LOG_LEVEL

The minimum level the streamer logs.

The native library reads it once in each thread, the first time that thread logs. A change to the variable after the library has started can therefore apply to some threads and not others; set it before the process starts. The Python package reads it once, on import, for its own logger.

#### Values accepted

`SPAM`, `DEBUG`, `INFO`, `WARNING` or `ERROR`

`SPAM` is a native-only level. The Python package passes the value to Python's `logging`, which does not know `SPAM`, so importing `runai_model_streamer` with `RUNAI_STREAMER_LOG_LEVEL=SPAM` fails with a `ValueError`.

#### Default value

`WARNING` for the native library, `INFO` for the Python logger

### RUNAI_STREAMER_LOG_TO_STDERR

Prints the native library's log to stderr.

The Python package also attaches a stderr handler to its own logger when this is set, so the Python logs appear even when the host application configures only its own loggers.

#### Values accepted

`1` enables it. Any other value, or unset, leaves it off.

#### Default value

Unset - off

### RUNAI_STREAMER_LOG_FILE

Appends the native library's log to this file, line-buffered.

If the file cannot be opened, the log is not written there and no error is raised.

#### Values accepted

Path to a file

#### Default value

Unset - no log file

### How the logging variables combine

The native library writes nothing unless at least one destination is set: `RUNAI_STREAMER_LOG_TO_STDERR=1`, `RUNAI_STREAMER_LOG_FILE`, or both. With both, each record goes to both, in color on stderr only. `RUNAI_STREAMER_LOG_LEVEL` filters what reaches either destination.

For example, to see the storage backend's error behind a `File access error`:

```bash
RUNAI_STREAMER_LOG_TO_STDERR=1 RUNAI_STREAMER_LOG_LEVEL=DEBUG python3 load.py
```

To keep the same log in a file instead:

```bash
RUNAI_STREAMER_LOG_FILE=/tmp/streamer.log RUNAI_STREAMER_LOG_LEVEL=DEBUG python3 load.py
```
