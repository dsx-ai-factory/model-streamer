## Overview

Model Streamer is a Python SDK designed to enhance model loading times, supporting several model formats (e.g., SafeTensors) as well as various storage types (network file systems, S3, Disk, etc.).

The Streamer uses multiple threads to read tensors concurrently from a file in some file or object storage to a dedicated buffer in the CPU memory. Every tensor is given an identifier that subsequently is used by the application to load the tensor to the GPU memory. This way the application can load tensors from the CPU memory to the GPU memory while other tensors are being read from storage to the CPU memory.

The model streaming utilizes OS-level concurrency to read data from local file systems, remote file systems, or object stores. The package employs a highly performant C++ layer to ensure maximum performance and minimum model load times, which is crucial for auto-scaling inference servers and keeping GPU idle times low. In addition to performance, a Python wrapper provides simple APIs and easy integration into an existing codebase.

Currently, the Streamer supports PyTorch applications only.

## Data flow

What happens in one `SafetensorsStreamer` load, from `stream_files()` to the tensors `get_tensors()` yields. A load
has three read phases: two for the safetensors headers, then one for the tensor data. Each phase submits one or
more requests to the native reader; the data phase submits one per free buffer, so a model larger than its ring
takes several.

```mermaid
flowchart TD
    A["SafetensorsStreamer.stream_files(paths)"] --> B["1. Header size<br/>SafetensorsMetadata.from_files<br/>8 bytes per file, ring of 1 buffer"]
    B --> C["2. Header JSON<br/>SafetensorsMetadata.from_files<br/>header bytes per file, ring of 1 buffer"]
    C --> D["3. Plan the data read<br/>one range per tensor (FileChunks)<br/>host ring: _ring_sizing<br/>device ring: device_ring_sizing"]
    D --> E["4. Submit one request per free buffer<br/>FileStreamer._submit_while_buffers_free<br/>runai_file_streamer_request"]
    E --> F["5. Native read<br/>Streamer::async_request: Assigner splits the bytes<br/>across workers, which read into a host buffer,<br/>or through pinned staging to a device buffer"]
    F --> G["6. Responses<br/>FileStreamer.get_chunks<br/>runai_file_streamer_response, one per range"]
    G --> H["7. Tensors<br/>SafetensorsStreamer.get_tensors<br/>clone if misaligned, then create_torch_tensor"]
    G -- "buffer free again" --> E
    D -. "is_distributed=True" .-> I["Distributed<br/>_distributedStreamer.stream_files: each rank reads<br/>its partition, then broadcast() to the other ranks"]
    I -.-> H
```

1. **Header size.** `SafetensorsStreamer.stream_files` calls `safetensors_pytorch.prepare_request`, which calls
   `SafetensorsMetadata.from_files`. It streams the first 8 bytes of every file, the little-endian length of the
   JSON header, as one request with a ring of one buffer (`ring_buffers=1`).
2. **Header JSON.** `from_files` streams the header itself, from offset 8 for that length, again with a ring of one
   buffer. It parses the JSON and checks the tensor offsets and, for a file system path, the file length. Object storage
   sizes are not checked. With `tensor_names`,
   `stream_files` then keeps only the requested tensors.
3. **Plan the data read.** Each file becomes a `FileChunks` with one range per tensor, and `FileStreamer.stream_files`
   builds a ring of host buffers (`FilesRequestsIteratorWithBuffer.with_memory_mode`). `_ring_sizing` picks the
   buffer size and count from `RUNAI_STREAMER_MEMORY_LIMIT` (or the `memory_limit` argument),
   `RUNAI_STREAMER_RING_BUFFERS` and the largest tensor: a tensor is never split between two buffers, so no buffer
   is smaller than the largest tensor. In distributed mode `rank_memory_limit` divides `RUNAI_STREAMER_MEMORY_LIMIT`
   (or its default) between the ranks on the node. A `memory_limit` argument is already this process's share and is
   not divided. The ring is logged once per load at INFO by `SafetensorsStreamer._log_ring`.

   That is the ring for a host destination. When `device` names a GPU the library can write into,
   `FileStreamer.stream_files` builds the ring in device memory instead, sized by `device_ring_sizing` from the
   device's free memory, [`RUNAI_STREAMER_DEVICE_MEMORY_FRACTION`](src/env-vars.md#runai_streamer_device_memory_fraction),
   [`RUNAI_STREAMER_DEVICE_MEMORY_LIMIT`](src/env-vars.md#runai_streamer_device_memory_limit) and
   [`RUNAI_STREAMER_DEVICE_RING_SLOTS`](src/env-vars.md#runai_streamer_device_ring_slots).
   `RUNAI_STREAMER_MEMORY_LIMIT` and `RUNAI_STREAMER_RING_BUFFERS` do not size it. If no device ring fits, a
   warning says so and the host ring above is used.
4. **Submit.** `FileStreamer._submit_while_buffers_free` fills each free buffer with as many whole tensors as fit and
   submits it with `runai_request` (C: `runai_file_streamer_request`), passing the address of each tensor's place
   in the buffer.
5. **Native read.** `Streamer::async_request` (`cpp/streamer/impl/streamer/streamer.cc`) uses the `Assigner` to
   divide the submission's bytes between the workers, and `Batches` to turn each worker's share into read tasks.
   File system paths are read with the strategy set by `RUNAI_STREAMER_FS_STRATEGY`; object storage paths go
   through the S3, GCS or Azure plugin. For a host ring, workers write directly into the buffer. For a device ring,
   they read into pinned host staging buffers and copy from there to the device.
6. **Responses.** `FileStreamer.get_chunks` calls `runai_response` (C: `runai_file_streamer_response`), which
   returns one response per range as it completes. When every range of a submission has been handed on, its buffer
   is free and step 4 refills it with the next tensors, so reads continue while the caller consumes tensors.
7. **Tensors.** `SafetensorsStreamer.get_tensors` turns each range into a tensor with `create_torch_tensor`, a view
   with the tensor's dtype and shape. If the address does not suit the dtype, `get_tensors` first clones the range's
   bytes, and `create_torch_tensor` makes the view of the copy. Under the
   default `owned=True` a host buffer that has been handed out is replaced by a new one rather than reused, so the
   tensors stay valid; with `owned=False` they are views into buffers that step 4 refills. Outside distributed
   mode that applies to a CPU destination only: to a GPU every tensor is a copy, so `owned` makes no difference
   there. In distributed mode, `owned=False` yields GPU tensors that are views into a buffer the next broadcast
   overwrites, so keep the default `owned=True` or clone each tensor before asking for the next, on the stream
   the iteration runs on. The broadcast is ordered before that stream only, and the event that lets the buffer
   be refilled is recorded on it only, so a clone on another stream must first wait on the iteration stream
   (`other.wait_stream(...)`) and be synchronized before the next tensor is asked for. See
   [Tensor ownership](src/usage.md#tensor-ownership-owned).

**Distributed mode** (`is_distributed=True`, when `DistributedStreamer.set_is_distributed` does not fall back to the steps above; see [`RUNAI_STREAMER_DIST`](src/env-vars.md#runai_streamer_dist)): `_distributedStreamer.stream_files`
partitions the ranges between the ranks (`partition_for_rank`), each rank reads only its share through the same
steps 4 to 6, and `_distributedStreamer.broadcast` sends what it read to the other ranks over the device's
`torch.distributed` backend. Every rank yields every tensor. See [Distributed streaming](src/usage.md#distributed-streaming).

To see these steps in a run, set `RUNAI_STREAMER_LOG_TO_STDERR=1` and `RUNAI_STREAMER_LOG_LEVEL=DEBUG`. Two
safetensors files read on CPU log, among other lines:

```text
[RunAI Streamer] CPU ring: 1 x 16 Bytes = 16 Bytes for files: ['/tmp/m/m1.safetensors', '/tmp/m/m2.safetensors']
Submission 1 creating batches for file index 0 path: /tmp/m/m1.safetensors offset 0 size 8 ranges 1 from index 0
Submission 1 completed: 16.00 B in 2 ms, 8.00 KB/s
[RunAI Streamer] CPU ring: 1 x 208 Bytes = 208 Bytes for files: ['/tmp/m/m1.safetensors', '/tmp/m/m2.safetensors']
Submission 2 creating batches for file index 0 path: /tmp/m/m1.safetensors offset 8 size 136 ranges 1 from index 0
Submission 2 completed: 208.00 B in 0 ms, 0.00 B/s
[RunAI Streamer] CPU ring: 3 x 1.0 MiB = 3.0 MiB for files: ['/tmp/m/m1.safetensors', '/tmp/m/m2.safetensors']
Submission 3 creating batches for file index 0 path: /tmp/m/m1.safetensors offset 144 size 1048576 ranges 1 from index 0
[RunAI Streamer] Rank 0: CPU ring 3 x 1.0 MiB = 3.0 MiB for 2.0 MiB in 2 file(s)
Submission 3 completed: 1.05 MB in 1 ms, 1.05 GB/s
[RunAI Streamer] Overall time to stream 2.0 MiB of all files to cpu: 0.01s, 203.3 MiB/s
```

The first two rings are the header reads (steps 1 and 2), the third is the data ring (step 3), and each
`Submission N` is one request through steps 4 to 6.

## Table of Contents

- [Installation](src/installation.md)
- [Usage](src/usage.md)
- [Local development](local-development.md)
- [Environment Variables](src/env-vars.md)
- [Benchmarks](src/benchmarks.md)
