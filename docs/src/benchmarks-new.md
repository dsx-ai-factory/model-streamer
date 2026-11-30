# Model Streamer Benchmarks

We tested the Model Streamer on four models of 61 to 641 GiB, on one to eight NVIDIA B200
GPUs. We loaded each model through vLLM from local NVMe, NFS and S3 (SeaweedFS). The largest
model, DeepSeek-R1, loaded in 10.73 seconds from local NVMe, 28.04 from NFS and 41.01 from S3.
Throughput was 14.7–59.8 GiB/s. Read the [Limitations](#limitations) before you compare these
results with another setup.

> [!TIP]
> See the [benchmarks README](../../benchmarks/README.md) for setup and commands, and
> [Comparison with InstantTensor](#comparison-with-instanttensor) for the same tests with a
> second loader.

Before vLLM can serve requests, it reads the model's safetensors files from storage and puts the
tensors in GPU memory. The Model Streamer reads the files with many parallel requests, directly
from the file system or from S3. Load time depends mostly on how fast the storage delivers data.

## Benchmarking Setup

| Property | Value |
|---|---|
| GPU | NVIDIA B200; 1, 2, 4 or 8 GPUs per test |
| CPU | 2 × Intel Xeon Platinum 8570; 224 CPUs |
| Memory | 2015.5 GiB DDR5 (32 × 64 GiB) |
| Kernel | 7.0.0-1016-nvidia |
| Local storage | ext4 on NVMe; ceiling 91 GiB/s |
| NFS | Multipath; `nconnect=32`; ceiling 38 GiB/s |
| S3 | SeaweedFS; ceiling 19 GiB/s |
| Model Streamer | runai_model_streamer 0.18 |
| Engine | vLLM 0.34.0rc1.dev1163+geff4de9be; torch 2.14.0 |
| Parallelism | TP: vLLM tensor parallelism, one rank per GPU |
| Runs | Three per test; the tables show the median |
| Page cache | Cold before every run |

### Models

| Model | Size | Safetensors files | Tensors | Average tensor | Largest tensor | Data type | GPUs |
|---|---|---|---|---|---|---|---|
| Qwen3-32B | 61.02 GiB | 17 | 707 | 88.4 MiB | 1.4 GiB | BF16 | 1 |
| Qwen3-Next-80B-A3B-Instruct | 151.49 GiB | 41 | 75944 | 2.0 MiB | 593.5 MiB | BF16 | 2 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | 231.82 GiB | 64 | 43079 | 5.5 MiB | 1.0 GiB | BF16 | 4 |
| DeepSeek-R1 | 641.29 GiB | 163 | 91991 | 7.1 MiB | 1.7 GiB | F8_E4M3 99%, BF16 1% | 8 |

## Limitations

- The tests cover four models on one machine type. The GPU count grows with the model size, so
  a difference between models combines size, tensor layout and GPU count.
- Results apply to this B200, local disk, NFS and SeaweedFS setup. Storage hardware, network,
  driver and loader settings can change the times.
- The local and NFS tables show the median only. We treat differences of a few percent as
  noise.
- We drop the page cache on the machine that runs vLLM. A cache on an NFS or S3 server can
  make a repeated run faster than a cold load.
- A test on one GPU is also limited by the rate at which the GPU receives data from host
  memory. The tables do not report this rate.

## Measurement Boundaries

**Load time** is the time vLLM spends in its weight loading step. It ends when the last tensor
is on its GPU. With several GPUs, it is the time of the slowest rank. It excludes engine
startup, worker creation, kernel compilation and CUDA graph capture.

**Throughput** is the model size divided by the load time. Each rank receives every tensor and
keeps its share, so throughput counts the model once, not the data written to every GPU.

**Ceiling** is the fastest rate the storage gave in a direct test, without a loader. The local and
NFS ceilings are parallel direct reads. The NFS ceiling was measured with fio. The S3 ceiling is
parallel GET, measured with s5cmd. See
[Machine ceilings](../../benchmarks/README.md#machine-ceilings) for how the benchmark measures
them.

**Share of ceiling** is the throughput divided by the ceiling of the storage that held the model.

**S3** loads read the model directly from the `s3://` address. Nothing is downloaded first.

Every run is a fresh process. The benchmark checks the loaded tensors against safetensors, and a
run that returns wrong data fails.

## Results

All times are in seconds. Throughput is in GiB/s. Values are rounded to two decimal places.

### Summary

Each cell shows the load time, with the throughput in parentheses.

| Model | GPUs | Local NVMe | NFS (multipath) | S3 (SeaweedFS) |
|---|---|---|---|---|
| Qwen3-32B | 1 | 1.53 (39.9) | 3.28 (18.6) | 4.07 (15.0) |
| Qwen3-Next-80B | 2 | 4.68 (32.4) | 8.55 (17.7) | 10.34 (14.7) |
| Nemotron 3.5 Super VL 120B | 4 | 4.15 (55.9) | 10.26 (22.6) | 14.00 (16.6) |
| DeepSeek-R1 | 8 | 10.73 (59.8) | 28.04 (22.9) | 41.01 (15.6) |

Figure 1 shows the load time of each model from the three storage types.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/load-time-by-storage-dark.png">
  <img alt="Model Streamer load time by storage type for four models." src="img/load-time-by-storage.png">
</picture>

*Figure 1. Model Streamer load time from local NVMe, NFS and S3.*

Figure 2 shows the throughput of each test and its share of the storage ceiling.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/throughput-vs-ceiling-dark.png">
  <img alt="Model Streamer throughput compared with the ceiling of each storage type." src="img/throughput-vs-ceiling.png">
</picture>

*Figure 2. Model Streamer throughput compared with the storage ceiling.*

### Local NVMe

| Model | Destination | Load time (s) | Throughput (GiB/s) | Share of ceiling |
|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | 1.53 | 39.9 | 44% |
| Qwen3-Next-80B | 2 × B200 | 4.68 | 32.4 | 36% |
| Nemotron 3.5 Super VL 120B | 4 × B200 | 4.15 | 55.9 | 61% |
| DeepSeek-R1 | 8 × B200 | 10.73 | 59.8 | 66% |

### NFS (multipath)

| Model | Destination | Load time (s) | Throughput (GiB/s) | Share of ceiling |
|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | 3.28 | 18.6 | 49% |
| Qwen3-Next-80B | 2 × B200 | 8.55 | 17.7 | 47% |
| Nemotron 3.5 Super VL 120B | 4 × B200 | 10.26 | 22.6 | 59% |
| DeepSeek-R1 | 8 × B200 | 28.04 | 22.9 | 60% |

### S3 (SeaweedFS)

| Model | Destination | Load time (s) | Runs (s) | Throughput (GiB/s) | Share of ceiling |
|---|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | 4.07 | 4.07, 4.08, 3.78 | 15.0 | 79% |
| Qwen3-Next-80B | 2 × B200 | 10.34 | 10.89, 10.26, 10.34 | 14.7 | 77% |
| Nemotron 3.5 Super VL 120B | 4 × B200 | 14.00 | 14.12, 13.79, 14.00 | 16.6 | 87% |
| DeepSeek-R1 | 8 × B200 | 41.01 | 41.01, 41.09, 40.82 | 15.6 | 82% |

## Reading the Results

### Local NVMe

Throughput was 32.4–59.8 GiB/s, which is 36–66% of the 91 GiB/s ceiling. The two largest models
were the fastest, at 55.9 and 59.8 GiB/s on 4 and 8 GPUs. The ceiling is not the only limit on
the one-GPU test.

### NFS

Throughput was 17.7–22.9 GiB/s, which is 47–60% of the 38 GiB/s ceiling. The two smaller models
reached 47% and 49%. The two larger models reached about 60%.

### S3

Throughput was 14.7–16.6 GiB/s, which is 77–87% of the 19 GiB/s ceiling. S3 had the highest
share of its ceiling of the three storage types. Load time grew with model size at 0.06–0.07
seconds per GiB. The three runs of each test differed by 0.3–0.6 seconds.

### Model Size and GPU Count

Local throughput was highest on 4 and 8 GPUs. NFS and S3 throughput changed little between
models: 17.7–22.9 GiB/s and 14.7–16.6 GiB/s. Model, size and GPU count change together in these
tests, so we cannot assign a difference to one of them. To measure one factor, load the same
model on a different number of GPUs.

## Reproduce the Results

The benchmark in this repository runs the same four models from local disk and from S3, and
writes one report:

```bash
benchmarks/suite.sh /mnt/models s3://bench
```

Add `--repeats 1` for a shorter run. To test one model, run `bench.py` on its directory:

```bash
python3 benchmarks/bench.py /mnt/models/Qwen3-32B --vllm
```

The benchmark tests the runai_model_streamer that its Python imports, and prints where it came
from. It calibrates the machine on the first run and reports each test against the ceilings. See
the [benchmarks README](../../benchmarks/README.md) for all options.

## Tuning for Your Storage

The best settings depend on your storage and on the number of GPUs that read at the same time.
Start with the defaults. Change one setting at a time and measure again.

| Setting | Use |
|---|---|
| `RUNAI_STREAMER_OBJ_CONCURRENCY` | Object storage. One unit is one client that targets 10 Gbit/s. Default 8. |
| `RUNAI_STREAMER_FS_QUEUE_DEPTH` | File systems, including NFS. The number of reads in flight. Default 64. |
| `RUNAI_STREAMER_MEMORY_LIMIT` | Loads into host memory, and containers with a memory limit. |

See [Environment variables](env-vars.md) for all settings. To set one in a benchmark run, use
`--env`, for example `--env RUNAI_STREAMER_OBJ_CONCURRENCY=16`.

## Comparison with InstantTensor

We ran the same tests with [InstantTensor](https://github.com/scitix/InstantTensor) 0.2.3, which
also loads safetensors files. The machine, models and storage were the same. We selected each
loader with the vLLM `--load-format` option. The Model Streamer results are in bold.

Two things differ from the tests above:

- **S3.** InstantTensor reads local files only. For S3, we downloaded the model to local disk
  with s5cmd and then loaded it. Its time is the download and the load together. The Model
  Streamer read from S3 directly.
- **KV cache.** We also recorded the GPU memory that vLLM had left for the KV cache after
  loading.

### Load Time

Each cell shows the Model Streamer time, then the InstantTensor time. The ratio in parentheses
is the InstantTensor time divided by the Model Streamer time. The Model Streamer was faster in
all 12 tests, by 1.03–2.14 times.

| Model | GPUs | Local NVMe | NFS (multipath) | S3 (SeaweedFS) |
|---|---|---|---|---|
| Qwen3-32B | 1 | **1.53** / 2.50 (1.63×) | **3.28** / 7.01 (2.14×) | **4.07** / 6.72 (1.65×) |
| Qwen3-Next-80B | 2 | **4.68** / 6.36 (1.36×) | **8.55** / 9.53 (1.11×) | **10.34** / 14.70 (1.42×) |
| Nemotron 3.5 Super VL 120B | 4 | **4.15** / 4.79 (1.15×) | **10.26** / 14.40 (1.40×) | **14.00** / 20.83 (1.49×) |
| DeepSeek-R1 | 8 | **10.73** / 11.04 (1.03×) | **28.04** / 41.91 (1.49×) | **41.01** / 70.46 (1.72×) |

Figure 3 shows the same load times.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/comparison-load-time-dark.png">
  <img alt="Load time of InstantTensor and Model Streamer on each storage type." src="img/comparison-load-time.png">
</picture>

*Figure 3. Load time with InstantTensor and with the Model Streamer.*

### Throughput

| Model | Destination | Loader | Local NVMe (GiB/s) | NFS (GiB/s) | S3 (GiB/s) |
|---|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | InstantTensor | 24.4 | 8.7 | 9.1 |
| | | **Model Streamer** | **39.9** | **18.6** | **15.0** |
| Qwen3-Next-80B | 2 × B200 | InstantTensor | 23.8 | 15.9 | 10.3 |
| | | **Model Streamer** | **32.4** | **17.7** | **14.7** |
| Nemotron 3.5 Super VL 120B | 4 × B200 | InstantTensor | 48.4 | 16.1 | 11.1 |
| | | **Model Streamer** | **55.9** | **22.6** | **16.6** |
| DeepSeek-R1 | 8 × B200 | InstantTensor | 58.1 | 15.3 | 9.1 |
| | | **Model Streamer** | **59.8** | **22.9** | **15.6** |

### S3 Runs

| Model | Loader | Load time (s) | Runs (s) |
|---|---|---|---|
| Qwen3-32B | download + InstantTensor | 6.72 | 6.72, 6.71, 7.67 |
| | **Model Streamer** | **4.07** | 4.07, 4.08, 3.78 |
| Qwen3-Next-80B | download + InstantTensor | 14.70 | 16.14, 14.70, 14.32 |
| | **Model Streamer** | **10.34** | 10.89, 10.26, 10.34 |
| Nemotron 3.5 Super VL 120B | download + InstantTensor | 20.83 | 19.76, 20.83, 20.98 |
| | **Model Streamer** | **14.00** | 14.12, 13.79, 14.00 |
| DeepSeek-R1 | download + InstantTensor | 70.46 | 72.79, 69.47, 70.46 |
| | **Model Streamer** | **41.01** | 41.01, 41.09, 40.82 |

The download is about 15–16 seconds of the 20.83 seconds for Nemotron, and 58–62 seconds of the
70.46 seconds for DeepSeek-R1.

### GPU Memory Left for the KV Cache

| Model | Destination | InstantTensor (GiB per GPU) | Model Streamer (GiB per GPU) | Difference per GPU | Difference in total |
|---|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | 107.25 | 107.25 | 0 | 0 |
| Qwen3-Next-80B | 2 × B200 | 93.91 | 94.52 | +0.61 GiB | +1.2 GiB |
| Nemotron 3.5 Super VL 120B | 4 × B200 | 50.81 | 51.42 | +0.61 GiB | +2.4 GiB |
| DeepSeek-R1 | 8 × B200 | 84.11 | 84.71 | +0.60 GiB | +4.8 GiB |

### Reading the Comparison

- **Local NVMe.** The ratio fell from 1.63× on Qwen3-32B to 1.03× on DeepSeek-R1. We treat
  1.03× as parity.
- **NFS.** The ratio was highest on Qwen3-32B, at 2.14×. The Model Streamer reached 17.7–22.9
  GiB/s and InstantTensor reached 8.7–16.1 GiB/s.
- **S3.** The ratio was 1.42–1.72×. The InstantTensor runs differed by 1.0–3.3 seconds. The
  Model Streamer runs differed by 0.3–0.6 seconds.
- **KV cache.** On one GPU, both loaders left the same memory. On two or more GPUs, the Model
  Streamer left about 0.6 GiB more per GPU. A loader that sends tensors between ranks on the
  vLLM process group leaves that group's communicator allocated on each GPU. The KV cache cannot
  use that memory. One GPU has no process group.
