# Model load time in vLLM: Model Streamer vs InstantTensor

Model weights loaded inside vLLM with the Run:ai Model Streamer and with InstantTensor, from local NVMe, NFS and S3 (SeaweedFS), on NVIDIA B200 GPUs.

All times are seconds, median of 3 runs, page cache cold before every run. The load time is vLLM's weight loading step, on the slowest rank when there are several. "TP" is vLLM tensor parallelism, one rank per GPU.

## Summary

- **The Model Streamer is as fast as or faster than InstantTensor on every model and storage type measured**: 1.0x to 1.6x on local NVMe, 1.4x to 1.7x on S3, 1.1x to 2.1x on a multipath NFS.
- The lead is largest on one GPU and on remote storage. On 8 GPUs from local NVMe the two are level (10.7 s against 11.0 s for 641 GiB).
- InstantTensor cannot read S3. It needs the model downloaded first, and on the two larger models the download alone takes longer than the streamer's whole load.
- With several GPUs the Model Streamer leaves about 0.6 GiB more memory per GPU for the KV cache.

## Models

| Model | Size | Safetensors files | Tensors | Average tensor | Largest tensor | Data type |
|---|---|---|---|---|---|---|
| Qwen3-32B | 61.02 GiB | 17 | 707 | 88.4 MiB | 1.4 GiB | BF16 |
| Qwen3-Next-80B-A3B-Instruct | 151.49 GiB | 41 | 75944 | 2.0 MiB | 593.5 MiB | BF16 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | 231.82 GiB | 64 | 43079 | 5.5 MiB | 1.0 GiB | BF16 |
| DeepSeek-R1 | 641.29 GiB | 163 | 91991 | 7.1 MiB | 1.7 GiB | F8_E4M3 99%, BF16 1% |

## Test setting

- GPUs: NVIDIA B200, 1 to 8 per test
- CPUs: 2 × INTEL(R) XEON(R) PLATINUM 8570, 224 CPUs
- Memory: 2015.5 GiB DDR5 (32 × 64 GiB)
- Kernel: 7.0.0-1016-nvidia
- Local disk: ext4 on NVMe, 91 GiB/s parallel direct read
- S3: SeaweedFS, 19 GiB/s parallel GET with s5cmd
- NFS: multipath, nconnect=32, 38 GiB/s parallel direct read with fio
- runai_model_streamer: 0.18
- instanttensor: 0.2.3
- vllm: 0.34.0rc1.dev1163+geff4de9be
- torch: 2.14.0

## Results

Load time in seconds. Each cell is Model Streamer vs InstantTensor, with the streamer's lead in brackets.

| Model | Local NVMe | NFS (multipath) | S3 (SeaweedFS) |
|---|---|---|---|
| Qwen3-32B, TP=1 | **1.53** vs 2.50 (1.63x) | **3.28** vs 7.01 (2.14x) | **4.07** vs 6.72 (1.65x) |
| Qwen3-Next-80B, TP=2 | **4.68** vs 6.36 (1.36x) | **8.55** vs 9.53 (1.11x) | **10.34** vs 14.70 (1.42x) |
| Nemotron 3.5 Super VL 120B, TP=4 | **4.15** vs 4.79 (1.15x) | **10.26** vs 14.40 (1.40x) | **14.00** vs 20.83 (1.49x) |
| DeepSeek-R1, TP=8 | **10.73** vs 11.04 (1.03x) | **28.04** vs 41.91 (1.49x) | **41.01** vs 70.46 (1.72x) |

### Local NVMe

| Model | Destination | Loader | Load time (s) | Throughput (GiB/s) |
|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | InstantTensor | 2.50 | 24.4 |
| | | **Model Streamer** | **1.53** | **39.9** |
| Qwen3-Next-80B | 2 × B200 | InstantTensor | 6.36 | 23.8 |
| | | **Model Streamer** | **4.68** | **32.4** |
| Nemotron 3.5 Super VL 120B | 4 × B200 | InstantTensor | 4.79 | 48.4 |
| | | **Model Streamer** | **4.15** | **55.9** |
| DeepSeek-R1 | 8 × B200 | InstantTensor | 11.04 | 58.1 |
| | | **Model Streamer** | **10.73** | **59.8** |

### NFS (multipath)

| Model | Destination | Loader | Load time (s) | Throughput (GiB/s) |
|---|---|---|---|---|
| Qwen3-32B | 1 × GPU | InstantTensor | 7.01 | 8.7 |
| | | **Model Streamer** | **3.28** | **18.6** |
| Qwen3-Next-80B | 2 × GPU | InstantTensor | 9.53 | 15.9 |
| | | **Model Streamer** | **8.55** | **17.7** |
| Nemotron 3.5 Super VL 120B | 4 × GPU | InstantTensor | 14.40 | 16.1 |
| | | **Model Streamer** | **10.26** | **22.6** |
| DeepSeek-R1 | 8 × GPU | InstantTensor | 41.91 | 15.3 |
| | | **Model Streamer** | **28.04** | **22.9** |

### S3 (SeaweedFS)

| Model | Destination | Loader | Load time (s) | Runs (s) | Throughput (GiB/s) |
|---|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | download + InstantTensor | 6.72 | 6.72, 6.71, 7.67 | 9.1 |
| | | **Model Streamer** | **4.07** | 4.07, 4.08, 3.78 | **15.0** |
| Qwen3-Next-80B | 2 × B200 | download + InstantTensor | 14.70 | 16.14, 14.70, 14.32 | 10.3 |
| | | **Model Streamer** | **10.34** | 10.89, 10.26, 10.34 | **14.7** |
| Nemotron 3.5 Super VL 120B | 4 × B200 | download + InstantTensor | 20.83 | 19.76, 20.83, 20.98 | 11.1 |
| | | **Model Streamer** | **14.00** | 14.12, 13.79, 14.00 | **16.6** |
| DeepSeek-R1 | 8 × B200 | download + InstantTensor | 70.46 | 72.79, 69.47, 70.46 | 9.1 |
| | | **Model Streamer** | **41.01** | 41.01, 41.09, 40.82 | **15.6** |

InstantTensor reads local files only, so the model is first downloaded to local disk with s5cmd and then loaded; the time is the two together. The download is about 15 to 16 s of Nemotron's 20.83 s and 58 to 62 s of DeepSeek's 70.46 s.

### GPU memory left for the KV cache

| Model | Destination | InstantTensor (GiB per GPU) | Model Streamer (GiB per GPU) | Difference per GPU | Difference in total |
|---|---|---|---|---|---|
| Qwen3-32B | 1 × B200 | 107.25 | 107.25 | 0 | 0 |
| Qwen3-Next-80B | 2 × B200 | 93.91 | 94.52 | +0.61 GiB | +1.2 GiB |
| Nemotron 3.5 Super VL 120B | 4 × B200 | 50.81 | 51.42 | +0.61 GiB | +2.4 GiB |
| DeepSeek-R1 | 8 × B200 | 84.11 | 84.71 | +0.60 GiB | +4.8 GiB |
