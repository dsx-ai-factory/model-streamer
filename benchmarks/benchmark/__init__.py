# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The load benchmark behind bench.py. See ../README.md."""
import os

GIB = 2**30
# The loaders that are compared, in the order they are reported, with the name each is shown under.
LOADERS = {"safetensors": "Safetensors", "instanttensor": "InstantTensor", "streamer": "Model Streamer"}

# Each test is one loader bringing the whole model to one destination: host memory ("cpu"), one GPU ("cuda"), or
# every rank's GPU on --nproc ranks ("dist"). How each one loads is the `load` function in worker.py.
TESTS = {
    "safetensors_cpu": {"loader": "safetensors", "device": "cpu"},
    "streamer_cpu": {"loader": "streamer", "device": "cpu"},
    "safetensors_cuda": {"loader": "safetensors", "device": "cuda"},
    "instanttensor_cuda": {"loader": "instanttensor", "device": "cuda"},
    "streamer_cuda": {"loader": "streamer", "device": "cuda"},
    "safetensors_dist": {"loader": "safetensors", "device": "cuda", "dist": True},
    "instanttensor_dist": {"loader": "instanttensor", "device": "cuda", "dist": True},
    "streamer_dist": {"loader": "streamer", "device": "cuda", "dist": True},
    # The same loaders inside a vLLM engine start, on one GPU and with tensor parallelism over --nproc ranks.
    # What is timed is vLLM's weight loading step. They need vllm installed and the model's config.json.
    "vllm_safetensors": {"loader": "safetensors", "device": "cuda", "vllm": True},
    "vllm_instanttensor": {"loader": "instanttensor", "device": "cuda", "vllm": True},
    "vllm_streamer": {"loader": "streamer", "device": "cuda", "vllm": True},
    "vllm_dist_safetensors": {"loader": "safetensors", "device": "cuda", "vllm": True, "dist": True},
    "vllm_dist_instanttensor": {"loader": "instanttensor", "device": "cuda", "vllm": True, "dist": True},
    "vllm_dist_streamer": {"loader": "streamer", "device": "cuda", "vllm": True, "dist": True},
}
# How vLLM is told to load with each loader. The streamer gets vLLM's "distributed" loader option, which
# makes the GPU its destination; without it the streamer loads to host memory and vLLM copies from there.
VLLM_OPTIONS = {
    "safetensors": {"load_format": "safetensors"},
    "instanttensor": {"load_format": "instanttensor"},
    "streamer": {"load_format": "runai_streamer", "model_loader_extra_config": {"distributed": True}},
}


def loader_of(test):
    return TESTS[test]["loader"]


def group_of(test):
    """What a test is compared within: its destination ("cpu", "cuda" or "dist"), and for a vLLM test
    "vllm" or "vllm_dist"."""
    place = "dist" if TESTS[test].get("dist") else TESTS[test]["device"]
    return {"cuda": "vllm", "dist": "vllm_dist"}[place] if is_vllm(test) else place


def is_vllm(test):
    """A test that starts a vLLM engine."""
    return bool(TESTS[test].get("vllm"))


def is_dist(test):
    """A test that runs on --nproc ranks under torchrun."""
    return bool(TESTS[test].get("dist"))


DEFAULT_PROFILE = "machine_profile.json"
VALIDATE = 20  # tensors compared byte for byte per run (across the ranks, for the distributed test)
VALIDATE_MAX_MIB = 128  # the largest tensor picked for that
TIMEOUT_S = 3600  # allowed per run
SCRATCH = "bench_scratch"  # where an s3:// model is downloaded to, unless --scratch-dir says otherwise
S3_CALIBRATE_GIB = 64  # how much of an s3:// model an automatic calibration reads
QUIET_S = 1.0  # how long a run watches the disk after its clock stopped
BUSY_S = 0.25  # CPU seconds, and
BUSY_SHARE = 0.01  # share of the time, that a thread the load started may still use after the clock, until validation ends
QUIET_READ_MAX = 0.005  # of the model: more than this read from disk in that time is work done after the clock
DISK_READ_MIN = 0.98  # a cold load from local disk that reads less of the model than this from the disk got the rest from memory
LEFT_MAX_BYTES = 64 << 20  # more /dev/shm or locked memory in use after a run than before it is left by the run
LEFT_WAIT_S = 15  # how long GPU memory and processes are given to go after a run
GPU_IDLE_GIB = 1.0  # a GPU with more than this in use before the run is taken to be used by something else
SKIPPED = 3  # exit status of a run that measured nothing because the model does not fit where it was to go

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(BENCH_DIR, "bench.py")  # what a measured process is started with
CALIBRATE = os.path.join(BENCH_DIR, "calibrate.py")
