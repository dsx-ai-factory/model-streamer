#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure how fast a model loads here, as a share of what this machine can do.

Linux only. Needs torch, safetensors and runai_model_streamer (torch with NCCL for --nproc).

    python3 bench.py /mnt/models/Qwen3-8B                  the streamer, to host memory and to one GPU
    python3 bench.py /mnt/models/Qwen3-8B --device cuda    to one GPU only
    python3 bench.py /mnt/models/Qwen3-8B --nproc 8        to the GPUs of 8 ranks on this node
    python3 bench.py /mnt/models/Qwen3-8B --loaders all    compared with safetensors and InstantTensor
    python3 bench.py /mnt/models/Qwen3-8B --vllm           and the same loads inside vLLM
    python3 bench.py s3://bucket/Qwen3-8B                  the same from S3

By default only the streamer is measured, on its own. Every run is a fresh process on a cold page
cache, and its tensors are checked against safetensors. suite.sh is the daily run of three models, with one report.
The tests, the machine profile and the results file are described in README.md next to this script.
"""
import argparse
import importlib.util
import json
import os
import sys

from benchmark import DEFAULT_PROFILE, LOADERS, SCRATCH, TESTS, VALIDATE


def check_installed():
    """Say what is missing before anything runs, instead of failing inside the first measured process."""
    needed = {"torch": "torch", "safetensors": "safetensors", "runai_model_streamer": "runai-model-streamer"}
    missing = [pip for module, pip in needed.items() if importlib.util.find_spec(module) is None]
    if not missing:
        return
    lines = [f"bench.py needs {', '.join(missing)} in this Python ({sys.executable}):"]
    if "runai-model-streamer" in missing:
        lines += ["    the streamer to measure is not installed. Install your build of it, or the latest release:",
                  "        pip install runai-model-streamer"]
    if "safetensors" in missing:
        requirements = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
        lines += [f"    pip install -r {requirements}"]
    if missing == ["torch"]:
        lines += ["    torch comes with the streamer; reinstall the streamer, or install torch"]
    sys.exit("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", metavar="MODEL",
                    help="directory with *.safetensors files, or s3://bucket/prefix")
    ap.add_argument("--model-dir", help=argparse.SUPPRESS)  # the older spelling of MODEL
    ap.add_argument("--nproc", type=int, help="run the distributed tests on this many ranks, one GPU each")
    ap.add_argument("--device", choices=("cpu", "cuda"),
                    help="single-process tests to this destination only (default: both)")
    ap.add_argument("--loaders", default="",
                    help=f"the loaders to measure, a comma list of: {', '.join(LOADERS)}; or all (default: streamer)")
    ap.add_argument("--vllm", dest="in_vllm", action="store_true",
                    help="also time the same loads inside vLLM (needs vllm installed)")
    ap.add_argument("--tests", default="", help=f"comma list of: {', '.join(TESTS)}")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="set for every measured process (repeatable)")
    ap.add_argument("--clean-env", action="store_true",
                    help="run measured processes with a clean environment, keeping only essentials and --env")
    ap.add_argument("--vllm-args", default="", metavar="JSON",
                    help='extra vLLM engine options for the vLLM tests, e.g. \'{"trust_remote_code": true}\'')
    ap.add_argument("--ref-dir", help="local copy of an s3:// model, for tensor names and validation "
                                      "(default: downloaded once to the scratch directory)")
    ap.add_argument("--scratch-dir", help=f"where an s3:// model is downloaded to (default: {SCRATCH} here)")
    ap.add_argument("--profile", help=f"machine profile from calibrate.py (default: {DEFAULT_PROFILE} here, "
                                      "made by calibrating first when it is missing)")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="never calibrate; without a profile the ceiling columns are empty")
    ap.add_argument("--validate", default=str(VALIDATE), metavar="N|all",
                    help=f"tensors compared byte for byte with safetensors per run, or all (default: {VALIDATE})")
    ap.add_argument("--strict", action="store_true",
                    help="also check the machine and the load's integrity around each run (see the README), "
                         "and fail a run with any warning: wrong-looking runs give a nonzero exit, not a footnote")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="bench_results.json")
    ap.add_argument("--log-dir", help="keep each run's stdout/stderr here")
    ap.add_argument("--child", help=argparse.SUPPRESS)  # set for a measured process
    a = ap.parse_args()
    if a.model and a.model_dir:
        ap.error("give MODEL once")
    a.model_dir = a.model or a.model_dir
    if not a.model_dir:
        ap.error("MODEL is required")
    if a.validate != "all" and not a.validate.isdigit():
        ap.error("--validate must be a number of tensors, or all")
    if a.nproc is not None and a.nproc < 1:
        ap.error("--nproc must be at least 1")
    a.loaders = list(LOADERS) if a.loaders == "all" else [x for x in a.loaders.split(",") if x]
    for name in a.loaders:
        if name not in LOADERS:
            ap.error(f"unknown loader {name}; choose from {', '.join(LOADERS)}, or all")
    try:
        a.vllm_args = json.loads(a.vllm_args) if a.vllm_args else {}
    except ValueError as e:
        ap.error(f"--vllm-args is not JSON: {e}")
    if not isinstance(a.vllm_args, dict):
        ap.error("--vllm-args must be a JSON object")
    if a.nproc and a.device:
        ap.error("--device is for the single-process tests; --nproc loads to the GPUs")
    if not sys.platform.startswith("linux"):
        sys.exit("bench.py needs Linux")
    if a.child:
        from benchmark import worker
        worker.main(a)
    else:
        check_installed()
        from benchmark import runner
        runner.main(a)


if __name__ == "__main__":
    main()
