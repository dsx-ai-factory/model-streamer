#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The daily run: the same four models with every loader inside vLLM, from local disk and from S3, in one
# report.
#
#     benchmarks/suite.sh MODELS_DIR [s3://BUCKET[/PREFIX]] [bench.py options]
#
#     Qwen3-32B                    on one GPU
#     Qwen3-Next-80B               on 2 GPUs, in tensor parallel
#     Nemotron 3.5 Super VL 120B   on 4 GPUs
#     DeepSeek-R1                  on 8 GPUs
#
# It needs vllm installed. With STANDALONE=1 the loaders are also measured on their own, without vLLM: the
# same loads to the same GPUs, and DeepSeek-R1 to host memory. A case that needs more GPUs than the machine
# has is left out with a note.
#
# MODELS_DIR is where the models are. One that is missing there is downloaded, from the bucket when it has
# the model and from Hugging Face otherwise. A model that the directory has no room for is left out with a
# note, and the others still run.
#
# With a bucket, the cases are also run from S3, for the models the bucket holds, each under its name
# (s3://BUCKET/Qwen3-32B/...). Nothing is uploaded: a model that is not there is left out of the S3 half
# with a note. The endpoint and credentials come from the environment (AWS_ENDPOINT_URL,
# AWS_ACCESS_KEY_ID, ...). Without a bucket only the local disk is used.
#
# Anything after that is passed on to every bench.py run:
#
#     benchmarks/suite.sh /mnt/models s3://bench --repeats 1 --loaders safetensors,streamer
#
# Optional environment variables:
#
#     STANDALONE   1 also runs the standalone cases                  (default: the cases inside vLLM only)
#     OUT_DIR      a directory named after the date is made in it   (default: bench_suite)
#     SCRATCH_DIR  where an S3 model is downloaded to for the loaders that read only local files
#                                                                   (default: MODELS_DIR/bench_scratch)
#     PYTHON       the Python that has the loaders installed        (default: python3)
#     S3_OPTIONS        bench.py options for the S3 runs in one process, for example the number of S3
#                       clients that suits the bucket: --env RUNAI_STREAMER_OBJ_CONCURRENCY=4
#     S3_MULTI_OPTIONS  the same for the S3 runs to several GPUs, where the setting is per rank
set -euo pipefail

# The models: Hugging Face repository, revision, how many *.safetensors files it has and their size in GiB.
# A model's name is the last part of its repository. The revision is pinned so that every run loads the same
# bytes.
MODELS=(
    "Qwen/Qwen3-32B                                       9216db5781bf21249d130ec9da846c4624c16137   17   62"
    "Qwen/Qwen3-Next-80B-A3B-Instruct                     9c7f2fbe84465e40164a94cc16cd30b6999b0cc7   41  152"
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16   fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe   64  232"
    "deepseek-ai/DeepSeek-R1                              56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad  163  642"
)
QWEN=Qwen3-32B QWEN_NEXT=Qwen3-Next-80B-A3B-Instruct NEMOTRON=NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
DEEPSEEK=DeepSeek-R1
# What vLLM needs to start a model; none of it changes how the weights are loaded.
NEMOTRON_VLLM='--vllm-args {"trust_remote_code":true,"skip_tokenizer_init":false}'
DIST=safetensors_dist,instanttensor_dist,streamer_dist
VLLM=vllm_safetensors,vllm_instanttensor,vllm_streamer
VLLM_DIST=vllm_dist_safetensors,vllm_dist_instanttensor,vllm_dist_streamer
# One line per bench.py run: a name for it, the model, the GPUs it loads to (0 is host memory; more than
# one is that many ranks, one GPU each), and the options bench.py is run with. The cases named vllm* load
# inside vLLM; the others are the standalone ones, which run with STANDALONE=1.
CASES=(
    "gpu             $QWEN       1  --tests safetensors_cuda,instanttensor_cuda,streamer_cuda"
    "multi_gpu       $QWEN_NEXT  2  --tests $DIST"
    "multi_gpu       $NEMOTRON   4  --tests $DIST"
    "multi_gpu       $DEEPSEEK   8  --tests $DIST"
    "cpu             $DEEPSEEK   0  --tests safetensors_cpu,streamer_cpu"
    "vllm_gpu        $QWEN       1  --tests $VLLM"
    "vllm_multi_gpu  $QWEN_NEXT  2  --tests $VLLM_DIST"
    "vllm_multi_gpu  $NEMOTRON   4  --tests $VLLM_DIST $NEMOTRON_VLLM"
    "vllm_multi_gpu  $DEEPSEEK   8  --tests $VLLM_DIST"
)

usage() {  # this file's opening comment
    sed -n '5,/^set -euo pipefail$/p' "$0" | sed '$d; s/^# \{0,1\}//'
    exit 2
}

s5() {  # s5cmd against the endpoint the environment names, as the streamer and bench.py use it
    local endpoint=${AWS_ENDPOINT_URL_S3:-${AWS_ENDPOINT_URL:-${S3_ENDPOINT_URL:-}}}
    s5cmd ${endpoint:+--endpoint-url "$endpoint"} "$@"
}

model() {  # set repo, revision, files and gib to those of the model named $1
    local entry
    for entry in "${MODELS[@]}"; do
        read -r repo revision files gib <<< "$entry"
        [ "${repo##*/}" = "$1" ] && return
    done
    echo "no model named $1 in MODELS" >&2
    exit 1
}

free_gib() {  # the whole GiB free on the filesystem of a directory
    echo $(($(df --output=avail -B1 "$1" | tail -1) / 1073741824))
}

on_disk() {  # whether MODELS_DIR has all of the model's files
    [ "$(find "$MODELS_DIR/$1" -maxdepth 1 -name '*.safetensors' 2> /dev/null | wc -l)" -eq "$files" ]
}

in_bucket() {  # whether the bucket has all of the model's files
    [ -n "$S3_ROOT" ] && [ "$(s5 ls "$S3_ROOT/$1/*.safetensors" 2> /dev/null | wc -l)" -eq "$files" ]
}

fetch() {  # make MODELS_DIR hold the model named $1: from the bucket when it is there, from Hugging Face otherwise
    local name=$1 dir=$MODELS_DIR/$1 more
    on_disk "$name" && return
    # into a directory of its own first, so that an interrupted download is never taken for the model
    rm -rf "$dir.partial"
    mkdir -p "$dir.partial"
    if in_bucket "$name"; then
        echo "downloading $name from $S3_ROOT to $dir"
        s5 cp "$S3_ROOT/$name/*.safetensors" "$dir.partial/" > /dev/null
        for more in '*.json' '*.py' '*.jinja'; do  # config.json and the model's own code, for the vLLM tests
            s5 cp "$S3_ROOT/$name/$more" "$dir.partial/" > /dev/null 2>&1 || true
        done
    else
        if ! command -v hf > /dev/null; then
            echo "downloading $repo needs hf on PATH (pip install huggingface_hub)" >&2
            exit 1
        fi
        echo "downloading $repo from Hugging Face to $dir"
        HF_HUB_OFFLINE=0 hf download "$repo" --revision "$revision" --local-dir "$dir.partial" \
            --include '*.safetensors' '*.json' '*.py' '*.jinja' > /dev/null
        rm -rf "$dir.partial/.cache"
    fi
    mkdir -p "$dir"
    mv "$dir.partial"/* "$dir/"
    rm -rf "$dir.partial"
}

in_s3() {  # whether the case $1 of the model named $2 can run from the bucket; says why when it cannot
    local case=$1 name=$2
    if ! in_bucket "$name"; then
        echo "$S3_ROOT/$name does not hold its $files files"
    elif [ "$gib" -gt "$(free_gib "$SCRATCH_DIR")" ]; then  # the loaders that read only local files download it
        echo "downloading it during the run needs $gib GiB and $SCRATCH_DIR has $(free_gib "$SCRATCH_DIR") GiB free"
    elif [[ $case == vllm* ]] && ! s5 ls "$S3_ROOT/$name/config.json" > /dev/null 2>&1; then
        echo "$S3_ROOT/$name has no config.json, which vLLM needs"
    else
        return 0
    fi
    return 1
}

failed=() ran=()
bench() {  # one bench.py run. Leaving 3 means the model does not fit there on this machine: not a failure.
    local name=$1 status=0
    shift
    echo
    echo "=== $name"
    rm -f "$OUT/$name.json"  # a case that gives no results must not report an older run's
    "$PYTHON" "$HERE/bench.py" "$@" --out "$OUT/$name.json" --log-dir "$OUT/logs_$name" || status=$?
    ran+=("$name")
    if [ "$status" = 3 ]; then
        echo "left $name out: the model does not fit there on this machine"
    elif [ "$status" != 0 ]; then
        failed+=("$name")
    fi
}

[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || usage
MODELS_DIR=$1
shift
S3_ROOT=
if [[ ${1:-} == s3://* ]]; then
    S3_ROOT=${1%/}
    shift
    command -v s5cmd > /dev/null || { echo "a bucket needs s5cmd on PATH (pip install s5cmd)" >&2; exit 1; }
fi
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
SCRATCH_DIR=${SCRATCH_DIR:-$MODELS_DIR/bench_scratch}
OUT=${OUT_DIR:-bench_suite}/$(date +%F)
mkdir -p "$OUT"
[ -d "$MODELS_DIR" ] || mkdir -p "$MODELS_DIR"
[ -z "$S3_ROOT" ] || mkdir -p "$SCRATCH_DIR"  # only the S3 half writes there; the models may be read-only
OUT=$(cd "$OUT" && pwd)
# the GPUs the loads can use, as bench.py counts them: with CUDA_VISIBLE_DEVICES that is fewer than the machine has
GPUS=$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())' 2> /dev/null || echo 0)
STANDALONE=${STANDALONE:-}
[ "$STANDALONE" != 0 ] || STANDALONE=
# bench.py refuses a test it is asked for by name when its loader is missing, so the vLLM cases are left out here
vllm=yes
if ! "$PYTHON" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("vllm") is None)'; then
    if [ -z "$STANDALONE" ]; then
        echo "vllm is not installed in $PYTHON (pip install vllm); STANDALONE=1 runs the standalone cases," \
            "which do not need it" >&2
        exit 1
    fi
    echo "leaving the vLLM cases out: vllm is not installed in $PYTHON"
    vllm=
fi

# The cases this machine can run, with their models downloaded where they are missing.
cases=()
for entry in "${CASES[@]}"; do
    read -r case name gpus options <<< "$entry"
    model "$name"
    if [[ $case == vllm* ]] && [ -z "$vllm" ]; then
        continue
    elif [[ $case != vllm* ]] && [ -z "$STANDALONE" ]; then
        continue
    elif [ "$gpus" -gt "$GPUS" ]; then
        echo "leaving ${name}_$case out: it needs $gpus of the GPUs and this machine has $GPUS"
    elif ! on_disk "$name" && [ "$gib" -gt "$(free_gib "$MODELS_DIR")" ]; then
        echo "leaving ${name}_$case out: $name is not in $MODELS_DIR, and its $gib GiB do not fit the" \
            "$(free_gib "$MODELS_DIR") GiB free there"
    else
        fetch "$name"
        cases+=("$entry")
    fi
done
if [ ${#cases[@]} -eq 0 ]; then
    echo "nothing to run on this machine" >&2
    exit 1
fi

for source in disk ${S3_ROOT:+s3}; do  # every case from local disk, then every case from S3
    for entry in "${cases[@]}"; do
        read -r case name gpus options <<< "$entry"
        model "$name"
        [ "$gpus" -gt 1 ] && options="--nproc $gpus $options"
        # shellcheck disable=SC2086  # the case's options are split on purpose
        if [ "$source" = disk ]; then
            bench "${name}_$case" "$MODELS_DIR/$name" $options "$@"
        elif ! why=$(in_s3 "$case" "$name"); then
            echo "leaving ${name}_$case out of the S3 half: $why"
        else
            tuned=${S3_OPTIONS:-}
            [ "$gpus" -gt 1 ] && tuned=${S3_MULTI_OPTIONS:-}
            bench "${name}_${case}_s3" "$S3_ROOT/$name" $options $tuned --ref-dir "$MODELS_DIR/$name" \
                --scratch-dir "$SCRATCH_DIR" "$@"
        fi
    done
done

results=()
for name in "${ran[@]}"; do
    [ ! -f "$OUT/$name.json" ] || results+=("$OUT/$name.json")
done
if [ ${#results[@]} -gt 0 ]; then
    echo
    PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH} "$PYTHON" -m benchmark.markdown "${results[@]}" \
        --out "$OUT/report.md"
fi
if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}" >&2
    exit 1
fi
