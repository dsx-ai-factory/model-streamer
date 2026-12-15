# Local development

This guide gets you from a fresh clone to a passing test run. Sections 1 to 6 need only a laptop: no GPU and
no cloud account, with CPU tensors throughout. Section 7 covers the same work on a GPU machine or a remote
cluster, for changes that touch the device path.

Most changes need no GPU. The GPU path differs from the CPU path in where the data lands (a `cuda:0` tensor
instead of a CPU tensor), so you can work on almost every part of the project without one and use a GPU
machine to confirm the result.

## What you need

- Git, and a fork of the repository.
- Docker (Docker Desktop on macOS or Windows, Docker Engine on Linux), with at least 8 GB of memory and
  about 20 GB of free disk. The native build is Linux-only, so on macOS and Windows every build and test
  command runs inside the devcontainer.
- Optional: VS Code with the Dev Containers extension, or the
  [devcontainer CLI](https://github.com/devcontainers/cli).

Nothing else is installed on your host. The container provides bazel, GCC, Python 3.11 and the test services.

## 1. Clone and open the devcontainer

```bash
git clone https://github.com/<your-user>/model-streamer.git
cd model-streamer
git remote add -f upstream https://github.com/dsx-ai-factory/model-streamer.git
```

Pick one of the two ways to get a shell inside the container. Option A is much faster the first time.

### Option A: use the prebuilt image (fast start)

CI publishes the development image for both `amd64` and `arm64`. Docker picks the one that matches your
machine, so you download it instead of compiling the toolchain and the cloud SDKs yourself:

```bash
docker pull ghcr.io/dsx-ai-factory/model-streamer/devcontainer:latest
```

From the repository root, `make dev-shell` runs the command below (override the image with `DEV_IMAGE=...`).
`--rm` removes the container when you exit, so the command works from any clone
and never conflicts with an earlier run. The name `ms-dev` lets VS Code find the container while it runs:

```bash
docker run -it --rm --name ms-dev --security-opt seccomp=unconfined \
  -v "$PWD":/workspace -v ms-bazel-cache:/root/.cache -w /workspace \
  ghcr.io/dsx-ai-factory/model-streamer/devcontainer:latest bash
```

- `seccomp=unconfined` lets the io_uring tests run, as in `.devcontainer/devcontainer.json`.
- The `ms-bazel-cache` volume keeps bazel's build cache and pip's download cache across containers.
- Packages installed inside the container (PyTorch and the test dependencies) are removed on exit and installed
  again the next time you run the tests.

The first bazel command downloads the pinned bazel release, so the container needs internet access.

Leave with `exit`. In VS Code you can also use **Dev Containers: Attach to Running Container** on `ms-dev`.

The image is rebuilt when `.devcontainer/` changes on `master`, so `latest` can be newer than your branch.
If you change files under `.devcontainer/`, use Option B.

### Option B: build the image from source

**VS Code:** open the folder and run **Dev Containers: Reopen in Container**.

**devcontainer CLI:**

```bash
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . bash
```

This builds `.devcontainer/Dockerfile` from `ubuntu:20.04`. It compiles OpenSSL, curl, the AWS, Azure and Google
Cloud SDKs and Python 3.11, so the first build is slow (expect much longer than a pull, and plan for it before
the workshop). Later starts reuse Docker's layer cache until the Dockerfile changes.

Every command below runs inside the container, from the repository root.

## 2. Run the Python tests (fastest loop)

```bash
make -C py/runai_model_streamer test-unit
```

This builds the C++ mock library (`libstreamer-mock.so`), installs the Python test dependencies, and runs the
unit tests against the mock. The mock performs no I/O, so these tests check the Python logic only. Expect several
minutes the first time (the build, plus a download of PyTorch and the other dependencies) and seconds after that.
A clean run passes, with some tests skipped for features that need real storage or a GPU.

To run one test module or one test:

```bash
(cd py/runai_model_streamer && \
  STREAMER_LIBRARY=../../cpp/bazel-bin/mock/libstreamer-mock.so \
  python3 -m unittest -b runai_model_streamer.safetensors_streamer.tests.test_alignment)
```

## 3. Run the C++ tests

```bash
make -C cpp test_streamer
```

This runs every C++ test except the S3, GCS and Azure backends, which need their own storage services. To run
one target:

```bash
(cd cpp && bazel test "--config=$(uname -m)" //streamer/impl/streamer:streamer_test --test_output=errors)
```

Use `(cd cpp && bazel query 'tests(//...)')` to list all targets. Every target in the core run should pass.

## 4. Stream a real file on CPU

The unit tests use a mock. To read a real SafeTensors file through the real C++ engine, build the core library
and point the Python package at it:

```bash
make -C cpp build_streamer
pip3 install -e py/runai_model_streamer safetensors
export STREAMER_LIBRARY=$PWD/cpp/bazel-bin/streamer/libstreamer.so
```

If you started the container with `--rm`, the editable install, the exported variable and `/tmp/tiny.safetensors` are gone
after you exit, so repeat these steps in a new container.

Then create a small model file and stream it:

```python
import torch
from safetensors.torch import save_file
from runai_model_streamer import SafetensorsStreamer

save_file({"a": torch.arange(10, dtype=torch.float32), "b": torch.ones(4, 4)}, "/tmp/tiny.safetensors")

with SafetensorsStreamer() as streamer:
    streamer.stream_file("/tmp/tiny.safetensors")
    for name, tensor in streamer.get_tensors():
        print(name, tensor.shape, tensor.device)
```

The tensors arrive on the CPU, which is the default destination. On a GPU machine you would add
`tensor.to("cuda:0")` in the loop, as in the [README](../README.md#usage).

Set `RUNAI_STREAMER_LOG_TO_STDERR=1` and `RUNAI_STREAMER_LOG_LEVEL=DEBUG` to see the engine's logs. All settings
are listed in [environment variables](src/env-vars.md).

## 5. Check before you push

| Check | Command |
| --- | --- |
| Python tests (mock) | `make -C py/runai_model_streamer test-unit` |
| Python tests (real library) | `make -C py/runai_model_streamer test-unit-real` |
| C++ tests | `make -C cpp test_streamer` |
| SPDX headers | `python3 .github/scripts/spdx_headers/spdx_headers.py --fix` |
| Every commit signed off | `git log --format='%h %(trailers:key=Signed-off-by,valueonly)' upstream/master..` |

`make test` at the repository root runs everything, including the filesystem strategy sweep. It takes a long
time, so use it only before a larger change. CI runs it for you on the pull request.

The cloud backends are tested against local fakes (SeaweedFS for S3, fake-gcs-server for GCS, Azurite for
Azure) with `make -C tests s3`, `make -C tests gcs` and `make -C tests azure`. These need more than the steps
above: the matching backend plugin built (`make -C cpp build_s3`, `build_gcs` or `build_azure`), its Python
package installed (`py/runai_model_streamer_s3`, `_gcs` or `_azure`), and its client libraries. Run them only
when you change that backend; CI runs them on your pull request.

## 6. Make a change

1. Pick an issue, or open one. Comment on it so nobody else duplicates the work.
2. Branch from an up-to-date `master`: `git switch -c fix/short-description upstream/master`.
3. Change the code and add a test that fails without your change.
4. Run the checks above.
5. Commit with `git commit -s`. The `Signed-off-by` line is required; see [CONTRIBUTING.md](../CONTRIBUTING.md).
6. Push to your fork and open a pull request. Put `Fixes #<issue>` in the description.

## 7. GPU and remote clusters (optional)

Use this when your change touches the device destination (`device=` in `stream_file`), distributed streaming,
`cpp/device`, or anything else you want to confirm on real CUDA. The CPU workflow above remains the place to
develop; the GPU machine is for confirming.

### Build for the machine that runs it

A wheel is built for one CPU architecture, and the build does not cross-compile. A laptop with Apple silicon
builds `aarch64`, and most GPU clusters are `x86_64`, so do not copy a wheel from one to the other. Choose one:

- **Use the pull-request build.** Every pull request builds both architectures. Download the
  `release-bundle-pr-<run>-<attempt>` artifact from the **Test, Build & Push** run and take the wheel that
  matches the cluster from `wheels/`. This needs no build on your side.
- **Build on the cluster.** Check out your branch on a cluster node (or a build node of the same architecture)
  with Docker, open the devcontainer there, and run `make ci-build COMPONENT=streamer ARCH=$(uname -m)`. The
  wheel is written to `py/runai_model_streamer/dist/`; use that path in the install step below.
- **Just try the SDK.** `pip install runai-model-streamer` installs the released wheel. It does not contain your
  change.

### Stream to a GPU

On the GPU machine, in a clean virtual environment with a CUDA build of PyTorch, install the wheel from where
you put it (`wheels/` in the downloaded artifact, `py/runai_model_streamer/dist/` after a local build, or the
place you copied it to), plus `safetensors` to create the sample file:

```bash
pip install /path/to/runai_model_streamer-*.whl safetensors
```

Create `/tmp/tiny.safetensors` on this machine as in section 4, or copy the file you made there:

```python
import torch
from safetensors.torch import save_file

save_file({"a": torch.arange(10, dtype=torch.float32), "b": torch.ones(4, 4)}, "/tmp/tiny.safetensors")
```

Then stream it to the GPU:

```python
import torch
from runai_model_streamer import SafetensorsStreamer

with SafetensorsStreamer() as streamer:
    streamer.stream_file("/tmp/tiny.safetensors", device="cuda:0")
    for name, tensor in streamer.get_tensors():
        print(name, tensor.device)
```

Without `device=`, tensors arrive on the CPU and you copy each with `tensor.to("cuda:0")`, as in the
[README](../README.md#usage). Passing `device=` lets the engine copy into the device itself. See
[usage](src/usage.md) for the ownership rules of the returned tensors.

### Run the GPU tests

The real-GPU tests live in [`tests/gpu`](../tests/gpu/README.md). They run in a clean CUDA container with GPU
passthrough, so the machine needs Docker with the NVIDIA container toolkit. They install the wheel the way a
user would, so there is no build step on the GPU machine if you bring a wheel. The `make gpu-*` targets come
from the repository root, so the machine also needs a checkout of the same commit as the wheel; the wheel alone
does not contain them.

```bash
make gpu-help
make gpu-test-1gpu WHEEL=/path/to/runai_model_streamer-<version>-py3-none-manylinux_2_28_x86_64.whl
make gpu-test WHEEL=/path/to/wheel.whl
```

`gpu-test-1gpu` skips the rows that need two GPUs. `gpu-test` uses the GPUs the machine has, up to two, so on a
one-GPU machine it also skips those rows; pass `GPUS=2` to require both. Run `make gpu-dry-run WHEEL=...` first
to see what would run; like the tests, it needs `nvidia-smi` and stops on a machine without a GPU. The CPU unit
tests of these tests need no GPU: `make gpu-unit-tests`.

CI runs the same tests nightly and on demand, so you can also trigger them without a GPU of your own:

```bash
gh workflow run nightly-gpu.yaml --ref <your-branch> -f gpus=1
```

Triggering a workflow requires write access to the repository, and the workflow runs a branch of this
repository: it cannot run a commit that exists only in a fork. If you are an outside contributor, ask a
maintainer to push your commit to a branch here and run it.

### Work on the GPU machine over SSH (best for iterating)

If you can SSH into a GPU machine with Docker, develop on it directly. Edits, builds and tests all run there, so
the architecture always matches and there is no wheel to copy. Your laptop is only the editor.

1. Check the machine first: `nvidia-smi` lists the GPUs and `docker run --rm hello-world` works. For
   `make gpu-test` you also need the NVIDIA container toolkit (`docker run --rm --gpus all ubuntu nvidia-smi`).
2. In VS Code, install **Remote - SSH** and **Dev Containers**. Run **Remote-SSH: Connect to Host...** and open a
   clone of your fork on the server.
3. Run **Dev Containers: Reopen in Container**. The container starts on the server's Docker, with the server's
   architecture, and sections 2 to 6 work unchanged.
4. Build the wheel in the container (`make ci-build COMPONENT=streamer ARCH=$(uname -m)`), then run the GPU tests
   from a terminal on the server itself, outside the container, because `make gpu-test` starts its own CUDA
   container through Docker: `make gpu-test-1gpu WHEEL=py/runai_model_streamer/dist/<wheel>`.

Keep long builds and test runs alive across a dropped connection by starting them in `tmux`:

```bash
tmux new -s build
make -C cpp build_streamer
```

Reattach with `tmux attach -t build`. This route needs Docker on the machine. On a scheduler-managed cluster, ssh
into the node your job was given; the session ends with the job. Without Docker, use the wheel route above.

### Working through a remote cluster

If you cannot develop on the machine itself, keep editing and running the CPU tests locally and
move only the wheel and the test command:

1. Build or download the wheel for the cluster's architecture.
2. `scp` it to the cluster, or put it on a shared filesystem. For `make gpu-test`, also clone the repository at
   the same commit there, because the wheel does not contain the test harness.
3. Start an interactive GPU job with your scheduler, with Docker available if you want `make gpu-test`.
4. Run the snippet or the `make gpu-*` command above.

If the cluster does not allow Docker, run the Python snippet directly in a virtual environment. That exercises
the real device copy but not the packaged test suite.

## Where things live

| Path | What it is |
| --- | --- |
| `py/runai_model_streamer/runai_model_streamer` | Python SDK: `SafetensorsStreamer`, `FileStreamer`, `DistributedStreamer` |
| `py/runai_model_streamer/runai_model_streamer/libstreamer` | `ctypes` wrapper around the C API |
| `cpp/streamer/api` | Public C API |
| `cpp/streamer/impl` | The engine: splits requests into chunks, schedules workers, fills buffers |
| `cpp/posix_io` | Local file readers: `sync_buffered`, libaio, io_uring |
| `cpp/s3`, `cpp/gcs`, `cpp/azure` | Object storage plugins, loaded at runtime |
| `cpp/device` | Device destinations: CUDA and a mock |
| `tests/gpu` | Real-GPU tests, run on a GPU machine or by the nightly workflow |
| `cpp/common`, `cpp/utils` | Shared building blocks: queues, thread pools, env parsing, logging |
| `tests` | Integration tests that use the real library and local storage fakes |

## Troubleshooting

- **`docker pull` says `denied` for the prebuilt image:** Docker is sending a saved, expired login for `ghcr.io`.
  The image is public, so run `docker logout ghcr.io` and pull again.
- **`cannot open shared object file` when running Python:** `STREAMER_LIBRARY` is unset or points at a library
  you have not built. Rebuild with the matching `make -C cpp build_streamer` or `build_mock`.
- **io_uring tests skip or fail with `EPERM`:** the container was started without `seccomp=unconfined`. Add
  `--security-opt seccomp=unconfined` to the `docker run` command, or use the devcontainer configuration.
- **`absolute path inclusion(s) found` when compiling:** bazel cached a toolchain generated for an older compiler
  in the `ms-bazel-cache` volume. Run `bazel clean --expunge` in `cpp/`, or use a new volume name.
- **`Prebuilt GCS SDK build input ... changed. Rebuild the devcontainer.`:** the `latest` image was built from a
  different commit than your checkout. Exit the container, then rebuild it from your checkout with Option B on the host, removing the existing
  container: `devcontainer up --remove-existing-container --workspace-folder .`, or **Dev Containers: Rebuild
  Container** in VS Code. Enter the new container with `devcontainer exec --workspace-folder . bash`.
- **Bazel runs out of memory:** raise Docker's memory limit, or add `--jobs=4` to the bazel command.
- **Edits on the host do not show up in the container:** the repository must be bind-mounted at the workspace
  folder. The devcontainer does this by default.
