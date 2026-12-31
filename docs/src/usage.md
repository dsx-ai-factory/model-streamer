## Using Model Streamer

### Streaming

Start streaming models by creating a `SafetensorsStreamer` object that will serve as a context manager. The `SafetensorsStreamer` object opens the readers that read the tensors from the Safetensors file to the CPU memory. Closing the object releases them. You can control how many reads run at once with the environment variable `RUNAI_STREAMER_FS_QUEUE_DEPTH` for a file system and `RUNAI_STREAMER_OBJ_CONCURRENCY` for object storage. `RUNAI_STREAMER_CONCURRENCY` supplies either one when it is unset. See [the environment variables](env-vars.md).

#### Streaming from a file system

If your SafeTensors file resides on a file system, run the following code to load the tensors to the CPU buffer and stream them to the GPU memory:

```python
from runai_model_streamer import SafetensorsStreamer
import torch

file_path = "/path/to/file.safetensors"

device = "cuda"
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"

with SafetensorsStreamer() as streamer:
    streamer.stream_file(file_path)
    for name, tensor in streamer.get_tensors():
        tensor.to(f'{device}:0')
```

> **Note:** Each yielded tensor belongs to you and stays valid after the streamer closes, so it does not need to be cloned - see [Tensor ownership](#tensor-ownership-owned). That is the default. With `owned=False`, or against a streamer older than this guarantee, a retained tensor is overwritten once the buffer it sits in is reused.

#### Streaming from multiple files

To stream tensors from multiple files in parallel use the `streamer.stream_files()` API:

```python
from runai_model_streamer import SafetensorsStreamer
import torch

file_paths = ["/path/to/file-1.safetensors", "/path/to/file-2.safetensors"]

device = "cuda"
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"

with SafetensorsStreamer() as streamer:
    streamer.stream_files(file_paths)
    for name, tensor in streamer.get_tensors():
        tensor.to(f'{device}:0')
```

> **Note:** You can not mix S3 path and file system paths on same `streamer.stream_files()` call.

#### Finding shards and setting a memory budget

`list_safetensors()` returns the sorted paths of the `.safetensors` files directly in a directory or object storage prefix (`s3://`, `gs://` or `az://`). It skips subdirectories. This example streams the shards in `./model` with a 2 GB host buffer budget.

```python
from runai_model_streamer import SafetensorsStreamer, list_safetensors

paths = list_safetensors("./model")
with SafetensorsStreamer() as streamer:
    streamer.stream_files(paths, memory_limit=2_000_000_000)
    for name, tensor in streamer.get_tensors():
        print(name, tensor.shape)
```

`memory_limit` sets the host read buffer budget in bytes for **this process**. It overrides `RUNAI_STREAMER_MEMORY_LIMIT` for this call, including header reads. The streamer never divides it among ranks. A positive value grows to fit the largest read if necessary. Tensors you keep can use additional memory.

Omit `memory_limit` or pass `None` to use the environment setting or default. Use `0` for a buffer sized to the largest read or `-1` for unlimited buffering. See [CPU Memory Capping](#cpu-memory-capping).

#### Loading a subset of tensors (tensor_names)

To load only specific tensors instead of the whole checkpoint, pass `tensor_names` to `stream_file()` / `stream_files()`:

```python
from runai_model_streamer import SafetensorsStreamer

with SafetensorsStreamer() as streamer:
    streamer.stream_file(file_path, tensor_names={"model.layers.0.weight", "model.layers.1.weight"})
    for name, tensor in streamer.get_tensors():
        tensor.to('cuda:0')
```

`tensor_names` is treated as a set - the order it is passed in does not matter, and any container type (list, set, tuple) is accepted. `None` (the default) loads every tensor, unchanged from previous versions. An empty container raises an error, since it is never a useful request.

A name that does not exist in the checkpoint raises an error. A corrupted file is rejected even if the corrupted tensor is excluded by the filter - validation runs against the whole file regardless of what is requested.

When streaming from multiple files, a requested name that exists in more than one file also raises an error - which file it should come from would be ambiguous. This only applies when `tensor_names` is used; loading a whole checkpoint with a name duplicated across files (`tensor_names=None`) is unaffected.

#### Excluding tensors (exclude_tensor_names)

To load every tensor except a specific set (for example, skipping giant CPU-resident tables during a GPU pass), pass `exclude_tensor_names` to `stream_file()` / `stream_files()`:

```python
from runai_model_streamer import SafetensorsStreamer

with SafetensorsStreamer() as streamer:
    streamer.stream_files(file_paths, exclude_tensor_names={"model.layers.1.engram.embed.weight"})
    for name, tensor in streamer.get_tensors():
        tensor.to('cuda:0')
```

`exclude_tensor_names` is treated as a set - the order does not matter, any container type (set, list, tuple) is accepted, and it is mutually exclusive with `tensor_names`. `None` (the default) loads every tensor. An empty container raises an error (pass `None` to exclude nothing).

Like `tensor_names`, an excluded name that does not exist in the checkpoint raises an error (so a typo cannot silently load a tensor you meant to skip), and an excluded name that appears in more than one file also raises an error. Non-excluded tensors duplicated across files are unaffected. Whole-file header validation still runs on every file, and physical-length (truncation) validation still runs on local files, regardless of which tensors are excluded.

Excluded tensors are never read from storage and do not count toward the largest-tensor sizing floor for host or distributed device buffers.

#### Tensor count and total size (files_to_tensors_metadata, total_size)

`stream_file()` and `stream_files()` read the header of every file before they return. Once they return, and before `get_tensors()` yields anything, two attributes describe what will be streamed:

- `files_to_tensors_metadata` is a `dict`. Each key is the index of a file in the `paths` list (`0`, `1`, ...). With `is_distributed=True` the paths are sorted first, so the index is the file's position in `sorted(paths)`. Each value is a `list` with one entry per tensor that will be streamed from that file, in the order the tensors are stored in the file. An entry has the tensor's `name`, `shape` and `dtype`.
- `total_size` is the number of bytes of all those tensors.

Both reflect `tensor_names` and `exclude_tensor_names`: only kept tensors are listed and counted. A file with no kept tensors keeps its key, with an empty list. Each `stream_files()` call replaces the values of the previous one.

For two files, the first with 3 tensors and the second with 2, `files_to_tensors_metadata` is `{0: [t0, t1, t2], 1: [t3, t4]}`. So `get_tensors()` will yield 5 tensors.

vLLM and SGLang use this to set the length of their loading progress bar, and lmdeploy reads `total_size`. Code outside this project may rely on both attributes, with the shape described here:

```python
from runai_model_streamer import SafetensorsStreamer
from tqdm import tqdm

with SafetensorsStreamer() as streamer:
    streamer.stream_files(file_paths)
    total_tensors = sum(len(tensors) for tensors in streamer.files_to_tensors_metadata.values())
    for name, tensor in tqdm(streamer.get_tensors(), total=total_tensors):
        ...
```

#### Tensor ownership (owned)

Every tensor the streamer yields belongs to the caller. It stays valid for as long as the caller holds it, and the streamer never writes to that memory again:

```python
from runai_model_streamer import SafetensorsStreamer

with SafetensorsStreamer() as streamer:
    streamer.stream_files(file_paths)
    kept = {name: tensor for name, tensor in streamer.get_tensors()}

# still valid here - the streamer has finished and written to nothing the caller holds
```

This is the default (`owned=True`), so a caller does not need to copy a tensor in order to keep it. Loaders that currently clone every tensor defensively can drop that clone.

Pass `owned=False` to get the previous behaviour, where a yielded tensor is a view into a buffer the streamer reuses:

```python
streamer.stream_files(file_paths, owned=False)
```

Under `owned=False` each tensor must be consumed before the iteration advances; anything retained past that point may be overwritten without warning. There is no error and no warning when this happens - the tensors simply hold the wrong bytes. It exists so that a caller depending on the old semantics has a way back, not as a mode to choose.

Two things are *not* controlled by this parameter:

- **Alignment.** Every yielded tensor is aligned for its dtype whatever `owned` is set to, because a tensor at an address its dtype cannot use is unusable either way. Where that is not already true the streamer copies the tensor, so `owned=False` does not mean copy-free.
- **How much memory the streamer uses.** See below.

With a device destination and **without** distributed streaming, `owned` has no effect at all: the tensor is a fresh allocation whatever the flag says, so it is always the caller's to keep, and the streamer's own read buffers are reused either way.

Distributed streaming is different. There the tensor is a view into a staging buffer that the next broadcast overwrites, and `owned=True` is what turns it into a copy of its own. So on that path `owned=False` really does hand back borrowed memory.

#### Distributed streaming

##### Use case and motivation

Distributed streaming is for multiple processes which are reading the same file list, e.g., the default loader of vLLM loading model weights on multiple devices.

When reading from a file system, the operating system page cache optimizes the reading by storing pages in the cache, so files are read from storage only once. However, reading from object storage cannot utilize the page cache, leading to multiple reads from storage and long loading times.

Distributed streaming is designed to solve this problem by dividing the reading workload between the multiple processes, where each process reads a unique portion of the files and then distributes its share to the other processes.

##### Usage

```python
from runai_model_streamer import SafetensorsStreamer
import torch

file_paths = ["/path/to/file-1.safetensors", "/path/to/file-2.safetensors"]

tensors = {}
device = "cuda:0"
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu:0"

with SafetensorsStreamer() as streamer:
    streamer.stream_files(file_paths, s3_credentials=None, device=device, is_distributed=True)
    for name, tensor in streamer.get_tensors():       
       tensors[name] = tensor # already on {device}:0, and yours to keep
```

##### Requirements

Distributed streaming allocates reusable staging buffers on each device. Under the default `owned=True` each tensor is copied out of them before it is yielded, so it is yours to keep. With `owned=False` the yielded tensor is a view into a staging buffer and the next broadcast overwrites it, so it must be cloned to be used outside the loop.
 
The memory requirements for the staging buffers is twice the size of the largest tensor in the files

Distributed streaming is based on a torch distributed group and the broadcast operation.
The backend of the torch group must support the broadcast operation.

The performance gain depends on the type of backend and the communication between devices.
The nccl backend with nvlink between devices is most suitable for distributed streaming.

##### Control

Distributed streaming is enabled by default when streaming from object storage to CUDA and XPU devices.
It is possible to disable distributed streaming by setting `RUNAI_STREAMER_DIST=0`

It is possible to force distributed streaming for other cases by setting `RUNAI_STREAMER_DIST=1`

##### Global and local modes

In local mode, the processes on each node divide the entire workload among themselves.

In global mode, the workload is divided between all the processes on all the nodes.

For example, with 2 nodes and 16 processes (8 processes on each node), each process reads 1/8 of the workload in local mode and 1/16 in global mode.

The mode should be selected according to the communication speed between the nodes.
By default, distributed streaming is done in local mode.
To enable global mode, set `RUNAI_STREAMER_DIST_GLOBAL=1`.

##### tensor_names and exclude_tensor_names must be identical on every rank

When using `tensor_names` (see [Loading a subset of tensors](#loading-a-subset-of-tensors-tensor_names)) or `exclude_tensor_names` (see [Excluding tensors](#excluding-tensors-exclude_tensor_names)) with `is_distributed=True`, every rank must be given the exact same set of names - distributed streaming assumes every rank is reading the same selection from the checkpoint.

> **Warning:** This is not checked or enforced. If ranks are given different `tensor_names` or `exclude_tensor_names`, the most likely outcome is a **hang**, not a clean error: ranks end up needing a different number of broadcast rounds, so a rank that finishes early leaves the others waiting on a collective operation that will never complete, until it times out (`RUNAI_STREAMER_DIST_TIMEOUT`, default 600 seconds). Compute the selection identically on every rank (e.g. derive it from the same source, such as a shard index) - do not rely on this being caught for you.

#### Streaming from S3

> **Note:** Streaming models from S3 requires the installation of the streamer S3 package, as can be found [here](#s3CapabilityInstallation).

To load tensors from object storage, replace the file path in the code above with your S3 path, e.g.:

```python
file_path = "s3://my-bucket/my/file/path.safetensors"
```

#### S3 authentication

###### Authentication via AWS CPP SDK (default)

By default, the S3 client in `libstreamers3.so` authenticates itself using the AWS C++ SDK's default credential provider chain. No boto3 session is created.

Credentials are resolved from any of the following:

1. Environment variables `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`

2. Credentials file `~/.aws/credentials`

3. Temporary credentials generated by AWS Security Token Service (STS) and passed as environment variables `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`

If IAM role assumption is needed, session token should be created using the AWS Security Token Service (STS).

e.g. `aws sts assume-role --role-arn arn:aws:iam::<account_name>:role/<role> --role-session-name ecs-session`

The session token shoud be passed as an environment variable `AWS_SESSION_TOKEN`

To check if IAM role assumption is needed run `aws s3 ls s3://your-bucket-name --region your-region`. If you get a `403 Forbidden` error, you might need an assumed role

###### Authentication via boto3

Setting `RUNAI_STREAMER_NO_BOTO3_SESSION=0` makes the streamer resolve credentials via a boto3 session in Python and pass the resolved credentials to the S3 client in `libstreamers3.so`. This is useful when credentials are only reachable through boto3 (for example an SSO or `credential_process` profile).

###### HTTPS certificate

Custom certificates file can be passed using `AWS_CA_BUNDLE=path/to/ca_file`

The file path can also be configured in the `~/.aws/config` file with `ca_bundle = /path/to/ca_file`. This is honored in both authentication modes.

###### Unsigned requests (public buckets)

To access public S3 buckets that do not require authentication, set:

```bash
export RUNAI_STREAMER_S3_UNSIGNED=1
```

This configures the boto3 client to send unsigned (anonymous) requests, bypassing credential resolution entirely.

#### Using several object storage services in one process

Each object storage service (S3, Google cloud storage, Azure Blob Storage) is served by its own plugin library, loaded when a streamer first reads from that service.

* Streamers that read from different services can run in the same process, for example one streamer on `s3://` paths and another on `gs://` paths. Each loads its own plugin, and ending one does not affect the other.
* One streamer reads from one service. A submission that mixes services, for example `s3://` and `gs://` paths, fails with `UnsupportedBackendMix`.
* A streamer has one set of credentials, one region and one endpoint, which apply to all of its object storage reads. Setting a different set on the same streamer fails with `CredentialsAlreadySet`. To read with different credentials, regions or endpoints, use a separate streamer for each.
* Streamers that read from the same service share its loaded plugin library, but each streamer owns a separate client manager, cancellation scope and in-flight window. Ending one streamer does not stop or remove another streamer's clients.

A manager owns its clients. Workers and file-listing calls borrow clients from that manager and return them for reuse within the same streamer. Destroying a manager with clients still borrowed or being created returns `BusyError` and leaves the manager intact; release the clients and retry. Streamer teardown stops its manager, joins the workers, destroys the manager and its clients, then closes the backend context. A plugin with a process-exit shutdown policy keeps its library and SDK initialization loaded until process exit.

Normal process exit closes native streamers left open before the initialized storage SDKs shut down. Use explicit streamer cleanup to release resources promptly and keep destination buffers alive until cleanup completes.

Upgrade the core and all installed object storage plugins together. The manager entry points are required when a plugin loads; a plugin missing a required entry point reports `ObjPluginLoadError`, and the log identifies the missing symbol.

#### Streaming from Azure Blob Storage

> **Note:** Streaming models from Azure Blob Storage requires the installation of the streamer Azure package, as can be found [here](#azureCapabilityInstallation).

To load tensors from Azure Blob Storage, replace the file path in the code above with your Azure path, e.g.:

```python
file_path = "az://my-container/my/file/path.safetensors"
```

##### Azure Authentication

The streamer supports multiple authentication methods for Azure Blob Storage, checked in this order:

1. **SAS token** (`AZURE_STORAGE_SAS_TOKEN`)
2. **Storage account key** (`AZURE_STORAGE_ACCOUNT_KEY`)
3. **DefaultAzureCredential** (Recommended) — managed identity, Azure CLI, service principal, etc.

###### Default Azure Credential (Recommended)

Set the storage account name and DefaultAzureCredential handles authentication automatically:

```bash
export AZURE_STORAGE_ACCOUNT_NAME="myaccount"
```

The DefaultAzureCredential chain tries multiple authentication methods in order:
1. **Environment variables** (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`) - for service principal authentication
2. **Managed Identity** - recommended when running in Azure (VMs, AKS, App Service, etc.). See [Managed identities for Azure resources](https://learn.microsoft.com/en-us/entra/identity/managed-identities-azure-resources/overview)
3. **Azure CLI** - authenticate via `az login`
4. **Azure PowerShell** - authenticate via `Connect-AzAccount`
5. **Azure Developer CLI** - authenticate via `azd auth login`

See [DefaultAzureCredential](https://learn.microsoft.com/en-us/dotnet/azure/sdk/authentication#defaultazurecredential) for more information.

###### Service Principal Authentication

For automated pipelines and CI/CD, use service principal credentials:

```bash
export AZURE_STORAGE_ACCOUNT_NAME="myaccount"
export AZURE_CLIENT_ID="your-client-id"
export AZURE_TENANT_ID="your-tenant-id"
export AZURE_CLIENT_SECRET="your-client-secret"
```

###### Managed Identity

When running in Azure (VMs, AKS, Azure Functions, etc.), managed identity is used automatically:

```bash
export AZURE_STORAGE_ACCOUNT_NAME="myaccount"
# No additional configuration needed - managed identity is detected automatically
```

###### SAS Token

To authenticate using a Shared Access Signature:

```bash
export AZURE_STORAGE_ACCOUNT_NAME="myaccount"
export AZURE_STORAGE_SAS_TOKEN="sv=2021-08-06&ss=b&srt=co&sp=rl&se=2026-01-01T00:00:00Z&sig=..."
```

> **Note:** The SAS token value should be the query string portion of the SAS URI without the leading `?`.

##### Azure Blob Cache Provider (Experimental)

> **Alpha integration** — [DACS](https://github.com/Azure/dacs) is open-source cache solution alpha with readiness in Azure, and its Python native client is available as an [alpha release on PyPI](https://pypi.org/project/dacs-client/).

The streamer supports pluggable cache providers for Azure Blob Storage. When a compatible cache provider package is installed (e.g., `dacs-client`), it is auto-discovered and loaded at runtime. All blob reads are then routed through the cache provider instead of the Azure SDK, enabling integration with distributed caches to accelerate model loading.

###### How it works

1. Install the cache provider package alongside `runai-model-streamer` (e.g., `pip install dacs-client`)
2. At startup, the streamer checks `RUNAI_STREAMER_EXPERIMENTAL_AZURE_CACHE_LIB`, defaulting to `/opt/cache-client/usr/local/lib/python3.10/dist-packages/py_dacs_client/libStorageDirect.so`. If the path is missing or not a regular file, it is ignored and the streamer auto-discovers the cache library in the `py_dacs_client` package in Python site-packages via `dladdr`
3. The library is loaded via `dlopen` and the `blob_read` symbol is resolved
4. All subsequent Azure blob reads are served through the cache provider
5. If no cache provider is installed, reads go directly to Azure Blob Storage — no regression

###### Disabling the cache

To disable the cache provider even when it is installed, set:

```bash
export RUNAI_STREAMER_EXPERIMENTAL_AZURE_CACHE_ENABLED=0
```

This is the recommended way to disable caching in case of issues.

###### Implementing a cache provider

A cache provider is a shared library that exports a single C function:

```c
#include <stddef.h>
#include <sys/types.h>

extern "C" ssize_t blob_read(
    const char* account,      /* Azure Storage account name */
    const char* container,    /* Azure container name */
    const char* blob,         /* Blob path within the container */
    void* buf,                /* Output buffer (caller-allocated, >= length bytes) */
    size_t offset,            /* Byte offset within the blob */
    size_t length,            /* Number of bytes to read */
    char* error_buf,          /* Caller-owned buffer for NUL-terminated error message */
    size_t error_buf_size     /* Size of error_buf in bytes */
);
```

**Return value:** Number of bytes read on success (should equal `length`), or `-1` on error.

The cache provider has full control over how data is served and cached. The cache provider is responsible for serving data and managing its own cache lifecycle. How data is cached, populated, and evicted is entirely up to the cache provider implementation.

The full API contract is defined in [`cpp/azure/azcache_provider/runai_azcache_provider.h`](../../cpp/azure/azcache_provider/runai_azcache_provider.h). A test reference implementation is available at [`cpp/azure/azcache_provider/simple_file_cache_test.cc`](../../cpp/azure/azcache_provider/simple_file_cache_test.cc).

###### Debugging

Enable debug logging to verify the cache provider is loaded and serving reads:

```bash
export RUNAI_STREAMER_LOG_TO_STDERR=1
export RUNAI_STREAMER_LOG_LEVEL=DEBUG
```

You should see:
```text
AzCacheProvider: auto-discovered cache library: /path/to/site-packages/py_dacs_client/libStorageDirect.so
AzCacheProvider: cache provider loaded successfully from /path/to/...
```

If the library is not found or fails to load, the streamer falls back to direct Azure Blob Storage access.

#### Streaming from Google cloud storage

##### SDK Authentication

GCS SDK backend is provided through the Python package `runai-model-streamer-gcs`.

To authenticate to GCS, there are multiple configuration options:

1. External Credentials: If you set the `RUNAI_STREAMER_GCS_CREDENTIAL_FILE` environment variable, the
   SDK will load credentials from a JSON file at the path specified (eg: service account credentials)
2. Default Credentials: If you set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable, the google-cloud-cpp
   SDK will read application default credentials from a JSON file at the path specified.
3. gcloud credentials: If neither variable is set, the SDK reads the file written by
   `gcloud auth application-default login` (`~/.config/gcloud/application_default_credentials.json`
   on Linux and macOS), if it exists.
4. Metadata Server: If none of the above is found, the SDK attempts to fetch an auth token from
   the GCP metadata server. This is applicable when running on a GCE, GKE or GAE environment.

See [How Application Default Credentials works](https://cloud.google.com/docs/authentication/application-default-credentials)
for more information.

###### Transport Configuration

By default, the GCS SDK backend communicates using the standard HTTP/JSON transport. To achieve significantly higher throughput and lower latency when running within Google Cloud (e.g., GKE or GCE), you can use [gRPC to interact with Cloud Storage](https://docs.cloud.google.com/storage/docs/enable-grpc-api). gRPC utilizes [direct connectivity](https://docs.cloud.google.com/storage/docs/direct-connectivity) between Compute Engine instances and Cloud Storage buckets, bypassing [Google Front Ends (GFEs)](https://docs.cloud.google.com/docs/security/infrastructure/design#google-frontend-service).

To enable the gRPC client, set the following environment variable (Note: this variable strictly requires a numeric boolean value):
* `RUNAI_STREAMER_GCS_USE_GRPC`: Set this to `1` to enable the gRPC transport, or `0` (the default) to use HTTP/JSON.

**Verifying DirectPath Connectivity:**
If you enable gRPC, we highly recommend verifying that direct connectivity is successfully routing your traffic, as it is needed to achieve optimal performance. If direct connectivity is unavailable in your environment, it is best to leave `RUNAI_STREAMER_GCS_USE_GRPC` unset to fall back to the default transport for the best performance.

You can verify your connection by enabling the gRPC core trace logs with the following environment variables:

```bash
export GRPC_VERBOSITY=DEBUG
export GRPC_TRACE=client_channel,xds
```

In the resulting console output, you are looking for metric blocks related to actual file downloads (e.g. `google.storage.v2.Storage/ReadObject`). To know direct connectivity is set, you need to see the `grpc_target` field in those blocks explicitly targeting `google-c2p:///storage.googleapis.com`. If your actual file downloads are instead targeting standard `dns:///storage.googleapis.com` addresses, traffic is going through the standard public Cloud Load Balancers instead of the unproxied DirectPath route, and you should disable the gRPC client. (Note: You may still see `dns:///storage.googleapis.com` targets for background routing lookups like `RouteLookupService/RouteLookup`, which is perfectly normal as long as the `ReadObject` calls use `google-c2p:///`).

###### Troubleshooting

When a read fails, the streamer logs the error the google-cloud-cpp SDK reported, together with the
credential source in use, for example:

```
Failed to read gs://my-bucket/model.safetensors range [0, 8) of request 0: UNAVAILABLE: ... (credentials: application default credentials - the gcloud well-known file if present, otherwise the metadata server)
```

The credential source is also logged at `DEBUG` level when each client is created.

To trace the SDK's authentication, RPC and HTTP calls, set `RUNAI_STREAMER_S3_TRACE=1`. The trace is
printed to stderr. Two google-cloud-cpp variables give finer control, and the streamer leaves them in
effect when they are set:

* `GOOGLE_CLOUD_CPP_ENABLE_TRACING`: a comma-separated list of components to trace, replacing the
  default `auth,rpc,http`
* `GOOGLE_CLOUD_CPP_ENABLE_CLOG`: the minimum severity the SDK prints (for example `DEBUG`), or any
  other value to print everything

The trace is verbose; enable it only to diagnose a failure.

##### HMAC Authentication

S3 compatible HMAC authentication to GCS is provided through the Python package `runai-model-streamer-s3`.

To use HMAC credentials, you can use the S3 backend library, and AWS environment variables.
You should set the following variables:
 * `AWS_ACCESS_KEY_ID`: Set this to the Interoperability Access ID for your GCS bucket
 * `AWS_SECRET_ACCESS_KEY`: Set this to the Interoperability Secret for your GCS bucket
 * `AWS_ENDPOINT_URL`: Set this to `https://storage.googleapis.com`
 * `AWS_EC2_METADATA_DISABLED`: Set this to `true`

See [HMAC keys](https://cloud.google.com/storage/docs/authentication/hmackeys) for more information.

The streamer supports GCS URLs when using HMAC authentication
(eg: `gs://my-bucket/my/file/path.safetensors`).

#### Streaming from S3 compatible storage

> **Note:** Streaming from S3 compatible storage requires the installation of the streamer S3 package, as can be found [here](installation.md#installation).

To load tensors from S3 compatible object store, define the following environment variables:

```bash
export AWS_ENDPOINT_URL="https://your-s3-endpoint.example.com"
export AWS_EC2_METADATA_DISABLED=true
export RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0
```

Setting the environment variable `AWS_ENDPOINT_URL` is mandatory. Alternatively set `AWS_ENDPOINT_URL_S3`, which applies to S3 only and takes precedence over `AWS_ENDPOINT_URL` - use it when other AWS services (e.g. STS for IRSA credentials) must keep their own endpoint

Setting the environment variable `AWS_EC2_METADATA_DISABLED` is needed in order to avoid a delay of few seconds, which happens only when the aws s3 sdk is used for compatible storage as explained [here](https://github.com/aws/aws-sdk-cpp/issues/1410)   

`RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0` is the recommended setting for S3 compatible stores. It sends path-style requests (`https://<endpoint>/<bucket>/<key>`) instead of the virtual-hosted requests (`https://<bucket>.<endpoint>/<key>`) of the AWS S3 default `1`.

Credentials can be set via `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or any other method described in [S3 authentication](#s3-authentication).

Then replace the file path in the code above with your S3 path, e.g.:

```python
file_path = "s3://my-bucket/my/file/path.safetensors"
```

####  Troubleshooting

For the object storage SDK trace logs pass the environment variable `RUNAI_STREAMER_S3_TRACE=1` - this will create a log file in the location of the application

For the streamer internal logs pass the environment variables `RUNAI_STREAMER_LOG_TO_STDERR=1 RUNAI_STREAMER_LOG_LEVEL=DEBUG`

### Reading byte ranges with FileStreamer

Use `FileStreamer` when you know the byte ranges you need. Give each `FileChunks` request a unique file ID within the call. Each offset pairs with the size at the same index, both in bytes.

```python
from tempfile import NamedTemporaryFile
from runai_model_streamer import FileChunks, FileStreamer

with NamedTemporaryFile() as f, FileStreamer() as streamer:
    f.write(b"hello world")
    f.flush()
    request = FileChunks(id=7, path=f.name, offsets=[0, 6], sizes=[5, 5])
    streamer.stream_files([request])
    for file_id, index, chunk in streamer.get_chunks():
        print(file_id, index, chunk.numpy().tobytes())
```

`get_chunks()` yields the file ID, the zero-based range index and a `torch.uint8` tensor. Here index `0` identifies `b'hello'` and index `1` identifies `b'world'`. Use the index to match each result to its range regardless of arrival order.

### Downloading files from object storage

Use `pull_files()` to download files recursively from an `s3://`, `gs://` or `az://` prefix to a local directory. Install the matching [storage package](installation.md) and configure access to your bucket or container. The examples use `s3://my-bucket/model/`.

```python
from runai_model_streamer import pull_files

pull_files(
    "s3://my-bucket/model/",
    dst="./metadata",
    allow_pattern=["*.json"],
    ignore_pattern=["*.index.json"],
)
```

By default, `pull_files()` downloads all file types and preserves subdirectories. Patterns match the full object key, including the prefix. A file must match at least one pattern in `allow_pattern` if supplied. Any match in `ignore_pattern` excludes it. Here `model/config.json` becomes `./metadata/config.json` and `model/weights.index.json` is skipped.

#### Sharing a download with ObjectStorageModel

Use `ObjectStorageModel` when several processes on the same machine need the same files. **Use a dedicated destination.** If the completion marker is missing, the first process removes the destination directory and its contents before downloading.

```python
from runai_model_streamer import ObjectStorageModel

with ObjectStorageModel("s3://my-bucket/model/", dst="./cache/model-v1") as model:
    model.pull_files(allow_pattern=["*.safetensors", "*.json"])
```

The lock file `./cache/model-v1.lock` lets one process download while the others wait. A successful exit with a nonempty directory creates `./cache/model-v1/.runai_complete`. If an exception escapes the block during the download, the next process retries.

The marker applies to the whole destination. Later calls skip the download even if the source or patterns change, so use a separate destination for each model version and file selection.

### CPU Memory Capping

The streamer allocates a buffer on the CPU Memory for storing the tensors before moving them to the GPU Memory. Control the size of the allocated buffer by using the environment variable `RUNAI_STREAMER_MEMORY_LIMIT`.

`RUNAI_STREAMER_MEMORY_LIMIT` bounds **what the streamer holds**, which is not the same as total process memory once tensors are owned:

| | what the limit bounds | peak host memory |
|---|---|---|
| `owned=False` | the buffers, which are reused for the whole stream | the limit |
| `owned=True` (default) | the buffers not yet handed to the caller | the limit, plus whatever the caller still holds |
| any device destination | the read buffers, always reused | the limit |

The streamer holds the same number of buffers either way, so read-ahead and backpressure do not change with `owned`. What changes is that a handed-over buffer is replaced rather than reused, and its memory lives until the caller releases it.

The rest of this section is about tensors you are allowed to keep. Under `owned=False` a host buffer or a distributed staging buffer must be consumed before the iteration advances; a device destination without distributed streaming stays yours either way, because there the tensor is a fresh allocation whatever the flag says.

**How much a retained tensor keeps alive depends on where it lands.** With a host destination the buffer is handed over whole, so holding one small tensor keeps its entire buffer alive - a 4 KB tensor can keep several GB resident if it is the only one retained from that buffer. With a device destination the caller is given a copy of that tensor alone, so it keeps nothing else; the streamer's own buffers are reused either way.

A loader that copies each tensor into its parameters and drops it - the normal case - retains nothing and never meets this. A caller that keeps a few scattered host tensors should copy them.

Note this usually *lowers* peak memory rather than raising it, because the caller no longer needs its own copy of the checkpoint.

#### Unlimited CPU Memory

`RUNAI_STREAMER_MEMORY_LIMIT=-1`

The size of the allocated CPU Memory buffer is equal to the size of the safetensor file (without the file header) and there is no memory reuse between multiple `get_tensors()` requests. Use this option for maximum performance and fastest model streaming times.

This is not the default. The default is 40 GB, the `LIMITED` mode below.

#### Min

`RUNAI_STREAMER_MEMORY_LIMIT=0`

The size of allocated CPU memory is minimal and is equal to the size of the largest tensor in the file. The buffer is reused between all `get_tensors()` requests.

#### Limited

`RUNAI_STREAMER_MEMORY_LIMIT=NUMBER`

Use this option to control the size of the buffer by setting the value to a specific memory size. For example, limit the buffer to 4GB by setting `RUNAI_STREAMER_MEMORY_LIMIT=4000000000`. In this case, the streamer reuses the buffer memory between multiple `get_tensors()` requests.

> **Warning:** You cannot limit the buffer to sizes smaller than the size of the largest tensor in the file.

## Writing objects to S3 from memory

The native library can write an object to S3 from host memory or from GPU memory. The calls are part of the C API
(`streamer/streamer.h`); there is no Python API for writing yet. Writing is off unless
`RUNAI_STREAMER_WRITE_ENABLED=1` is set when the streamer is created.

An object is written in three steps, and none of the calls waits for the store:

1. `runai_file_streamer_write_open` names the destination and returns a handle. Give the final size when
   it is known; `0` means it is not known.
2. `runai_file_streamer_write_request` hands over ranges of memory. The ranges of an object must continue
   it in order, starting at offset 0. Each range gets one response from `runai_file_streamer_response`
   when its bytes have been copied out of the caller's memory; the memory must stay valid until then.
3. `runai_file_streamer_write_close` ends the object. A commit publishes it, a discard drops it. The close
   gets one response, after the responses of the object's ranges.

Nothing is visible in the bucket before a commit, and an older object under the same key is untouched.
Success in the response to a commit means the object exists. An error means it was not published, unless
the store published it and its answer was lost; a caller that must know asks the store.
`RetryableFileAccessError` means the network or the store failed, so writing the object again may succeed.
`FileAccessError` means the store refused the object, for example for missing permissions.

`runai_file_streamer_end` stops every upload that has not ended. An object with no commit is not
published. After a commit that was not answered the object may or may not exist, so wait for the response
to a commit before ending the streamer.

`runai_file_streamer_end` returns, and a discard is answered, only when the upload has ended, which takes
longer while the store does not answer. The discard call itself returns at once. Measured against a local SeaweedFS behind a proxy that cut the traffic in the
middle of a 384 MiB object, with the default settings:

| During the cut, time until | Store accepts connections and stays silent | Store closes every connection |
|---|---|---|
| the response to a discard, or the return of an end with no commit sent | 4 s | under 0.1 s |
| the return of an end after a commit that was not answered | 87 s | 45 s |

The last row is long because a commit hands over the last byte, so the upload can no longer be stopped
through its source and ends only when the client gives up. That time grows with
[`RUNAI_STREAMER_S3_WRITE_MAX_RETRIES`](env-vars.md#runai_streamer_s3_write_max_retries).

```c
uint64_t handle;
runai_file_streamer_write_open(streamer, "s3://my-bucket/checkpoint.bin", size, &handle);

unsigned num_ranges = 2;
size_t offsets[] = {0, half};
size_t sizes[] = {half, size - half};
void * sources[] = {buffer, buffer + half};
RunaiFileStreamerSubmissionId ranges_id, close_id;
RunaiFileStreamerDevice host = {0};
runai_file_streamer_write_request(streamer, &ranges_id, 1, &handle, &num_ranges, offsets, sizes, sources, host);
runai_file_streamer_write_close(streamer, &close_id, handle, 1 /* commit */);

// two range responses, then the close response: success means the object exists
for (int i = 0; i < 3; ++i)
{
    RunaiFileStreamerSubmissionId id;
    unsigned file_index, index;
    int done;
    int ret = runai_file_streamer_response(streamer, &id, &file_index, &index, &done, 0);
}
```

The last argument of `runai_file_streamer_write_request` says where the sources are: host memory, or one
CUDA device (`RUNAI_FILE_STREAMER_DEVICE_CUDA` and its ordinal), in which case the sources are device
pointers and the bytes are copied from the device straight into the upload. One call names one device.
The copy does not wait for work queued on the caller's own CUDA streams, so wait for that work before the
call (in PyTorch, `torch.cuda.synchronize`).

Several objects can be open at once, up to `RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY` (default 8), and one
`runai_file_streamer_write_request` can carry ranges for several of them. The identity needs
`s3:PutObject` and `s3:AbortMultipartUpload` on the destination. An upload that is cut off by a crash, or
that fails while the store cannot be reached, can leave parts behind in the bucket; a lifecycle rule that aborts incomplete multipart uploads removes them.

The settings are described in [Environment Variables](env-vars.md): `RUNAI_STREAMER_WRITE_ENABLED`,
`RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY`, `RUNAI_STREAMER_S3_WRITE_TARGET_GBPS`,
`RUNAI_STREAMER_OBJ_WRITE_CHECKSUM`, `RUNAI_STREAMER_S3_WRITE_PART_SIZE` and
`RUNAI_STREAMER_S3_WRITE_MAX_RETRIES`. `RUNAI_STREAMER_S3_MAX_CONNECTIONS` applies to the clients that write
as it does to the ones that read.
