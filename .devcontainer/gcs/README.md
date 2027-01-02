# Prebuilt Google Cloud C++ SDK

The devcontainer builds the pinned `storage` and `storage_grpc` SDK targets,
including their transitive dependencies, and installs static archives and headers
under `/opt/gcs-sdk/<architecture>`. Normal builds compile our GCS adapter and
tests against that installation. REST and gRPC remain enabled.

Docker's `TARGETARCH` selects the installed SDK (`amd64` or `arm64`). Both CI
and local images build only their native architecture using the native toolchain.
The Bazel repository exposes only installed architectures and reports an
unsupported target clearly.

The build entry point is `.devcontainer/scripts/build-gcs-sdk.sh`. It downloads
and verifies Bazel, runs the installer tests, builds the native SDK, and exports
the installation and metadata. The Dockerfile copies its inputs and invokes it.

The SDK has its own `.bazelversion`, `.bazelrc` and standalone Bazel module here
(`MODULE.bazel`, Bzlmod). Bazel detects the native compiler; the application keeps its
existing custom toolchain. `MODULE.bazel` pins google-cloud-cpp; Bazel resolves
everything it depends on (grpc, protobuf, abseil, BoringSSL, ...) from the Bazel
Central Registry. `config/` is a local module both builds share (the ABI compatibility
header). The image does not copy or watch any `cpp/` files.

`export.bzl` preserves the transitive `CcInfo` headers, include paths, defines,
static libraries, always-link requirements and linker flags. `install.py`
dereferences generated and virtual headers into a standalone Bazel package. The
final image contains no SDK builder sources or Bazel cache. Application builds do
not compile protobuf or the SDK's other dependencies.

Rebuild the devcontainer after changing SDK sources, settings or pins under
`.devcontainer/gcs/`, or the `build-gcs-sdk.sh` script. The consumer checks these
SDK-owned inputs (including `MODULE.bazel`, so a google-cloud-cpp bump is a mismatch)
and the installed compiler version. Changing this directory's `.bazelversion`
needs no checksum edit: `build-gcs-sdk.sh` verifies the Bazel binary against the
`.sha256` file published with that release. The application's `cpp/.bazelversion` can change independently.

Normal application changes to warnings, optimization or debug symbols do not
invalidate the SDK. The shared `compatibility.h`, compiled by both workspaces,
requires GCC 10, C++17 or newer, libstdc++'s C++11 ABI and no `_GLIBCXX_DEBUG`.
An incompatible application configuration fails during compilation. Intentional
compiler/ABI migrations must update the SDK contract and rebuild the image.
These checks cover the supported contract, not every possible compiler flag;
other ABI-changing toolchain edits still require compatibility review. Application
sanitizer flags do not instrument the prebuilt SDK itself. Build from the full
repository checkout so both workspaces can access the shared configuration.

The first PR adding this SDK builds new candidate images. After merging, allow
**Build and Push DevContainer** to publish the matching image before relying on
it from application-only PRs or release builds. Existing images without the SDK
fail with a rebuild instruction; there is no silent source-build fallback.

Run the installer tests with:

```sh
python3 -B -m unittest discover -s .devcontainer/gcs -p 'test_*.py'
```

Validate the native images with GCS C++ builds/tests and the existing Python
integration suite. Inspect `bazel aquery 'mnemonic("CppCompile", deps(//gcs:libstreamergcs.so))' --config=<architecture>`
to confirm that no Google SDK dependency compilation remains. Measure fresh
application build time separately from SDK image construction and image transfer.

## Linked dependency set

`MODULE.bazel` pins google-cloud-cpp 3.13.0; Bzlmod resolves the rest from the
Bazel Central Registry. The versions below are the resolved set that links into
the GCS library (checked 2027-01-01 against the registry module files for
google-cloud-cpp 3.13.0 and grpc 1.84.0). Refresh this table whenever the pin
moves, and regenerate the `NOTICE` files through the attribution pipeline: the
notices in the tree still describe the google-cloud-cpp 3.7.0 set until that
regeneration lands.

| Component | Version | Pulled in by |
|---|---|---|
| google-cloud-cpp | 3.13.0 | pinned here |
| grpc | 1.84.0 | google-cloud-cpp |
| abseil-cpp | 20260526.0 | google-cloud-cpp |
| protobuf | 35.1 | google-cloud-cpp |
| re2 | 2025-08-12.bcr.1 | protobuf, envoy_api |
| opentelemetry-cpp | 1.24.0 | google-cloud-cpp (API only) |
| curl | 8.12.0.bcr.2 | google-cloud-cpp |
| boringssl | 0.20251124.0 | google-cloud-cpp, grpc |
| c-ares | 1.19.1 | grpc |
| zlib | 1.3.1.bcr.5 | grpc, protobuf |
| nlohmann_json | 3.12.0.bcr.1 | google-cloud-cpp |
| googleapis | 0.0.0-20261020-14a161a9 | google-cloud-cpp |
| envoy_api | 0.0.0-20260130-84e8436 | grpc (override in `MODULE.bazel`) |
| xds | 0.0.0-20251210-ee656c7 | grpc, envoy_api |
| cel-spec | 0.25.1 | envoy_api, xds |
| grpc-proto | 0.0.0-20240627-ec30f58.bcr.1 | grpc |

The older Protobuf 5.x and curl 7.69.1 concerns from #232 are gone: the
resolved set carries protobuf 35.1 and curl 8.12.0.

### Retired components

Two retired components still ship, as generated proto code. Neither can be
dropped without changing behavior, so both are recorded exceptions. Review
them at the next google-cloud-cpp or grpc bump, or sooner if upstream drops
them from the xDS protos.

| Component | Version | Parent | Ships? | Why it stays |
|---|---|---|---|---|
| opencensus-proto | 0.4.1.bcr.2 | envoy_api | Yes, generated code in the grpc xDS targets | grpc builds its xDS client by default, and the envoy_api protos import the OpenCensus trace protos. Turning xDS off (`--define=grpc_no_xds=true`) would also remove the DirectPath routing the GCS gRPC client relies on. |
| protoc-gen-validate | 1.2.1.bcr.2 | grpc, envoy_api, xds | Yes, generated validation code in the envoy_api and xds protos | Same xDS path as above; the validation annotations are part of the envoy_api and xds proto definitions grpc compiles. |

opencensus-cpp is resolved as a grpc dependency but does not link into the
SDK: in grpc 1.84.0 only the optional `grpc_opencensus_plugin` and the
load-reporter targets use it, and `storage`/`storage_grpc` pull in neither.
It stays in the `skip` list in `attribution.json` for that reason, as does
rapidjson, which only opencensus-cpp needs.
