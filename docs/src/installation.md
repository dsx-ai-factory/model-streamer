## Installation

Model Streamer wheels on [PyPI](https://pypi.org/project/runai-model-streamer/) support Linux on
`x86_64` and `aarch64` (ARM64). Both require glibc 2.28 or later (`manylinux_2_28`).

For local files, add `runai-model-streamer` to `requirements.txt` or install it with `pip`.

```bash
pip install runai-model-streamer
```

For object storage, use the command for your provider. Each command installs Model Streamer
and the matching storage package.

### Amazon S3

```bash
pip install 'runai-model-streamer[s3]'
```

### Google Cloud Storage (GCS)

```bash
pip install 'runai-model-streamer[gcs]'
```

<a id="azureCapabilityInstallation"></a>

### Azure Blob Storage

```bash
pip install 'runai-model-streamer[azure]'
```

### Matching versions

Model Streamer loads a shared library from each storage package at runtime. **Keep all storage
packages at the same version as `runai-model-streamer`**. Upgrading the core package alone can
leave older storage packages installed. Model Streamer may then fail to load a backend or
configure it incorrectly.

To pin a release, replace `<version>` with a version from PyPI. For the core package alone,
use `runai-model-streamer==<version>` in `requirements.txt`. For object storage, put the version
after the extra name so that `pip` installs both packages at the same version, as in this S3 example.

```bash
pip install 'runai-model-streamer[s3]==<version>'
```
