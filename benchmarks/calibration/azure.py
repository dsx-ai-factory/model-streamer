# SPDX-FileCopyrightText: Copyright (c) 2026 Microsoft Corporation
# SPDX-License-Identifier: Apache-2.0
"""Azure Blob Storage, read with azure-storage-blob and discarded: establishes the
storage and network ceiling using the standard Azure SDK credential chain."""
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import io
import os
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit

from . import GIB

MIB = 1024 * 1024


class _DiscardSink(io.RawIOBase):
    """Thread-safe seekable sink that discards written bytes so
    ``StorageStreamDownloader.readinto()`` honors ``max_concurrency`` with
    bounded memory."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pos = 0
        self.written = 0

    def writable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        with self._lock:
            return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        with self._lock:
            if whence == io.SEEK_SET:
                self._pos = offset
            elif whence == io.SEEK_CUR:
                self._pos += offset
            elif whence == io.SEEK_END:
                self._pos = self.written + offset
            return self._pos

    def write(self, b):
        n = len(b)
        with self._lock:
            self._pos += n
            self.written += n
        return n


def needs_azure_identity():
    """True when env vars rely on DefaultAzureCredential rather than explicit creds."""
    return not (
        os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        or os.environ.get("AZURE_STORAGE_SAS_TOKEN")
        or os.environ.get("AZURE_STORAGE_ACCOUNT_KEY")
    )


def parse_azure_uri(uri):
    """Parse ``az://<container>/<prefix>`` into ``(container, prefix)``."""
    parsed = urlsplit(uri)
    if parsed.scheme.lower() != "az" or not parsed.netloc:
        raise ValueError(f"invalid Azure Blob URI {uri!r}; expected az://<container>/<prefix>")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def azure_endpoint():
    """Return the configured Azure Blob account URL (without credentials), or None."""
    if conn := os.environ.get("AZURE_STORAGE_CONNECTION_STRING"):
        parts = dict(item.split("=", 1) for item in conn.split(";") if "=" in item)
        if endpoint := parts.get("BlobEndpoint"):
            return endpoint.rstrip("/")
        if acct := parts.get("AccountName"):
            suffix = parts.get("EndpointSuffix", "core.windows.net")
            return f"https://{acct}.blob.{suffix}"
        return "connection-string"
    if acct := os.environ.get("AZURE_STORAGE_ACCOUNT_NAME"):
        suffix = os.environ.get("AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net")
        return f"https://{acct}.{suffix}"
    return None


def make_client(part_mib):
    """Create a BlobServiceClient using runai-model-streamer-azure env conventions."""
    from azure.storage.blob import BlobServiceClient

    chunk_bytes = part_mib * MIB
    kwargs = {
        "max_single_get_size": chunk_bytes,
        "max_chunk_get_size": chunk_bytes,
    }
    if conn := os.environ.get("AZURE_STORAGE_CONNECTION_STRING"):
        return BlobServiceClient.from_connection_string(conn, **kwargs)
    account = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME")
    if not account:
        raise ValueError(
            "set AZURE_STORAGE_ACCOUNT_NAME or AZURE_STORAGE_CONNECTION_STRING to calibrate Azure Blob Storage"
        )
    suffix = os.environ.get("AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net")
    credential = (
        os.environ.get("AZURE_STORAGE_SAS_TOKEN", "").lstrip("?")
        or os.environ.get("AZURE_STORAGE_ACCOUNT_KEY")
    )
    if not credential:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()
    return BlobServiceClient(account_url=f"https://{account}.{suffix}", credential=credential, **kwargs)


def azure_objects(client, container, prefix):
    """(blob_name, size) of every object under the prefix; only *.safetensors when any exist."""
    container_client = client.get_container_client(container)
    list_prefix = f"{prefix}/" if prefix else None
    objs = []
    for blob in container_client.list_blobs(name_starts_with=list_prefix):
        if not blob.name.endswith("/") and getattr(blob, "size", 0):
            objs.append((blob.name, int(blob.size)))
    st = [o for o in objs if o[0].endswith(".safetensors")]
    return st or objs


def azure_read(client, container, objs, concurrency, part_mib):
    """Read every blob concurrently, ``concurrency`` chunks in flight per blob, discarding bytes."""
    container_client = client.get_container_client(container)

    def _read_one(blob_name):
        stream = container_client.get_blob_client(blob_name).download_blob(max_concurrency=concurrency)
        sink = _DiscardSink()
        stream.readinto(sink)
        return sink.written

    with ThreadPoolExecutor(max_workers=max(1, len(objs))) as pool:
        futures = [pool.submit(_read_one, name) for name, _ in objs]
        return sum(f.result() for f in futures)


def _sdk_version():
    try:
        return f"azure-storage-blob {importlib.metadata.version('azure-storage-blob')}"
    except importlib.metadata.PackageNotFoundError:
        return "azure-storage-blob"


def measure(meter, a):
    """azure_get_single    one blob, one chunk in flight (the per-connection floor)
    azure_get_parallel  every blob at once, the best of a sweep over concurrency and chunk size
    azure_first_run     the first read, kept apart from ceilings for warm-up and auth setup.

    Returns (what was read, the best sweep setting) for the profile."""
    container, prefix = parse_azure_uri(a.azure_uri)
    client_8 = make_client(8)
    objs = azure_objects(client_8, container, prefix)
    if not objs:
        sys.exit(f"no objects under {a.azure_uri}")
    if getattr(a, "azure_max_gib", None):
        kept, size = [], 0
        for obj in objs:
            if kept and size + obj[1] > a.azure_max_gib * GIB:
                break
            kept.append(obj)
            size += obj[1]
        objs = kept
    total = sum(n for _, n in objs)
    endpoint = azure_endpoint()
    print(f"azure: {len(objs)} objects, {total / GIB:.2f} GiB under {a.azure_uri}"
          f" via {endpoint or 'environment credentials'}")
    t0 = time.perf_counter()
    azure_read(client_8, container, objs, 8, 8)
    meter.record("azure_first_run", [total / GIB / (time.perf_counter() - t0)], "(8 x 8 MiB, not a ceiling)")
    largest = [max(objs, key=lambda o: o[1])]
    meter.rate("azure_get_single", lambda: azure_read(client_8, container, largest, 1, 8), largest[0][1])

    clients = {8: client_8}
    sweep = {}
    for p in (int(x) for x in a.azure_part_mib.split(",")):
        clients.setdefault(p, make_client(p))
        for c in (int(x) for x in a.azure_concurrency.split(",")):
            key = f"azure_get_c{c}_p{p}"
            meter.rate(key, lambda cl=clients[p], conc=c, pm=p: azure_read(cl, container, objs, conc, pm), total)
            sweep[key] = (c, p)
    best = max(sweep, key=lambda k: statistics.median(meter.raw[k]))
    meter.record("azure_get_parallel", meter.raw[best], f"best: {best}")
    params = {"uri": a.azure_uri, "endpoint": endpoint, "gib": round(total / GIB, 3), "tool": _sdk_version()}
    return params, {"concurrency_per_object": sweep[best][0], "part_mib": sweep[best][1], "objects": len(objs)}
