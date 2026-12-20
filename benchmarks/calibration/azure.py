# SPDX-FileCopyrightText: Copyright (c) 2026 Microsoft Corporation
# SPDX-License-Identifier: Apache-2.0
"""Azure Blob Storage, read with azcopy into /dev/null: a native client, so the ceiling is set by the
network and the server, not by Python or by the streamer under test."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote, urlencode, urlsplit

from . import GIB

_SAS_REDACT = re.compile(r"([?&](?:sig|sv)=)[^&\s'\"]+")


def _redact(text):
    return _SAS_REDACT.sub(r"\1<redacted>", text)


def parse_azure_uri(uri):
    """Parse ``az://<container>/<prefix>`` into ``(container, prefix)``."""
    parsed = urlsplit(uri)
    if parsed.scheme.lower() != "az" or not parsed.netloc:
        raise ValueError(f"invalid Azure Blob URI {uri!r}; expected az://<container>/<prefix>")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _account_sas(account, key, protocol="https", hours=2):
    """Generate a read+list Account SAS (sv=2022-11-02) from a SharedKey using stdlib only."""
    expiry = (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    version = "2022-11-02"
    string_to_sign = f"{account}\nrl\nb\nco\n\n{expiry}\n\n{protocol}\n{version}\n\n"
    sig = base64.b64encode(
        hmac.new(base64.b64decode(key), string_to_sign.encode("utf-8"), hashlib.sha256).digest()
    ).decode("ascii")
    return urlencode({"sv": version, "ss": "b", "srt": "co", "sp": "rl", "se": expiry, "spr": protocol, "sig": sig})


def _auth_config():
    """Return ``(endpoint, sas_token)`` matching runai-model-streamer-azure env conventions.

    ``sas_token`` is None when authenticating via Microsoft Entra ID / Managed Identity / Workload Identity.
    """
    if conn := os.environ.get("AZURE_STORAGE_CONNECTION_STRING"):
        parts = dict(item.split("=", 1) for item in conn.split(";") if "=" in item)
        if endpoint := parts.get("BlobEndpoint"):
            endpoint = endpoint.rstrip("/")
        elif acct := parts.get("AccountName"):
            proto = parts.get("DefaultEndpointsProtocol", "https")
            endpoint = f"{proto}://{acct}.blob.{parts.get('EndpointSuffix', 'core.windows.net')}"
        else:
            raise ValueError("AZURE_STORAGE_CONNECTION_STRING must include AccountName or BlobEndpoint")
        if sas := parts.get("SharedAccessSignature"):
            return endpoint, sas.lstrip("?")
        if (key := parts.get("AccountKey")) and (acct := parts.get("AccountName")):
            return endpoint, _account_sas(acct, key, protocol="https,http" if endpoint.startswith("http://") else "https")
        return endpoint, None

    account = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME")
    if not account:
        raise ValueError(
            "set AZURE_STORAGE_ACCOUNT_NAME or AZURE_STORAGE_CONNECTION_STRING to calibrate Azure Blob Storage"
        )
    endpoint = f"https://{account}.{os.environ.get('AZURE_STORAGE_ENDPOINT_SUFFIX', 'blob.core.windows.net')}"
    if sas := os.environ.get("AZURE_STORAGE_SAS_TOKEN"):
        return endpoint, sas.lstrip("?")
    if key := os.environ.get("AZURE_STORAGE_ACCOUNT_KEY"):
        return endpoint, _account_sas(account, key, protocol="https")
    return endpoint, None


def validate_env():
    """Validate Azure storage environment configuration ahead of calibration stages."""
    _auth_config()


def azure_endpoint():
    """Return the configured Azure Blob account URL (without credentials), or None."""
    try:
        return _auth_config()[0]
    except ValueError:
        return None


def _blob_url(uri, endpoint=None, sas=None, trailing_wildcard=False):
    """Build an HTTPS/HTTP blob URL (with SAS query string when configured) for an az:// URI."""
    if endpoint is None:
        endpoint, sas = _auth_config()
    container, prefix = parse_azure_uri(uri)
    path = f"{container}/{quote(prefix, safe='/')}" if prefix else container
    if trailing_wildcard:
        path = f"{path}/*"
    url = f"{endpoint}/{path}"
    return f"{url}?{sas}" if sas else url


def _azcopy_env(tmp_dir, concurrency=None, has_sas=False):
    """Environment for an isolated azcopy process (no ~/.azcopy contention or log sprawl)."""
    env = dict(os.environ)
    for key, sub in (("AZCOPY_LOG_LOCATION", "log"), ("AZCOPY_JOB_PLAN_LOCATION", "plan")):
        d = os.path.join(tmp_dir, sub)
        os.makedirs(d, exist_ok=True)
        env[key] = d
    if concurrency is not None:
        env["AZCOPY_CONCURRENCY_VALUE"] = str(concurrency)
    if not has_sas:
        cid, csec, tid = env.get("AZURE_CLIENT_ID"), env.get("AZURE_CLIENT_SECRET"), env.get("AZURE_TENANT_ID")
        if env.get("AZURE_FEDERATED_TOKEN_FILE"):
            env.setdefault("AZCOPY_AUTO_LOGIN_TYPE", "WORKLOAD")
        elif cid and csec and tid:
            env.setdefault("AZCOPY_AUTO_LOGIN_TYPE", "SPN")
            env.setdefault("AZCOPY_SPA_APPLICATION_ID", cid)
            env.setdefault("AZCOPY_SPA_CLIENT_SECRET", csec)
            env.setdefault("AZCOPY_TENANT_ID", tid)
        elif cid:
            env.setdefault("AZCOPY_AUTO_LOGIN_TYPE", "MSI")
            env.setdefault("AZCOPY_MSI_CLIENT_ID", cid)
    return env


def _copy_cmd(url, dest, part_mib=None, extra=()):
    cmd = ["azcopy", "copy", url, dest, "--from-to", "BlobLocal", "--check-md5", "NoCheck",
           "--log-level", "NONE", "--output-level", "quiet"]
    if part_mib:
        cmd += ["--block-size-mb", str(part_mib)]
    return cmd + list(extra)


def _azcopy_list(uri):
    """Run ``azcopy list --location Blob --machine-readable`` and return stdout; raise on failure."""
    endpoint, sas = _auth_config()
    url = _blob_url(uri, endpoint, sas)
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run(
            ["azcopy", "list", url, "--location", "Blob", "--machine-readable"],
            env=_azcopy_env(td, has_sas=bool(sas)), capture_output=True, text=True,
        )
    if p.returncode:
        raise RuntimeError(f"azcopy list failed: {_redact((p.stderr or p.stdout)[-400:])}")
    return p.stdout


def _parse_list_output(output, container, prefix):
    """Parse ``azcopy list --machine-readable`` stdout into ``(az://uri, size_bytes)`` pairs."""
    objs = []
    base = f"az://{container}/{prefix}" if prefix else f"az://{container}"
    marker = "; Content Length: "
    for line in output.splitlines():
        if marker not in line:
            continue
        rel, _, size_str = line.rpartition(marker)
        rel, size_str = rel.strip().lstrip("/"), size_str.strip()
        if rel and not rel.endswith("/") and size_str.isdigit() and int(size_str) > 0:
            objs.append((f"{base}/{rel}", int(size_str)))
    return objs


def azure_objects(uri):
    """(az://uri, size) of every object under the prefix; only *.safetensors when any exist."""
    container, prefix = parse_azure_uri(uri)
    objs = _parse_list_output(_azcopy_list(uri), container, prefix)
    st = [o for o in objs if o[0].endswith(".safetensors")]
    return st or objs


def azure_has_object(uri, filename):
    """True when ``filename`` exists directly under the ``az://`` prefix."""
    return "; Content Length: " in _azcopy_list(f"{uri.rstrip('/')}/{filename.lstrip('/')}")


def azure_read(objs, concurrency, part_mib):
    """Read every object at once with azcopy, ``concurrency`` parts of ``part_mib`` MiB each, into /dev/null."""
    endpoint, sas = _auth_config()
    with tempfile.TemporaryDirectory() as td:
        procs = []
        try:
            for idx, (u, _) in enumerate(objs):
                cmd = _copy_cmd(_blob_url(u, endpoint, sas), "/dev/null", part_mib=part_mib)
                env = _azcopy_env(os.path.join(td, f"p{idx}"), concurrency=concurrency, has_sas=bool(sas))
                procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
            for p in procs:
                _, err = p.communicate()
                if p.returncode:
                    raise RuntimeError(f"azcopy failed: {_redact(err.decode()[-400:])}")
        finally:  # a failure must not leave the other readers downloading
            for p in procs:
                if p.poll() is None:
                    try:
                        p.kill()
                    except OSError:
                        continue
                    p.wait()
                if p.stderr:
                    p.stderr.close()
    return sum(n for _, n in objs)


def azure_download(uri, dest, concurrency=None, part_mib=None, include_pattern=None, exclude_pattern=None):
    """Download objects under ``uri`` into ``dest`` with azcopy; returns ``(returncode, stderr_tail)``."""
    endpoint, sas = _auth_config()
    extra = []
    if include_pattern:
        extra += ["--include-pattern", include_pattern]
    if exclude_pattern:
        extra += ["--exclude-pattern", exclude_pattern]
    cmd = _copy_cmd(_blob_url(uri, endpoint, sas, trailing_wildcard=True), dest.rstrip("/") + "/", part_mib, extra)
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run(cmd, env=_azcopy_env(td, concurrency=concurrency, has_sas=bool(sas)),
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return p.returncode, _redact(p.stderr[-800:])


def _azcopy_version():
    try:
        return subprocess.run(["azcopy", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "azcopy"


def measure(meter, a):
    """azure_get_single    one blob, one part in flight (the per-connection floor)
    azure_get_parallel  every blob at once, the best of a sweep over parts in flight and block size
    azure_first_run     the first read, kept apart from ceilings for warm-up and auth setup.

    Returns (what was read, the best sweep setting) for the profile."""
    objs = azure_objects(a.azure_uri)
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
    azure_read(objs, 8, 8)
    meter.record("azure_first_run", [total / GIB / (time.perf_counter() - t0)], "(8 x 8 MiB, not a ceiling)")
    largest = [max(objs, key=lambda o: o[1])]
    meter.rate("azure_get_single", lambda: azure_read(largest, 1, 8), largest[0][1])

    sweep = {}
    for c in (int(x) for x in a.azure_concurrency.split(",")):
        for p in (int(x) for x in a.azure_part_mib.split(",")):
            key = f"azure_get_c{c}_p{p}"
            meter.rate(key, lambda conc=c, pm=p: azure_read(objs, conc, pm), total)
            sweep[key] = (c, p)
    best = max(sweep, key=lambda k: statistics.median(meter.raw[k]))
    meter.record("azure_get_parallel", meter.raw[best], f"best: {best}")
    params = {"uri": a.azure_uri, "endpoint": endpoint, "gib": round(total / GIB, 3), "tool": _azcopy_version()}
    return params, {"concurrency_per_object": sweep[best][0], "part_mib": sweep[best][1], "objects": len(objs)}
