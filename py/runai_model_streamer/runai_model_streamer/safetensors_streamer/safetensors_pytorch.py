# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import os
import logging
import torch
import torch.distributed as dist
import struct
import json
from typing import Dict, List, Tuple, Optional, Any
from runai_model_streamer.distributed_streamer import distributed_streamer as _dist_mod
from runai_model_streamer.distributed_streamer.distributed_streamer import (DistributedStreamer, FileChunks)
from runai_model_streamer.file_streamer.file_streamer import host_or_device
from runai_model_streamer.s3_utils.s3_utils import S3Credentials, is_s3_path, is_gs_path, is_azure_path

SAFETENSORS_DATA_OFFSETS_KEY = "data_offsets"
SAFETENSORS_NAME_KEY = "name"
SAFETENSORS_SHAPE_KEY = "shape"
SAFETENSORS_DTYPE_KEY = "dtype"
SAFETENSORS_HEADER_BUFFER_SIZE = 8

# Define a safety limit (100MB) for the header
MAX_HEADER_SIZE = 100 * 1024 * 1024 

LITTLE_ENDIAN_LONG_LONG_STRUCT_FORMAT = "<Q"

def get_safetensors_dtype_map() -> dict:
    safetensors_to_torch_dtype = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8":  torch.int8,
        "U8":  torch.uint8,
        "BOOL": torch.bool,
        "C64": torch.complex64,
    }

    # Add unsigned types if available (PyTorch >= 2.3.0)
    for st_name, torch_name in [("U64", "uint64"), ("U32", "uint32"), ("U16", "uint16")]:
        if hasattr(torch, torch_name):
            safetensors_to_torch_dtype[st_name] = getattr(torch, torch_name)

    # A dtype this PyTorch lacks is left out, so a file that holds it fails with "Unsupported dtype".
    # One name maps to one attribute: the fn and fnuz encodings of a float8 are different formats.
    _EXPERIMENTAL_DTYPES = {
        "F8_E4M3": "float8_e4m3fn",
        "F8_E4M3FNUZ": "float8_e4m3fnuz",
        "F8_E5M2": "float8_e5m2",
        "F8_E5M2FNUZ": "float8_e5m2fnuz",
        "F8_E8M0": "float8_e8m0fnu",
        "F4": "float4_e2m1fn_x2",
    }

    for st_name, torch_name in _EXPERIMENTAL_DTYPES.items():
        if hasattr(torch, torch_name):
            safetensors_to_torch_dtype[st_name] = getattr(torch, torch_name)

    return safetensors_to_torch_dtype

safetensors_to_torch_dtype = get_safetensors_dtype_map()

# Safetensors dtypes whose torch element holds several logical values, packed along the last axis.
PACKED_VALUES_PER_ELEMENT = {"F4": 2}

# torch.dtype.itemsize arrived in torch 2.1, and the package declares torch>=2.0 - so ask once whether
# this torch has it, rather than assume or parse a version string. A capability check answers the
# question we actually have.
_DTYPE_HAS_ITEMSIZE = hasattr(torch.float32, "itemsize")

# The fallback, for torch 2.0: the only way to ask is to build a tensor, which is far too much to do
# once per tensor streamed. Memoised by dtype, so a model costs a handful of entries rather than one
# allocation per tensor.
#
# Safe to share: it memoises an immutable mapping, so two threads racing compute the same value.
_element_sizes = {}


def element_size_of(torch_dtype: torch.dtype) -> int:
    """Bytes per element. Asked once per tensor streamed, so it must not allocate."""
    if _DTYPE_HAS_ITEMSIZE:
        return torch_dtype.itemsize

    if torch_dtype not in _element_sizes:
        _element_sizes[torch_dtype] = torch.tensor([], dtype=torch_dtype).element_size()
    return _element_sizes[torch_dtype]


logger = logging.getLogger(__name__)


def _is_object_storage_path(path: str) -> bool:
    return is_s3_path(path) or is_gs_path(path) or is_azure_path(path)


def _get_actual_file_size(path: str) -> Optional[int]:
    """Physical size of path, local filesystem only. Object storage not checked - costs extra
    requests on the hot loading path either way; see issue #197 for the zero-cost fix."""
    if _is_object_storage_path(path):
        return None
    return os.path.getsize(path)


def _validate_physical_length(path: str, expected_total_bytes: int, actual_bytes: Optional[int]) -> None:
    """Compares the header's declared total against the file's actual size. Pure - actual_bytes
    is resolved by the caller; None means unknown, nothing to check."""
    if actual_bytes is None:
        return
    if actual_bytes < expected_total_bytes:
        raise ValueError(
            f"Corrupted File: '{path}' is truncated - header declares {expected_total_bytes} "
            f"total bytes but the file is only {actual_bytes} bytes."
        )
    if actual_bytes > expected_total_bytes:
        raise ValueError(
            f"Corrupted File: '{path}' has {actual_bytes} bytes but the header only declares "
            f"a total file size of {expected_total_bytes} bytes - "
            f"{actual_bytes - expected_total_bytes} extra trailing bytes."
        )


class SafetensorsMetadata:
    def __init__(self, blob: Any, offset: int) -> None:
        self.offset = offset
        self.tensors_metadata = []
        self.read_sizes = []

        for name, safetensor_metadata in blob.items():
            if name != "__metadata__":
                # Ensure required keys exist before processing
                if SAFETENSORS_DATA_OFFSETS_KEY not in safetensor_metadata:
                    raise ValueError(f"Corrupted Header: Tensor '{name}' missing {SAFETENSORS_DATA_OFFSETS_KEY}")
                
                tensor_metadata = SafetensorMetadata(name, safetensor_metadata)
                self.tensors_metadata.append(tensor_metadata)

        # Size breaks ties so a ZERO ELEMENT tensor sorts before a real tensor that starts at the same
        # offset - data_offsets [16, 16] and [16, 48] share a start. Without the tie-break the order comes
        # from the header's key order via the stable sort, and if the real tensor happened to come first
        # the gap check below would compute 16 + 32 > 16 and reject a perfectly good file as overlapping.
        self.tensors_metadata.sort(key=lambda x: (x.offsets.start, x.get_bytesize()))

        # The pairwise loop below only compares CONSECUTIVE tensors, so it can't catch the
        # first one starting away from byte 0 of the data section.
        if self.tensors_metadata and self.tensors_metadata[0].offsets.start != 0:
            raise ValueError(
                f"Corrupted File: Tensor '{self.tensors_metadata[0].name}' does not start at the "
                f"beginning of the data section (starts at {self.tensors_metadata[0].offsets.start})."
            )

        for i in range(len(self.tensors_metadata)):
            current_tensor = self.tensors_metadata[i]

            # Logical check for individual tensor offsets
            if current_tensor.offsets.start > current_tensor.offsets.end:
                raise ValueError(f"Corrupted Offset: Tensor '{current_tensor.name}' start ({current_tensor.offsets.start}) > end ({current_tensor.offsets.end})")
            
            required_size = current_tensor.get_bytesize()

            if i < len(self.tensors_metadata) - 1:
                current_start = self.tensors_metadata[i].offsets.start
                next_start = self.tensors_metadata[i + 1].offsets.start
                
                # Check for overlapping tensors
                # If tensors overlap, next_start - current_start < size, leading to data corruption.
                if current_start + required_size > next_start:
                    raise ValueError(f"Corrupted File: Tensor '{current_tensor.name}' overlaps with next tensor. (Ends at {current_start + required_size}, next starts at {next_start})")

                # Check for holes/gaps between tensors
                if current_start + required_size < next_start:
                     raise ValueError(f"Corrupted File: Gaps between tensors are not allowed. Tensor '{current_tensor.name}' ends at {current_start + required_size}, but next tensor starts at {next_start}.")

            self.read_sizes.append(required_size)

    @staticmethod
    def _read_raw_headers(
        fs: DistributedStreamer,
        filenames: List[str],
        s3_credentials: Optional[S3Credentials],
        discover_ranks: bool = True,
        memory_limit: Optional[int] = None,
    ) -> Dict[int, Tuple[int, bytes]]:
        # 1. Read the first 8 bytes (The Header Size)
        # ring_buffers=1: this sweep is one 8-byte range per file, and at the default depth the ring
        # gives each range its own buffer - so 17 shards become 17 submissions, each a full round-trip
        # through the C++ layer to read 8 bytes. There is nothing to overlap here either way.
        fs.stream_files(
            file_stream_requests=[FileChunks.contiguous(i, filenames[i], 0, [SAFETENSORS_HEADER_BUFFER_SIZE]) for i in range(len(filenames))],
            credentials=s3_credentials,
            device="cpu",
            is_distributed=False,
            discover_ranks=discover_ranks,
            ring_buffers=1,
            memory_limit=memory_limit,
        )

        header_sizes: Dict[int, int] = {}

        # Wrap the first loop to catch truncation during size read
        try:
            for file_index, ready_chunk_index, buffer in fs.get_chunks():
                if buffer.nelement() < 8:
                    raise ValueError(f"File {filenames[file_index]} is truncated or empty.")

                size = struct.unpack(
                    LITTLE_ENDIAN_LONG_LONG_STRUCT_FORMAT, buffer.numpy()
                )[0]

                if size > MAX_HEADER_SIZE:
                    raise ValueError(
                        f"Corrupted File: Header size {size} in {filenames[file_index]} "
                        f"exceeds limit of {MAX_HEADER_SIZE} bytes."
                    )

                header_sizes[file_index] = size
        except Exception as e:
            if isinstance(e, ValueError):
                raise e
            raise ValueError(f"Streamer failed to read header size (likely truncated file): {str(e)}")

        # 2. Read the JSON Header Body
        raw_headers: Dict[int, Tuple[int, bytes]] = {}
        fs.stream_files(
            file_stream_requests=[
                FileChunks.contiguous(i, filenames[i], SAFETENSORS_HEADER_BUFFER_SIZE, [header_size])
                for i, header_size in header_sizes.items()
            ],
            credentials=s3_credentials,
            device="cpu",
            is_distributed=False,
            discover_ranks=discover_ranks,
            ring_buffers=1,
            memory_limit=memory_limit,
        )

        try:
            for file_index, ready_chunk_index, buffer in fs.get_chunks():
                raw_headers[file_index] = (header_sizes[file_index], bytes(buffer.numpy()))
        except Exception as e:
            if isinstance(e, ValueError):
                raise e
            raise ValueError(f"Streamer failed to read header body (likely truncated file): {str(e)}")

        return raw_headers

    @staticmethod
    def _build_metadata_from_raw(path: str, header_size: int, raw_json: bytes) -> "SafetensorsMetadata":
        try:
            json_str = raw_json.decode("utf-8")
            blob = json.loads(json_str)
        except UnicodeDecodeError:
            raise ValueError(f"Corrupted File: Header in {path} is not valid UTF-8.")
        except json.JSONDecodeError as e:
            raise ValueError(f"Corrupted File: Header in {path} is not valid JSON. Error: {e}")

        smeta = SafetensorsMetadata(blob, header_size + SAFETENSORS_HEADER_BUFFER_SIZE)
        # SafetensorsMetadata guarantees the first tensor starts at 0 and no gaps follow, so
        # the last tensor's end is the full declared data size.
        last_end = smeta.tensors_metadata[-1].offsets.end if smeta.tensors_metadata else 0
        actual_bytes = _get_actual_file_size(path)
        _validate_physical_length(path, smeta.offset + last_end, actual_bytes)
        return smeta

    @staticmethod
    def _sharded_raw_headers(
        fs: DistributedStreamer,
        filenames: List[str],
        s3_credentials: Optional[S3Credentials],
        memory_limit: Optional[int] = None,
        *,
        device: Optional[str] = "cpu",
    ) -> Optional[Dict[int, Tuple[int, bytes]]]:
        """Assign files round-robin and exchange raw headers on the Gloo discovery group.

        All ranks must use the same ordered filenames because headers are exchanged
        by index. SafetensorsStreamer.stream_files sorts the paths before this call.

        Only object storage benefits from avoiding two requests per file per rank.
        Local files are served from the page cache after the first read.

        Returns None when the caller should read every header locally. The tensor
        memory check runs later because it needs the sizes from these headers.
        """
        params = getattr(fs, "params", None)
        mode = os.environ.get("RUNAI_STREAMER_DIST", "auto")
        if not (
            len(filenames) > 1
            and all(_is_object_storage_path(p) for p in filenames)
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and hasattr(params, "discover_local_ranks")
            and not _dist_mod._distribution_is_lost()
            and _dist_mod._distribution_backend(device=host_or_device(device), mode=mode).backend is not None
        ):
            return None

        # The C++ layer reads RUNAI_STREAMER_PROCESS_GROUP_SIZE on the first submission.
        try:
            params.broadcast_timeout = params.get_broadcast_timeout()
            params.discover_local_ranks()
        except Exception:
            if not _dist_mod._distribution_is_lost():
                raise
            return None

        group = _dist_mod._group_cache.get(("discovery",))
        if group is None:
            return None

        world_size = dist.get_world_size(group=group)
        # all_gather_object pads even empty ranks to the largest serialized payload.
        if len(filenames) < world_size:
            return None

        my_rank = dist.get_rank(group=group)
        mine = range(my_rank, len(filenames), world_size)

        # A failed reader must still join the gather so peers receive its error.
        local_error = None
        try:
            fetched = SafetensorsMetadata._read_raw_headers(
                fs=fs,
                filenames=[filenames[i] for i in mine],
                s3_credentials=s3_credentials,
                discover_ranks=False,
                memory_limit=memory_limit,
            )
            payload: Dict[Any, Any] = {i: fetched[k] for k, i in enumerate(mine)}
        except Exception as error:
            local_error = error
            payload = {"__error__": str(error)}

        worker = fs.distributed_streamer
        reusing_group = worker.distribution_group is not None and worker.group_job is dist.group.WORLD
        gathered: List[Any] = [None] * world_size
        try:
            dist.all_gather_object(gathered, payload, group=group)
            # Detect a rank that failed after sending its gather payload before entering device collectives.
            dist.barrier(group=group)
        except Exception:
            _dist_mod._lose_distribution()
            if reusing_group:
                worker.release_group(poisoned=True)
            logger.warning(
                "[RunAI Streamer] Could not exchange safetensors headers between ranks - "
                "reading every header on this rank", exc_info=True)
            return None

        # The failing rank still has the original exception, including its type and traceback.
        if local_error is not None:
            raise local_error

        failures = [
            (rank, part["__error__"])
            for rank, part in enumerate(gathered)
            if "__error__" in part
        ]
        if failures:
            details = "; ".join(f"rank {rank}: {message}" for rank, message in failures)
            raise ValueError(f"Safetensors header read failed on {details}")

        merged: Dict[int, Tuple[int, bytes]] = {}
        for part in gathered:
            merged.update(part)
        return merged

    @staticmethod
    def from_files(
        fs: DistributedStreamer,
        filenames: List[str],
        s3_credentials: Optional[S3Credentials],
        discover_ranks: bool = True,
        memory_limit: Optional[int] = None,
        *,
        device: Optional[str] = "cpu",
    ) -> List["SafetensorsMetadata"]:
        raw_headers = (
            SafetensorsMetadata._sharded_raw_headers(
                fs=fs,
                filenames=filenames,
                s3_credentials=s3_credentials,
                memory_limit=memory_limit,
                device=device,
            )
            if discover_ranks else None
        )
        if raw_headers is None:
            # a distributed load discovers in its first read, because that read fixes the queue depth of the CPP layer
            raw_headers = SafetensorsMetadata._read_raw_headers(
                fs=fs,
                filenames=filenames,
                s3_credentials=s3_credentials,
                discover_ranks=discover_ranks,
                memory_limit=memory_limit,
            )

        return [
            SafetensorsMetadata._build_metadata_from_raw(filenames[i], *raw_headers[i])
            for i in range(len(filenames))
        ]

class SafetensorMetadata:
    def __init__(self, name: str, safetensorMetadata: Any) -> None:
        self.name = name
        self.shape = safetensorMetadata[SAFETENSORS_SHAPE_KEY]
        self.dtype = safetensorMetadata[SAFETENSORS_DTYPE_KEY]
        self.offsets = Offsets(safetensorMetadata[SAFETENSORS_DATA_OFFSETS_KEY])

        self._validate_shape_consistency()

    def _values_per_element(self) -> int:
        """Logical values one torch element holds. Safetensors records the logical shape, so for a packed
        dtype this is what separates the header's dimensions from the torch storage."""
        return PACKED_VALUES_PER_ELEMENT.get(self.dtype, 1)

    def get_storage_shape(self) -> List[int]:
        """Shape of the torch tensor. Equal to the header's shape except for a packed dtype, which stores
        its values along the last axis: F4 is float4_e2m1fn_x2, two values per element.

        Stricter than the safetensors reference, which only requires the total bit count to be a multiple
        of 8: shape [2, 3] passes there, but torch has no shape for 1.5 elements along the last axis."""
        values = self._values_per_element()
        if values == 1:
            return list(self.shape)

        if not self.shape or self.shape[-1] % values != 0:
            raise ValueError(
                f"Corrupted Tensor '{self.name}': {self.dtype} packs {values} values per element along "
                f"the last axis, so shape {self.shape} cannot be represented as a torch tensor "
                f"(the last dimension must be a multiple of {values})."
            )
        return list(self.shape[:-1]) + [self.shape[-1] // values]

    def _validate_shape_consistency(self):
        # 1. Calculate total number of torch elements - the packed shape, not the logical one
        num_elements = 1
        for dim in self.get_storage_shape():
            num_elements *= dim
        
        # 2. Identify the actual bytes reserved in the file
        actual_bytes = self.offsets.get_diff()        

        expected_bytes = num_elements * self.get_element_size()

        # 3. Final Validation
        if expected_bytes != actual_bytes:
            raise ValueError(
                f"Corrupted Tensor '{self.name}': "
                f"Shape claims {expected_bytes} bytes ({self.shape} x {self.dtype}), "
                f"but offsets reserve {actual_bytes} bytes."
            )

    def get_bytesize(self) -> int:
        return self.offsets.get_diff()

    def get_item_count(self) -> int:
        count = 1
        for dim in self.get_storage_shape():
            count *= dim
        return count

    def get_element_size(self) -> int:
        return element_size_of(self.get_torch_dtype())

    def get_torch_dtype(self) -> torch.dtype:
        # Handle unknown/unsupported dtypes
        if self.dtype not in safetensors_to_torch_dtype:
            raise ValueError(f"Unsupported dtype '{self.dtype}' in tensor '{self.name}'")
        return safetensors_to_torch_dtype[self.dtype]

    def slice_dim0(self, start_row: int, end_row: int) -> Tuple["SafetensorMetadata", int, int]:
        """Return (sliced_metadata, relative_byte_offset, byte_size) for rows [start_row, end_row)."""
        if (
            isinstance(start_row, bool)
            or isinstance(end_row, bool)
            or not isinstance(start_row, int)
            or not isinstance(end_row, int)
        ):
            raise ValueError(
                f"Invalid dim-0 slice ({start_row!r}, {end_row!r}) for tensor '{self.name}': "
                "bounds must be ints"
            )
        if not self.shape:
            raise ValueError(f"Cannot slice 0-D tensor '{self.name}' along dim 0")
        num_rows = self.shape[0]
        if not (0 <= start_row <= end_row <= num_rows):
            raise ValueError(
                f"Invalid dim-0 slice [{start_row}, {end_row}) for tensor '{self.name}' "
                f"with shape {self.shape}"
            )
        total_bytes = self.get_bytesize()
        sliced_rows = end_row - start_row
        values = self._values_per_element()
        if len(self.shape) == 1 and values > 1:
            if start_row % values != 0 or end_row % values != 0:
                raise ValueError(
                    f"Invalid dim-0 slice [{start_row}, {end_row}) for packed {self.dtype} "
                    f"tensor '{self.name}' with shape {self.shape}: endpoints must be "
                    f"multiples of {values}"
                )
            elem_bytes = self.get_element_size()
            rel_offset = self.offsets.start + (start_row // values) * elem_bytes
            sliced_bytes = (sliced_rows // values) * elem_bytes
        else:
            if num_rows == 0:
                row_bytes = 0
            else:
                if total_bytes % num_rows != 0:
                    raise ValueError(
                        f"Tensor '{self.name}' ({self.shape} x {self.dtype}, {total_bytes} bytes) "
                        f"does not have an integer byte stride along dim 0"
                    )
                row_bytes = total_bytes // num_rows
            rel_offset = self.offsets.start + start_row * row_bytes
            sliced_bytes = sliced_rows * row_bytes

        sliced_meta = SafetensorMetadata(
            self.name,
            {
                SAFETENSORS_DTYPE_KEY: self.dtype,
                SAFETENSORS_SHAPE_KEY: [sliced_rows, *self.shape[1:]],
                SAFETENSORS_DATA_OFFSETS_KEY: [rel_offset, rel_offset + sliced_bytes],
            },
        )
        return sliced_meta, rel_offset, sliced_bytes


class Offsets:
    def __init__(self, offsets: List[int]) -> None:
        self.start = offsets[0]
        self.end = offsets[1]

    def get_diff(self) -> int:
        return self.end - self.start


def prepare_request(
    fs: DistributedStreamer,
    paths: List[str],
    s3_credentials: Optional[S3Credentials],
    discover_ranks: bool = True,
    memory_limit: Optional[int] = None,
    *,
    device: Optional[str] = "cpu",
) -> List[Tuple[int, List[SafetensorMetadata], List[int]]]:
    safetensors_metadatas = SafetensorsMetadata.from_files(
        fs=fs,
        filenames=paths,
        s3_credentials=s3_credentials,
        discover_ranks=discover_ranks,
        memory_limit=memory_limit,
        device=device,
    )
    return [(
        safetensors_metadata.offset,
        safetensors_metadata.tensors_metadata,
        safetensors_metadata.read_sizes,
    ) for safetensors_metadata in safetensors_metadatas]


def requires_alignment_copy(buffer: Any, tensor_metadata: SafetensorMetadata) -> bool:
    """Whether this buffer's address is one the tensor's dtype cannot be read from.

    A tensor is placed where the ring puts it, and the ring cannot always choose: under O_DIRECT a
    range's address must be CONGRUENT to its file offset modulo the block, which is not alignment, so a
    tensor at an odd file offset gets an odd address. safetensors has 1-byte dtypes, so one odd-sized
    tensor leaves everything packed after it odd.

    Torch does not catch this. Its rule is `storage_offset`, and `torch.from_numpy` gives 0 whatever
    the address, so `create_torch_tensor` succeeds on a misaligned buffer and hands out a tensor that
    looks correct. It survives a plain copy, which is all a weight loader does with it today - but not
    a caller that keeps the tensor and quantizes or casts it on the host.

    A PREDICATE, so the copy and its accounting stay with the session that owns them.
    """
    if tensor_metadata.get_item_count() == 0:
        return False

    element_size = tensor_metadata.get_element_size()
    return element_size > 1 and buffer.data_ptr() % element_size != 0


def create_torch_tensor(
    buffer: Any, tensor_metadata: SafetensorMetadata
) -> torch.Tensor:
    storage_shape = tensor_metadata.get_storage_shape()

    if tensor_metadata.get_item_count() == 0:
        # No data to view, but the buffer is on the requested device. Allocate there too, so an empty
        # tensor is yielded where every other tensor of the load is.
        return torch.empty(
            storage_shape, dtype=tensor_metadata.get_torch_dtype(), device=buffer.device
        )

    tensor = buffer.view(tensor_metadata.get_torch_dtype())
    
    # Reshape the tensor to its final, correct shape.
    return tensor.view(storage_shape)