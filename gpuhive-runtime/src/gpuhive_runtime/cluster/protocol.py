"""
GPUHive Distributed Protocol: High-speed zero-copy tensor serialization & network RPC messages.
"""

import io
import json
import struct
from typing import Dict, Any, Tuple
import numpy as np


class TensorProtocol:
    """Encodes and decodes multi-dimensional NumPy arrays and task metadata for network transfer."""

    @staticmethod
    def serialize_tensors(tensors: Dict[str, np.ndarray], metadata: Dict[str, Any]) -> bytes:
        """
        Binary layout:
        [4 bytes header length N]
        [N bytes JSON metadata]
        For each tensor:
            [4 bytes name length M]
            [M bytes name UTF-8]
            [8 bytes buffer length B]
            [B bytes raw np.save binary buffer]
        """
        meta_bytes = json.dumps(metadata).encode("utf-8")
        out = bytearray()
        out.extend(struct.pack("!I", len(meta_bytes)))
        out.extend(meta_bytes)

        # Write number of tensors
        out.extend(struct.pack("!I", len(tensors)))

        for name, arr in tensors.items():
            name_bytes = name.encode("utf-8")
            out.extend(struct.pack("!I", len(name_bytes)))
            out.extend(name_bytes)

            bio = io.BytesIO()
            np.save(bio, np.ascontiguousarray(arr), allow_pickle=False)
            arr_bytes = bio.getvalue()

            out.extend(struct.pack("!Q", len(arr_bytes)))
            out.extend(arr_bytes)

        return bytes(out)

    @staticmethod
    def deserialize_tensors(data: bytes) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Unpacks binary payload into (tensors_dict, metadata_dict)."""
        offset = 0

        # 1. Metadata
        meta_len = struct.unpack_from("!I", data, offset)[0]
        offset += 4
        meta_bytes = data[offset : offset + meta_len]
        offset += meta_len
        metadata = json.loads(meta_bytes.decode("utf-8"))

        # 2. Number of tensors
        num_tensors = struct.unpack_from("!I", data, offset)[0]
        offset += 4

        tensors: Dict[str, np.ndarray] = {}
        for _ in range(num_tensors):
            name_len = struct.unpack_from("!I", data, offset)[0]
            offset += 4
            name = data[offset : offset + name_len].decode("utf-8")
            offset += name_len

            arr_len = struct.unpack_from("!Q", data, offset)[0]
            offset += 8
            arr_bytes = data[offset : offset + arr_len]
            offset += arr_len

            bio = io.BytesIO(arr_bytes)
            tensors[name] = np.load(bio, allow_pickle=False)

        return tensors, metadata

