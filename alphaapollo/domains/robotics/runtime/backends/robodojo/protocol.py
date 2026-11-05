"""Bounded, data-only transport for the isolated native harness worker.

No pickle or code loading. A connection carries serial requests and never retries
an operation: a missing acknowledgment makes the simulator state uncertain.
"""

import base64
import json
import math
import struct

import numpy as np

VERSION = "apollo_robodojo_harness_rpc_v1"
MAX_BYTES = 32 * 1024 * 1024


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "buif" or not np.isfinite(value).all():
            raise ValueError("Only finite numeric arrays may cross the worker boundary")
        return {
            "__array__": base64.b64encode(value.tobytes()).decode(),
            "dtype": value.dtype.str,
            "shape": value.shape,
        }
    raise TypeError(f"Unsupported worker value: {type(value).__name__}")


def _decode(value):
    if "__array__" not in value:
        return value
    if set(value) != {"__array__", "dtype", "shape"}:
        raise ValueError("Malformed worker array")
    dtype, shape = np.dtype(value["dtype"]), value["shape"]
    if (
        dtype.kind not in "buif"
        or len(shape) > 4
        or any(type(n) is not int or n < 0 for n in shape)
    ):
        raise ValueError("Invalid worker array dtype or shape")
    size = math.prod(shape) * dtype.itemsize
    if size > MAX_BYTES:
        raise ValueError("Worker array exceeds limit")
    data = base64.b64decode(value["__array__"], validate=True)
    if len(data) != size:
        raise ValueError("Worker array length mismatch")
    array = np.frombuffer(data, dtype=dtype).reshape(shape)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite worker array")
    return array


def send(connection, value):
    data = json.dumps(value, default=_encode, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_BYTES:
        raise ValueError("Worker message exceeds limit")
    connection.sendall(struct.pack("!I", len(data)) + data)


def receive(connection):
    def read(size):
        parts = bytearray()
        while len(parts) < size:
            part = connection.recv(size - len(parts))
            if not part:
                raise EOFError("Worker connection closed")
            parts.extend(part)
        return bytes(parts)

    size = struct.unpack("!I", read(4))[0]
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Invalid worker message length")
    return json.loads(read(size), object_hook=_decode)
