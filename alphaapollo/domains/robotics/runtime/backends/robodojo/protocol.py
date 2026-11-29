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
MSGPACK = "msgpack_numpy_v1"
_BINARY_HEADER = b"\xc1AMP1"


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


def _msgpack_codec():
    try:
        from openpi_client import msgpack_numpy
    except ImportError:
        return None
    return msgpack_numpy


def available_codecs():
    return ["json", MSGPACK] if _msgpack_codec() is not None else ["json"]


def _binary_compatible(value):
    """Preserve JSON key and large-integer behavior for legacy callers."""
    if isinstance(value, dict):
        return all(isinstance(k, str) and _binary_compatible(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_binary_compatible(v) for v in value)
    if isinstance(value, int):
        return -(2**63) <= value < 2**64
    return True


def _validate_binary(value):
    if isinstance(value, np.ndarray):
        if (
            value.dtype.kind not in "buif"
            or value.ndim > 4
            or value.nbytes > MAX_BYTES
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid worker array")
    elif isinstance(value, dict):
        for item in value.values():
            _validate_binary(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_binary(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite worker value")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise TypeError(f"Unsupported worker value: {type(value).__name__}")


def _decode_binary(value):
    """Check the numeric envelope before OpenPI allocates or reshapes arrays."""
    codec = _msgpack_codec()
    if b"__ndarray__" in value:
        if (
            set(value) != {b"__ndarray__", b"data", b"dtype", b"shape"}
            or value[b"__ndarray__"] is not True
        ):
            raise ValueError("Malformed worker array")
        dtype, shape, data = np.dtype(value[b"dtype"]), value[b"shape"], value[b"data"]
        if (
            dtype.kind not in "buif"
            or not isinstance(shape, (list, tuple))
            or len(shape) > 4
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("Invalid worker array dtype or shape")
        size = math.prod(shape) * dtype.itemsize
        if size > MAX_BYTES or not isinstance(data, bytes) or len(data) != size:
            raise ValueError("Worker array length mismatch or limit exceeded")
        array = codec.unpack_array(value)
        _validate_binary(array)
        return array
    if b"__npgeneric__" in value:
        if (
            set(value) != {b"__npgeneric__", b"data", b"dtype"}
            or value[b"__npgeneric__"] is not True
        ):
            raise ValueError("Malformed worker scalar")
        if np.dtype(value[b"dtype"]).kind not in "buif" or not isinstance(
            value[b"data"], (int, float, bool)
        ):
            raise ValueError("Invalid worker scalar")
        scalar = codec.unpack_array(value).item()
        _validate_binary(scalar)
        return scalar
    return value


def send(connection, value, *, codec="json"):
    if codec not in {"json", MSGPACK}:
        raise ValueError("Unknown worker codec")
    binary = _msgpack_codec() if codec == MSGPACK and _binary_compatible(value) else None
    if binary is None:
        data = json.dumps(value, default=_encode, allow_nan=False, separators=(",", ":")).encode()
    else:
        _validate_binary(value)
        data = _BINARY_HEADER + binary.packb(value)
    if len(data) > MAX_BYTES:
        raise ValueError("Worker message exceeds limit")
    connection.sendall(struct.pack("!I", len(data)) + data)


def receive_frame(connection, *, allow_msgpack=False):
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
    data = read(size)
    if data.startswith(_BINARY_HEADER):
        codec = _msgpack_codec()
        if not allow_msgpack or codec is None:
            raise ValueError("Binary worker transport was not negotiated")
        value = codec.unpackb(data[len(_BINARY_HEADER) :], object_hook=_decode_binary)
        _validate_binary(value)
        return value, MSGPACK
    if data.startswith(b"\xc1"):
        raise ValueError("Unknown worker binary frame")
    return json.loads(data, object_hook=_decode), "json"


def receive(connection, *, allow_msgpack=False):
    return receive_frame(connection, allow_msgpack=allow_msgpack)[0]
