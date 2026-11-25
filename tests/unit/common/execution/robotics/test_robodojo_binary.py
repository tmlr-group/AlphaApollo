"""Negotiated OpenPI transport preserves pixels and legacy no-replay behavior."""

import socket
import struct
import threading

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime.backends.robodojo import protocol
from alphaapollo.domains.robotics.runtime.backends.robodojo.rpc import _Client
from alphaapollo.domains.robotics.runtime.backends.robodojo.worker import serve_connection


@pytest.fixture
def codec():
    return pytest.importorskip("openpi_client.msgpack_numpy")


def round_trip(value, **options):
    left, right = socket.socketpair()
    try:
        protocol.send(left, value, **options)
        return protocol.receive_frame(right, allow_msgpack=True)
    finally:
        left.close()
        right.close()


def test_binary_pixels_dtype_and_strides_preserved(codec):
    rgb = np.arange(360, dtype=np.uint8).reshape(10, 12, 3)[::-1, ::2]
    value, actual_codec = round_trip({"rgb": rgb, "instruction": "blocks"}, codec=protocol.MSGPACK)
    assert actual_codec == protocol.MSGPACK
    np.testing.assert_array_equal(value["rgb"], rgb)
    assert value["rgb"].dtype == rgb.dtype


def test_json_semantics_retained_for_nonstring_keys_and_large_ints(codec):
    value, actual_codec = round_trip({1: 2**80}, codec=protocol.MSGPACK)
    assert actual_codec == "json" and value == {"1": 2**80}


def test_missing_optional_codec_keeps_json(monkeypatch):
    monkeypatch.setattr(protocol, "_msgpack_codec", lambda: None)
    actual, actual_codec = round_trip({"state": np.zeros(14)}, codec=protocol.MSGPACK)
    assert actual_codec == "json" and actual["state"].shape == (14,)


def test_binary_requires_negotiation(codec):
    left, right = socket.socketpair()
    try:
        protocol.send(left, {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}, codec=protocol.MSGPACK)
        with pytest.raises(ValueError, match="not negotiated"):
            protocol.receive(right)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize(
    "dtype,shape,data", [("O", [1], b"12345678"), ("f8", [2**60], b""), ("u1", [3], b"x")]
)
def test_malformed_binary_envelope_rejected_before_array_decode(codec, dtype, shape, data):
    with pytest.raises(ValueError):
        protocol._decode_binary(
            {b"__ndarray__": True, b"dtype": dtype, b"shape": shape, b"data": data}
        )


def test_nonfinite_binary_input_rejected(codec):
    with pytest.raises(ValueError, match="array"):
        round_trip({"state": np.array([float("nan")])}, codec=protocol.MSGPACK)


def test_client_worker_negotiate_then_round_trip_without_extra_reset(codec):
    left, right = socket.socketpair()
    calls, errors = [], []
    rgb = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)

    class Worker:
        def dispatch(self, op, args):
            calls.append(op)
            return {"name": "native"} if op == "metadata" else {"rgb": rgb}

    def peer():
        try:
            with right:
                serve_connection(right, Worker())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=peer)
    thread.start()
    client = _Client(left)
    try:
        assert protocol.MSGPACK in client.request("metadata")["rpc_codecs"]
        np.testing.assert_array_equal(client.request("reset")["rgb"], rgb)
        assert calls == ["metadata", "reset"]
    finally:
        client.close()
        thread.join(timeout=3)
    assert not thread.is_alive() and not errors


def test_old_json_worker_never_receives_binary(codec):
    left, right = socket.socketpair()
    codecs, errors = [], []

    def peer():
        try:
            with right:
                for _ in range(2):
                    request, used = protocol.receive_frame(right)
                    codecs.append(used)
                    protocol.send(
                        right, dict(version=protocol.VERSION, id=request["id"], ok=True, result={})
                    )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=peer)
    thread.start()
    client = _Client(left)
    try:
        client.request("metadata")
        client.request("reset")
    finally:
        client.close()
        thread.join(timeout=3)
    assert not thread.is_alive() and codecs == ["json", "json"] and not errors


def test_unknown_binary_frame_rejected():
    left, right = socket.socketpair()
    try:
        data = b"\xc1unknown"
        left.sendall(struct.pack("!I", len(data)) + data)
        with pytest.raises(ValueError, match="Unknown"):
            protocol.receive(right, allow_msgpack=True)
    finally:
        left.close()
        right.close()
