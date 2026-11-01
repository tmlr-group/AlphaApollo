"""Data-only RPC bounds and no-replay behavior, without simulator dependencies."""

import socket
import struct
import threading

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.robodojo import protocol
from alphaapollo.common.execution.robotics.backends.robodojo.rpc import _Client


def test_numeric_observation_round_trip():
    left, right = socket.socketpair()
    try:
        value = {"image": np.arange(60, dtype=np.uint8).reshape(4, 5, 3), "instruction": "塔"}
        protocol.send(left, value)
        actual = protocol.receive(right)
        np.testing.assert_array_equal(actual["image"], value["image"])
        assert actual["instruction"] == value["instruction"]
    finally:
        left.close()
        right.close()


def test_oversized_frame_rejected_before_reading_body():
    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("!I", protocol.MAX_BYTES + 1))
        with pytest.raises(ValueError, match="length"):
            protocol.receive(right)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize(
    "dtype,shape,data", [("O", [1], "AAAA"), ("f8", [999999999], ""), ("u1", [4], "YQ==")]
)
def test_untrusted_array_header_rejected(dtype, shape, data):
    with pytest.raises(ValueError):
        protocol._decode({"__array__": data, "dtype": dtype, "shape": shape})


def test_mismatched_ack_closes_connection_without_replay():
    left, right = socket.socketpair()
    requests = []

    def peer():
        requests.append(protocol.receive(right))
        protocol.send(right, dict(version=protocol.VERSION, id="wrong", ok=True, result={}))

    thread = threading.Thread(target=peer)
    thread.start()
    client = _Client(left)
    try:
        with pytest.raises(ValueError, match="identity"):
            client.request("chunk_step", actions=[[0] * 14])
        assert left.fileno() == -1
        assert len(requests) == 1
    finally:
        thread.join(timeout=2)
        left.close()
        right.close()
