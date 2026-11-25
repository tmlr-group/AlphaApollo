"""Client for Apollo's serialized native harness worker."""

import hashlib
import socket
import uuid
from pathlib import Path

from alphaapollo.domains.robotics.runtime.backends.robodojo import protocol

_PROTOCOL_SHA256 = hashlib.sha256(Path(protocol.__file__).read_bytes()).hexdigest()


class _Client:
    def __init__(self, connection):
        self.socket = connection
        self._codec = "json"

    def request(self, op, **args):
        request_id = uuid.uuid4().hex
        try:
            protocol.send(
                self.socket,
                dict(version=protocol.VERSION, id=request_id, op=op, args=args),
                codec="json" if op == "metadata" else self._codec,
            )
            reply = protocol.receive(self.socket, allow_msgpack=self._codec == protocol.MSGPACK)
            if reply.get("version") != protocol.VERSION or reply.get("id") != request_id:
                raise ValueError("Worker response identity mismatch")
            if reply.get("ok") is not True:
                raise RuntimeError(f"RoboDojo worker failed: {reply.get('error', 'unknown error')}")
            result = reply["result"]
            if op == "metadata":
                advertised = result.get("rpc_codecs", ["json"])
                self._codec = (
                    protocol.MSGPACK
                    if protocol.MSGPACK in advertised
                    and protocol.MSGPACK in protocol.available_codecs()
                    else "json"
                )
            return result
        except BaseException:
            self.close()
            raise

    def close(self):
        self.socket.close()


def connect_robodojo(*, host, port, timeout_s, connect_timeout_s=None):
    connection = socket.create_connection((host, port), timeout=connect_timeout_s or timeout_s)
    connection.settimeout(timeout_s)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return _Client(connection)
