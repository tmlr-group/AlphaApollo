"""OpenPI MessagePack transport with public WebSocket lifecycle controls.

Serialization and frames match the pinned OpenPI client. Startup and inference
deadlines belong to OpenPIClientPolicy; a second heartbeat deadline must not
close the socket while the synchronous policy server compiles its first call.
"""

from __future__ import annotations

import inspect
import time


class OpenPIConnection:
    """One connection, its initial metadata frame, and sequential inference."""

    def __init__(
        self, *, host: str, port: int, api_key: str | None = None, startup_timeout_s: float
    ) -> None:
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self.endpoint = f"ws://{host}:{port}"
        self._codec = msgpack_numpy
        self._packer = msgpack_numpy.Packer()
        deadline = time.monotonic() + startup_timeout_s
        options = {}
        # Sync clients before websockets 15 have no heartbeat and no parameter.
        if "ping_interval" in inspect.signature(connect).parameters:
            options["ping_interval"] = None
        self._connection = connect(
            self.endpoint,
            compression=None,
            max_size=None,
            additional_headers={"Authorization": f"Api-Key {api_key}"} if api_key else None,
            open_timeout=startup_timeout_s,
            close_timeout=0,
            **options,
        )
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("OpenPI metadata handshake exceeded its startup deadline")
            self._metadata = msgpack_numpy.unpackb(self._connection.recv(timeout=remaining))
        except BaseException:
            self.close()
            raise

    def get_server_metadata(self):
        return self._metadata

    def infer(self, obs):
        self._connection.send(self._packer.pack(obs))
        response = self._connection.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return self._codec.unpackb(response)

    def close(self) -> None:
        self._connection.close()
