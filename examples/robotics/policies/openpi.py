"""Thin AlphaApollo client for a pinned OpenPI policy server (#294).

The GPU process runs OpenPI's official ``scripts/serve_policy.py`` (commit
``15a9616a00943ada6c20a0f158e3adb39df2ccac``) in its own environment; this
module speaks only the official WebSocket client protocol from the
lightweight ``openpi_client`` package, so the AlphaApollo process never
imports the OpenPI JAX runtime.

The pinned ``WebsocketClientPolicy`` leaves three lifecycle gaps this class
closes. Its constructor waits for the server forever, so startup gets a
reachability deadline. It exposes no ``close()``, so cleanup is explicit and
idempotent here. And ``infer`` accepts no timeout, so each delegated call
runs on a daemon thread with a deadline; a call that misses it is abandoned,
never retried, and the connection is marked unusable.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

__all__ = ["OpenPIClientPolicy"]

_T = TypeVar("_T")


def _call_with_deadline(fn: Callable[[], _T], timeout_s: float, failure: str) -> _T:
    """Run ``fn`` on a daemon thread and raise ``TimeoutError`` past the deadline.

    Daemon on purpose: an abandoned call may stay blocked on the socket
    forever, and it must not keep the process alive at exit.
    """
    outcome: list[_T] = []
    error: list[BaseException] = []

    def run() -> None:
        try:
            outcome.append(fn())
        except BaseException as exc:  # surfaced to the caller below
            error.append(exc)

    worker = threading.Thread(target=run, daemon=True, name="openpi-policy-call")
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise TimeoutError(f"{failure} exceeded {timeout_s}s; call abandoned (no retry)")
    if error:
        raise error[0]
    return outcome[0]


class OpenPIClientPolicy:
    """``VLAPolicy`` implementation delegating to an OpenPI policy server.

    Connects once at construction and reuses the connection for the whole
    run — the server holds the loaded model. Failures are raised to the
    caller, who classifies them (the evaluator's ``SYSTEM_INVALID``); this
    class never retries on its own.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        api_key: str | None = None,
        startup_timeout_s: float,
        infer_timeout_s: float,
    ) -> None:
        if startup_timeout_s <= 0 or infer_timeout_s <= 0:
            raise ValueError("startup_timeout_s and infer_timeout_s must be positive")
        # openpi_client stays an optional, example-only dependency; importing
        # it lazily keeps module import working without it installed.
        from openpi_client import websocket_client_policy

        self._infer_timeout_s = infer_timeout_s
        self._closed = False
        self._client = None

        # startup_timeout_s is the whole startup bound: it covers every TCP
        # attempt and the metadata handshake together, so each attempt gets
        # only the budget still on the clock, never a fixed slice.
        not_ready = (
            f"OpenPI policy server at {host}:{port} was not ready within {startup_timeout_s}s"
        )
        deadline = time.monotonic() + startup_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(not_ready) from None
            try:
                with socket.create_connection((host, port), timeout=min(5.0, remaining)):
                    pass
                break
            except OSError:
                # The deadline is re-checked before the next attempt, so an
                # exhausted budget never starts a new connection.
                time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))

        # The server is up, so the official constructor's own wait loop ends
        # immediately; the handshake gets exactly the budget still remaining.
        def construct() -> Any:
            return websocket_client_policy.WebsocketClientPolicy(
                host=host, port=port, api_key=api_key
            )

        handshake_budget = deadline - time.monotonic()
        if handshake_budget <= 0:
            raise TimeoutError(not_ready) from None
        self._client = _call_with_deadline(
            construct,
            handshake_budget,
            "OpenPI policy server handshake",
        )

    @property
    def provenance(self) -> dict[str, Any]:
        """Identity of what actually serves this policy.

        Combines the server-reported metadata (config/checkpoint, sent by the
        official server on connect) with the endpoint and client class.
        """
        client = self._open_client()
        return {
            "server_metadata": dict(client.get_server_metadata()),
            "endpoint": client._uri,  # noqa: SLF001 — no public accessor at this pin
            "client": "openpi_client.websocket_client_policy.WebsocketClientPolicy",
        }

    def infer(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Delegate one inference to the server, bounded, without retry."""
        client = self._open_client()
        try:
            return _call_with_deadline(
                # Snapshot before crossing to the worker thread, so a caller
                # mutating the mapping mid-call cannot change what is packed.
                lambda: client.infer(dict(inputs)),
                self._infer_timeout_s,
                "OpenPI inference",
            )
        except TimeoutError:
            # The abandoned call may have left a half-read response on the
            # socket, so the connection cannot be trusted again.
            self.close()
            raise

    def close(self) -> None:
        """Close the underlying connection. Idempotent.

        The pinned ``WebsocketClientPolicy`` has no ``close()``; the socket
        it holds is the only cleanup handle. Replace this when a newer pin
        exposes a public one.
        """
        if self._closed:
            return
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            connection = getattr(client, "_ws", None)  # noqa: SLF001 — see docstring
            if connection is not None:
                connection.close()

    def _open_client(self) -> Any:
        if self._closed or self._client is None:
            raise RuntimeError("OpenPIClientPolicy is closed")
        return self._client
