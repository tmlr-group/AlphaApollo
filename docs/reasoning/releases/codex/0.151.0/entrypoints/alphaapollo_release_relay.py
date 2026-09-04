#!/usr/bin/env python3
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone entry point for the reviewed AlphaApollo Codex relays."""

from __future__ import annotations

import argparse
import contextlib
import os
import select
import signal
import socket
import sys
import threading
from collections.abc import Sequence

from alphaapollo.reasoning.runtime.external.agents._codex.relay import (
    StrictResponsesRelay,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_server import (
    serve_stdio_task_socket,
)
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    ResponsesModelProxyLimits,
)

_READY_BYTE = b"R"
_LOOPBACK = "127.0.0.1"


class _ResponsesConnections:
    """Own the listener and active connection across signal/main threads."""

    def __init__(self, listener: socket.socket) -> None:
        self.stop = threading.Event()
        self._listener = listener
        self._active_lock = threading.Lock()
        self._active: socket.socket | None = None

    def activate(self, connection: socket.socket) -> bool:
        """Publish one accepted connection and close the pre-publication race."""

        with self._active_lock:
            self._active = connection
            stopping = self.stop.is_set()
        if stopping:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        return not stopping

    def deactivate(self, connection: socket.socket) -> None:
        with self._active_lock:
            if self._active is connection:
                self._active = None

    def request_stop(self) -> None:
        self.stop.set()
        with contextlib.suppress(OSError):
            self._listener.close()
        with self._active_lock:
            connection = self._active
        if connection is not None:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _listen_address(value: str) -> tuple[str, int]:
    host, separator, port_text = value.rpartition(":")
    if separator != ":" or host != _LOOPBACK:
        raise argparse.ArgumentTypeError("listener must be 127.0.0.1:PORT")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("listener port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("listener port is out of range")
    return host, port


def _close_fd(fd: int) -> None:
    with contextlib.suppress(OSError):
        os.close(fd)


def _write_ready(fd: int) -> None:
    try:
        written = os.write(fd, _READY_BYTE)
        if written != len(_READY_BYTE):
            raise OSError("short readiness write")
    finally:
        _close_fd(fd)


def _run_mcp(args: argparse.Namespace) -> int:
    serve_stdio_task_socket(args.descriptor, episode_id=args.episode_id)
    return 0


def _run_responses(args: argparse.Namespace) -> int:
    host, port = args.listen
    limits = ResponsesModelProxyLimits(
        max_request_body_bytes=args.max_request_bytes,
        request_timeout_s=args.timeout_ms / 1000.0,
    )
    relay = StrictResponsesRelay(
        descriptor_path=args.descriptor,
        episode_id=args.episode_id,
        limits=limits,
    )
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    connections = _ResponsesConnections(listener)
    signal_read, signal_write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
    signal_watcher_errors: list[BaseException] = []

    def wake_signal_watcher() -> None:
        with contextlib.suppress(OSError):
            os.write(signal_write, b"S")

    def request_stop(_signum: int, _frame: object) -> None:
        # A Python signal handler may interrupt itself. Keep it to one
        # non-blocking pipe write; the watcher owns locks, Events, and sockets.
        wake_signal_watcher()

    def watch_signals() -> None:
        try:
            while not connections.stop.is_set():
                readable, _, _ = select.select([signal_read], [], [], 0.25)
                if not readable:
                    continue
                with contextlib.suppress(OSError):
                    os.read(signal_read, 4096)
                connections.request_stop()
                return
        except BaseException as exc:  # noqa: BLE001 - surfaced by the main thread
            signal_watcher_errors.append(exc)
            connections.request_stop()

    previous_handlers: dict[int, object] = {}
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous_handlers[signum] = signal.signal(signum, request_stop)
    signal_watcher = threading.Thread(
        target=watch_signals,
        name="alphaapollo-release-relay-signals",
        daemon=True,
    )
    signal_watcher.start()
    try:
        listener.bind((host, port))
        listener.listen(limits.max_connections)
        listener.settimeout(0.25)
        _write_ready(args.ready_fd)
        args.ready_fd = -1
        accepted = 0
        while not connections.stop.is_set():
            try:
                connection, _peer = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if connections.stop.is_set():
                    break
                raise
            accepted += 1
            if accepted > limits.max_requests:
                connection.close()
                raise RuntimeError("Responses relay request budget exhausted")
            if not connections.activate(connection):
                connection.close()
                break
            try:
                with connection:
                    relay.handle_connection(connection)
            finally:
                connections.deactivate(connection)
        return 0
    finally:
        if args.ready_fd >= 0:
            _close_fd(args.ready_fd)
        connections.request_stop()
        wake_signal_watcher()
        signal_watcher.join(timeout=limits.cleanup_timeout_s)
        try:
            if signal_watcher.is_alive():
                raise RuntimeError("Responses relay signal watcher did not stop")
            if signal_watcher_errors:
                raise RuntimeError("Responses relay signal watcher failed") from (
                    signal_watcher_errors[0]
                )
        finally:
            with contextlib.suppress(OSError):
                listener.close()
            _close_fd(signal_read)
            _close_fd(signal_write)
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def _add_mcp_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--descriptor", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.set_defaults(run=_run_mcp)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alphaapollo-mcp-relay")
    subparsers = parser.add_subparsers(dest="mode")
    mcp = subparsers.add_parser("mcp-stdio")
    _add_mcp_arguments(mcp)
    responses = subparsers.add_parser("responses")
    responses.add_argument("--descriptor", required=True)
    responses.add_argument("--episode-id", required=True)
    responses.add_argument("--listen", required=True, type=_listen_address)
    responses.add_argument("--max-request-bytes", required=True, type=_positive_int)
    responses.add_argument("--timeout-ms", required=True, type=_positive_int)
    responses.add_argument("--ready-fd", required=True, type=int)
    responses.set_defaults(run=_run_responses)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(raw)
    if not hasattr(args, "run"):
        parser.error("a relay mode is required")
    if getattr(args, "ready_fd", 0) < 0:
        parser.error("--ready-fd must be an open non-negative descriptor")
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
