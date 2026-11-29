# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bounded JSON-line framing for Apollo's authenticated loopback bridges."""

from __future__ import annotations

import json
import socket
from typing import Any

MAX_MESSAGE_BYTES = 8 * 1024 * 1024


class MessageTooLargeError(ValueError):
    """One framed bridge message exceeded the bounded wire contract."""


def send_json(connection: socket.socket, value: Any) -> None:
    payload = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("utf-8")
        if len(payload) + len(encoded) + 1 > MAX_MESSAGE_BYTES:
            raise MessageTooLargeError("Environment bridge message exceeds the size limit")
        payload.extend(encoded)
    payload.append(ord("\n"))
    connection.sendall(payload)


def receive_json(connection: socket.socket) -> dict[str, Any]:
    payload = bytearray()
    while b"\n" not in payload:
        chunk = connection.recv(min(65536, MAX_MESSAGE_BYTES + 1 - len(payload)))
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > MAX_MESSAGE_BYTES:
            raise ValueError("Environment bridge message exceeds the size limit")
    line, separator, trailing = bytes(payload).partition(b"\n")
    if not separator or trailing:
        raise ValueError("Environment bridge requires exactly one JSON line")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("Environment bridge message must be a JSON object")
    return value
