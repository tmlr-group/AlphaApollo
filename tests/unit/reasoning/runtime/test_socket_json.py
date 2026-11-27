"""Both loopback transports enforce the same bounded JSON-line wire contract."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.agents.external.bridge import (
    _action_socket,
    _socket_json,
    environment_socket,
)

SENDERS = [_action_socket._send_json, environment_socket._send_json, _socket_json.send_json]


class _Connection:
    def __init__(self) -> None:
        self.messages: list[bytes] = []

    def sendall(self, value: bytes | bytearray) -> None:
        self.messages.append(bytes(value))


@pytest.mark.parametrize("send", SENDERS)
def test_oversized_response_stops_encoding_before_traversing_the_remaining_values(
    send, monkeypatch
):
    class CountedList(list):
        visited = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visited += 1
                yield item

    values = CountedList(["x" * 80 for _ in range(20)])
    connection = _Connection()
    monkeypatch.setattr(_socket_json, "MAX_MESSAGE_BYTES", 128)

    with pytest.raises(ValueError, match="message exceeds the size limit"):
        send(connection, {"chunks": values})

    assert values.visited < len(values)
    assert connection.messages == []


@pytest.mark.parametrize("send", SENDERS)
@pytest.mark.parametrize("below_limit", [False, True])
def test_wire_limit_includes_the_newline_and_preserves_unicode_bytes(
    send, below_limit, monkeypatch
):
    expected = b'{"text":"\\u4f60\\u597d"}\n'
    connection = _Connection()
    monkeypatch.setattr(_socket_json, "MAX_MESSAGE_BYTES", len(expected) - int(below_limit))

    if below_limit:
        with pytest.raises(ValueError, match="message exceeds the size limit"):
            send(connection, {"text": "你好"})
        assert connection.messages == []
    else:
        send(connection, {"text": "你好"})
        assert connection.messages == [expected]
