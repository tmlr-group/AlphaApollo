"""Real stdio protocol and SIGTERM behavior without a provider or sandbox."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
from collections.abc import Iterator

import anyio
import pytest

MODULE = "alphaapollo.reasoning.runtime.external.bridge.mcp_server"
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "lifecycle-test", "version": "1"},
    },
}


@pytest.fixture
def mcp_process() -> Iterator[subprocess.Popen[bytes]]:
    process = subprocess.Popen(
        [sys.executable, "-m", MODULE, "--tools", "python_execute"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        yield process
    finally:
        assert process.stdin is not None
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        for stream in (process.stdout, process.stderr):
            assert stream is not None
            stream.close()


def _read_response(process: subprocess.Popen[bytes]) -> dict:
    assert process.stdout is not None
    assert select.select([process.stdout], [], [], 10)[0], "MCP response deadline exceeded"
    return json.loads(process.stdout.readline())


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM and pipe readiness are POSIX contracts")
@pytest.mark.parametrize("partial_input", [b"", b'{"jsonrpc":"2.0","unfinished":"\xe4'])
def test_sigterm_exits_while_client_keeps_stdin_open(mcp_process, partial_input: bytes) -> None:
    process = mcp_process
    process.stdin.write(json.dumps(INITIALIZE).encode() + b"\n")
    process.stdin.flush()
    assert _read_response(process)["id"] == 1
    if partial_input:
        process.stdin.write(partial_input)
        process.stdin.flush()
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=3) == 128 + signal.SIGTERM
    assert not process.stdin.closed, "exiting must not depend on the client sending EOF"


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM and pipe readiness are POSIX contracts")
@pytest.mark.parametrize("attempt", range(20))
def test_sigterm_during_partial_utf8_reader_is_reliably_cancellable(
    mcp_process, attempt: int
) -> None:
    del attempt
    process = mcp_process
    assert process.stdin is not None
    process.stdin.write(json.dumps(INITIALIZE).encode() + b"\n")
    process.stdin.flush()
    assert _read_response(process)["id"] == 1
    process.stdin.write(b'{"jsonrpc":"2.0","unfinished":"\xe4')
    process.stdin.flush()
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=3) == 128 + signal.SIGTERM
    assert not process.stdin.closed


@pytest.mark.skipif(os.name != "posix", reason="pipe readiness is a POSIX contract")
def test_stdio_preserves_split_utf8_and_normal_eof(mcp_process) -> None:
    process = mcp_process
    request = json.loads(json.dumps(INITIALIZE))
    request["params"]["clientInfo"]["name"] = "清理检查"
    payload = json.dumps(request, ensure_ascii=False).encode() + b"\n"
    split = payload.index("清".encode()) + 1
    process.stdin.write(payload[:split])
    process.stdin.flush()
    process.stdin.write(payload[split:])
    process.stdin.flush()
    assert _read_response(process)["id"] == 1
    process.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
    process.stdin.write(b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n')
    process.stdin.flush()
    response = _read_response(process)
    assert response["id"] == 2
    assert [tool["name"] for tool in response["result"]["tools"]] == ["python_execute"]
    process.stdin.close()
    assert process.wait(timeout=3) == 0


@pytest.mark.skipif(os.name != "posix", reason="pipe readiness is a POSIX contract")
def test_pipe_lines_preserve_split_utf8_and_unterminated_final_line() -> None:
    from alphaapollo.reasoning.runtime.external.bridge.mcp_server import _pipe_lines

    read_fd, write_fd = os.pipe()

    async def read_lines() -> list[str]:
        first_read = anyio.Event()
        encoded = "清理".encode()

        async def write_lines() -> None:
            os.write(write_fd, b"first\n" + encoded[:1])
            await first_read.wait()
            os.write(write_fd, encoded[1:] + b"\nlast")
            os.close(write_fd)

        lines = []
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(write_lines)
            async for line in _pipe_lines(read_fd):
                lines.append(line)
                first_read.set()
        return lines

    try:
        assert anyio.run(read_lines) == ["first\n", "清理\n", "last"]
        os.fstat(read_fd)  # The iterator borrows the caller's descriptor.
    finally:
        os.close(read_fd)
