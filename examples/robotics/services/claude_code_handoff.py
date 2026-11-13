#!/usr/bin/env python3
"""Run Claude Code on one machine against an episode on another.

Use this when the Claude Code login must stay on an operator machine while
Apollo, the simulator and the policy run on a GPU host. Every per-step
observation then stays on the GPU host; only the planner's tool calls cross.

On the GPU host, set the session's ``cli`` to this file::

    runtimes.robot_agent.options.session.cli=/path/to/claude_code_handoff.py

Apollo then runs it in place of ``claude``. It writes the request (arguments and
the stdin prompt) to ``<workspace>/.claude-handoff/request.json`` and replays
the stream-json output that appears next to it, so Apollo parses, records and
times out the run exactly as it would a local CLI. It also serves a loopback
proxy that reads each tool request in full before passing it to the episode's
tool socket, which allows a peer only one second to send it.

On the operator machine, attach to the GPU host's workspace root::

    claude_code_handoff.py attach GPU_HOST WORKSPACE_ROOT --model MODEL [--once]

The operator machine opens every connection: ``ssh`` reads the request, one
``ssh -L`` forward reaches the relay's loopback proxy, and the output
is appended back over ``ssh``. The GPU host never runs, configures or reaches
Claude Code. Its request is data: the local command line is rebuilt from a
fixed allowlist that requires no built-in tools, no operator settings, strict
MCP, ``dontAsk`` and approvals limited to Apollo's own tools, so Claude Code
can only call the remote Environment's tools.

Standard library only. The relay side runs on Python 3.8+, ``attach`` on 3.10+
with Apollo installed, because Claude Code starts Apollo's MCP bridge locally.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HANDOFF_DIR = ".claude-handoff"
BRIDGE_MODULE = "alphaapollo.reasoning.agents.external.bridge.mcp_server"
BRIDGE_SERVER = "alphaapollo"
POLL_S = 0.5
_SSH = (
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ForwardX11=no",
)
# Data connections also ignore any forward the operator's ssh_config declares.
_SSH_DATA = (*_SSH, "-o", "ClearAllForwardings=yes")
_STDERR_TAIL = 4096
_PROXY_READ_TIMEOUT_S = 60.0
_MAX_REQUEST_BYTES = 8 * 1024 * 1024
# Init fields Apollo records; the rest (local cwd, skills, plugins) stays here.
_INIT_FIELDS = (
    "type",
    "subtype",
    "session_id",
    "model",
    "permissionMode",
    "claude_code_version",
    "tools",
    "mcp_servers",
)

# Flags the local command may carry, and the values each one accepts.
_ANY = None
_VALUE_FLAGS = {
    "--output-format": {"stream-json"},
    "--input-format": {"stream-json"},
    "--model": _ANY,
    "--effort": {"low", "medium", "high", "xhigh", "max"},
    "--system-prompt": _ANY,
    "--permission-mode": {"dontAsk"},
    "--max-budget-usd": _ANY,
    "--mcp-config": _ANY,
    "--setting-sources": {""},
    "--allowedTools": _ANY,
    "--tools": {""},
}
_BARE_FLAGS = {"-p", "--verbose", "--no-session-persistence", "--strict-mcp-config"}
_REQUIRED = {
    "-p",
    "--strict-mcp-config",
    "--setting-sources",
    "--permission-mode",
    "--mcp-config",
    "--tools",
}
_BRIDGE_VALUE_FLAGS = {"--tools", "--tool-result-feedback", "--environment-socket"}
_APOLLO_TOOL = re.compile(r"mcp__" + BRIDGE_SERVER + r"__[A-Za-z0-9_-]+\Z")


# --- GPU host: stand in for the claude CLI -----------------------------------


def relay(argv: list[str]) -> int:
    """Publish one request in the working directory and replay its output."""

    handoff = Path.cwd() / HANDOFF_DIR
    handoff.mkdir(exist_ok=False)
    # A POSIX locale must not change how the prompt is decoded.
    prompt = sys.stdin.buffer.read().decode("utf-8")
    proxy = _serve_proxy(Path.cwd() / _environment_socket(argv))
    request = {
        "argv": argv,
        "stdin": prompt,
        "pid": os.getpid(),
        "proxy_port": proxy.getsockname()[1],
    }
    partial = handoff / "request.json.partial"
    partial.write_text(json.dumps(request), encoding="utf-8")
    partial.rename(handoff / "request.json")
    output = handoff / "stdout.jsonl"
    finished = handoff / "exit.json"
    offset = 0
    while True:
        done = finished.exists()  # Checked first: the output is complete by then.
        if output.exists():
            with output.open("rb") as stream:
                stream.seek(offset)
                chunk = stream.read()
            offset += len(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
        if done:
            result = json.loads(finished.read_text(encoding="utf-8"))
            sys.stderr.write(result.get("stderr_tail", ""))
            return int(result["returncode"])
        time.sleep(POLL_S)


def _environment_socket(argv: list[str]) -> str:
    """Return the Environment endpoint file the request's bridge would use."""

    servers = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]
    bridge_args = servers[BRIDGE_SERVER]["args"]
    return bridge_args[bridge_args.index("--environment-socket") + 1]


def _serve_proxy(endpoint_file: Path) -> socket.socket:
    """Relay whole bridge requests to the Environment socket on this host.

    The Environment socket gives a peer one second to send its request after
    accepting it. Through a forwarded connection that request trails the accept
    by a cross-region round trip, so it is read in full here first.
    """

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen()

    def forward(client: socket.socket) -> None:
        with client:
            client.settimeout(_PROXY_READ_TIMEOUT_S)
            request = bytearray()
            while b"\n" not in request and len(request) <= _MAX_REQUEST_BYTES:
                chunk = client.recv(65536)
                if not chunk:
                    return
                request.extend(chunk)
            endpoint = json.loads(endpoint_file.read_text(encoding="utf-8"))
            with socket.create_connection((endpoint["host"], endpoint["port"])) as upstream:
                upstream.sendall(bytes(request))
                client.settimeout(None)
                while True:
                    chunk = upstream.recv(65536)
                    if not chunk:
                        return
                    client.sendall(chunk)

    def accept() -> None:
        while True:
            client, _ = server.accept()
            threading.Thread(target=_quietly, args=(forward, client), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return server


def _quietly(function, *args) -> None:
    """A failed proxy connection fails that tool call, not the relay."""

    try:
        function(*args)
    except (OSError, ValueError):
        pass


# --- operator machine: run Claude Code for a waiting request -----------------


def local_argv(remote_argv: list[str], *, cli: str, endpoint: str) -> list[str]:
    """Rebuild the request as a local command, refusing anything outside policy."""

    argv = [cli]
    seen = set()
    index = 0
    while index < len(remote_argv):
        flag = remote_argv[index]
        if flag in _BARE_FLAGS:
            argv.append(flag)
        elif flag in _VALUE_FLAGS:
            if index + 1 >= len(remote_argv):
                raise ValueError(f"{flag} has no value")
            index += 1
            value = remote_argv[index]
            allowed = _VALUE_FLAGS[flag]
            if allowed is _ANY and value.startswith("-"):
                raise ValueError(f"{flag} value {value!r} looks like an option")
            if allowed is not _ANY and value not in allowed:
                raise ValueError(f"{flag} {value!r} is outside the handoff policy")
            if flag == "--mcp-config":
                value = _local_mcp_config(value, endpoint=endpoint)
            elif flag == "--allowedTools" and not all(
                _APOLLO_TOOL.match(name) for name in value.split(",")
            ):
                raise ValueError("--allowedTools may approve only Apollo bridge tools")
            argv.extend((flag, value))
        else:
            raise ValueError(f"{flag!r} is outside the handoff policy")
        if flag in seen:
            raise ValueError(f"{flag} is repeated")
        seen.add(flag)
        index += 1
    missing = _REQUIRED - seen
    if missing:
        raise ValueError(f"request lacks required isolation flags: {sorted(missing)}")
    if argv[-2] != "--tools":
        raise ValueError("--tools must be the last option")
    return argv


def _local_mcp_config(value: str, *, endpoint: str) -> str:
    """Point the Apollo bridge at the local forward with this machine's Python."""

    servers = json.loads(value).get("mcpServers")
    if not isinstance(servers, dict) or set(servers) != {BRIDGE_SERVER}:
        raise ValueError(f"--mcp-config must declare only the {BRIDGE_SERVER!r} server")
    args = servers[BRIDGE_SERVER].get("args")
    if not isinstance(args, list) or args[:2] != ["-m", BRIDGE_MODULE] or len(args) % 2:
        raise ValueError("--mcp-config must run the Apollo bridge module")
    options = dict(zip(args[2::2], args[3::2], strict=True))
    if set(options) - _BRIDGE_VALUE_FLAGS or "--environment-socket" not in options:
        raise ValueError("the Apollo bridge must use only an Environment socket")
    options["--environment-socket"] = endpoint
    local = ["-m", BRIDGE_MODULE]
    for flag, flag_value in options.items():
        local.extend((flag, str(flag_value)))
    return json.dumps(
        {"mcpServers": {BRIDGE_SERVER: {"command": sys.executable, "args": local}}},
        sort_keys=True,
    )


def _ssh(host: str, command: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([*_SSH_DATA, host, command], **kwargs)


def _remote_read(host: str, path: str) -> str:
    result = _ssh(
        host, f"cat {shlex.quote(path)}", stdin=subprocess.DEVNULL, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"cannot read {host}:{path}: {result.stderr.strip()}")
    return result.stdout


def _remote_write(host: str, path: str, text: str) -> None:
    target = shlex.quote(path)
    command = f"cat > {target}.partial && mv {target}.partial {target}"
    _ssh(host, command, input=text, text=True, check=True)


def claim_next(host: str, root: str) -> str | None:
    """Atomically claim one waiting request and return its handoff directory."""

    script = (
        f"for r in $(find {shlex.quote(root)} -path '*/{HANDOFF_DIR}/request.json' 2>/dev/null); "
        'do d=$(dirname "$r"); mkdir "$d/claimed" 2>/dev/null && { echo "$d"; break; }; done'
    )
    found = _ssh(host, script, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return found.stdout.strip() or None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _clean_environment() -> dict[str, str]:
    """Drop a parent Claude Code session's variables, keeping how this one logs in."""

    keep = {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"}
    return {
        name: value
        for name, value in os.environ.items()
        if name in keep or not name.startswith("CLAUDE")
    }


def serve(host: str, handoff: str, *, cli: str, model: str, log_dir: Path) -> int:
    """Run Claude Code for one claimed request and hand its result back."""

    request = json.loads(_remote_read(host, f"{handoff}/request.json"))
    remote_argv = [str(item) for item in request["argv"]]
    pid = int(request["pid"])
    if pid <= 0:
        raise ValueError("request names no relay process")
    if "--model" not in remote_argv or remote_argv[remote_argv.index("--model") + 1] != model:
        raise ValueError(f"request does not use the operator's model {model!r}")
    work = Path(tempfile.mkdtemp(prefix="claude-handoff-", dir=log_dir))
    local_endpoint = work / "endpoint.json"
    argv = local_argv(remote_argv, cli=cli, endpoint=str(local_endpoint))
    # A relative endpoint is relative to the workspace, the relay's directory.
    remote_endpoint = posixpath.join(posixpath.dirname(handoff), _environment_socket(remote_argv))
    endpoint = json.loads(_remote_read(host, remote_endpoint))
    proxy_port = request.get("proxy_port")
    if isinstance(proxy_port, bool) or not isinstance(proxy_port, int) or proxy_port <= 0:
        raise ValueError("request names no relay proxy port")

    control = work / "ssh.ctl"
    port = _free_port()
    descriptor = os.open(local_endpoint, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({"host": "127.0.0.1", "port": port, "token": endpoint["token"]}, stream)
    forward = f"127.0.0.1:{port}:127.0.0.1:{proxy_port}"
    try:
        # -f returns only once the forward is listening, because of ExitOnForwardFailure.
        subprocess.run(
            [*_SSH, "-o", "ExitOnForwardFailure=yes", "-M", "-S", str(control), "-f", "-N"]
            + ["-L", forward, host],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        print(f"claude_code_handoff: serving {host}:{handoff} via {forward}", flush=True)
        return _run_claude(host, handoff, request["stdin"], pid, argv, work=work)
    finally:
        if control.exists():
            exit_master = [*_SSH, "-S", str(control), "-O", "exit", host]
            subprocess.run(exit_master, stdin=subprocess.DEVNULL, capture_output=True)
        local_endpoint.unlink()  # The episode token is not kept with the transcripts.


def _run_claude(
    host: str, handoff: str, prompt: str, pid: int, argv: list[str], *, work: Path
) -> int:
    stdout_path = work / "stdout.jsonl"
    stderr_path = work / "stderr.txt"
    upload = subprocess.Popen(
        [*_SSH_DATA, host, f"cat >> {shlex.quote(handoff + '/stdout.jsonl')}"],
        stdin=subprocess.PIPE,
    )
    stop = threading.Event()
    with stderr_path.open("wb") as stderr:
        claude = subprocess.Popen(
            argv,
            cwd=work,
            env=_clean_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            watcher = threading.Thread(
                target=_stop_when_abandoned, args=(host, pid, claude, stop), daemon=True
            )
            watcher.start()
            assert claude.stdin is not None and claude.stdout is not None and upload.stdin
            claude.stdin.write(prompt.encode("utf-8"))
            claude.stdin.close()
            with stdout_path.open("wb") as transcript:
                for line in claude.stdout:
                    transcript.write(line)
                    transcript.flush()
                    upload.stdin.write(_shareable(line))
                    upload.stdin.flush()
            returncode = claude.wait()
        finally:
            stop.set()
            _stop(claude)
            upload.stdin.close()
    if upload.wait() != 0:
        raise RuntimeError("uploading the Claude Code output failed")
    tail = stderr_path.read_bytes()[-_STDERR_TAIL:].decode("utf-8", errors="replace")
    _remote_write(
        host,
        f"{handoff}/exit.json",
        json.dumps({"returncode": returncode, "stderr_tail": tail}),
    )
    return returncode


def _shareable(line: bytes) -> bytes:
    """Keep only what Apollo records from the init event, not local paths or setup."""

    try:
        record = json.loads(line)
    except ValueError:
        return line
    if not (isinstance(record, dict) and record.get("type") == "system"):
        return line
    if record.get("subtype") != "init":
        return line
    kept = {key: record[key] for key in _INIT_FIELDS if key in record}
    return (json.dumps(kept) + "\n").encode("utf-8")


def _stop(process: subprocess.Popen) -> None:
    """Stop Claude Code and anything it started; a no-op once it has exited."""

    for sig, wait_s in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            continue


def _stop_when_abandoned(host: str, pid: int, claude: subprocess.Popen, stop: threading.Event):
    """Stop Claude Code once the relay that is waiting for it is gone."""

    while not stop.wait(10):
        alive = _ssh(host, f"kill -0 {pid}", stdin=subprocess.DEVNULL, capture_output=True)
        if alive.returncode == 255:
            continue  # The connection failed; that says nothing about the relay.
        if alive.returncode != 0:
            _stop(claude)
            return


def attach(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="claude_code_handoff.py attach")
    parser.add_argument("host", help="ssh destination of the GPU host")
    parser.add_argument("root", help="workspace root on the GPU host")
    parser.add_argument("--model", required=True, help="the only model a request may use")
    parser.add_argument("--cli", default="claude", help="local Claude Code executable")
    parser.add_argument("--log-dir", type=Path, default=Path.cwd(), help="local transcripts")
    parser.add_argument("--once", action="store_true", help="exit after one request")
    parser.add_argument("--poll-s", type=float, default=5.0)
    options = parser.parse_args(arguments)
    options.log_dir.mkdir(parents=True, exist_ok=True)
    if threading.current_thread() is threading.main_thread():
        # Unwind through the cleanup above instead of leaving Claude Code running.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))
    while True:
        handoff = claim_next(options.host, options.root)
        if handoff is None:
            time.sleep(options.poll_s)
            continue
        try:
            returncode = serve(
                options.host,
                handoff,
                cli=options.cli,
                model=options.model,
                log_dir=options.log_dir,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the waiting episode
            # Fail the waiting episode now rather than at its wall deadline.
            returncode = 2
            message = f"claude_code_handoff: {type(exc).__name__}: {exc}\n"
            sys.stderr.write(message)
            failure = {"returncode": returncode, "stderr_tail": message}
            try:
                _remote_write(options.host, f"{handoff}/exit.json", json.dumps(failure))
            except (OSError, subprocess.CalledProcessError) as write_error:
                sys.stderr.write(f"claude_code_handoff: cannot report failure: {write_error}\n")
        print(f"claude_code_handoff: {handoff} exited {returncode}", flush=True)
        if options.once:
            return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["attach"]:
        return attach(argv[1:])
    return relay(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
