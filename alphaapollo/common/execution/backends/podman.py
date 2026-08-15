# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"Rootless Podman command runner and execution backend."

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.backends.base import (
    PYTHON_DEFAULT,
    CancellationToken,
    OutputChunk,
    OutputSink,
    SandboxProfile,
)
from alphaapollo.common.execution.tools.builtins.shell import (
    OutputAccumulator,
    TruncationResult,
    format_truncated_output,
)
from alphaapollo.common.execution.tools.schemas import CostProgressRecord, ToolCallRecord
from alphaapollo.common.execution.workspace import ArtifactStore

logger = logging.getLogger(__name__)

PODMAN = "podman"
WORKSPACE = "/workspace"
MAX_OUTPUT_BYTES = 1024 * 1024
_TRUNCATION_NOTICE = "\n[output truncated after 1048576 bytes]"
#: Wall-clock budget for draining remaining output after a command exits. A
#: command that spawns a background writer keeps the output flowing, so the
#: drain must be bounded or the episode hangs forever on ``output_reader.join()``
#: (streaming) or ``while poll_once(): pass`` (podman exec).
_OUTPUT_DRAIN_TIMEOUT = 10.0


class PodmanCliError(Exception):
    """Raised on a malformed podman_cli invocation (fail-loud)."""


@dataclass(frozen=True)
class PodmanResult:
    """The captured result of one ``podman`` invocation."""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    cancelled: bool = False
    stdout_truncation: TruncationResult | None = None
    stderr_truncation: TruncationResult | None = None
    stdout_capture_path: Path | None = None
    stderr_capture_path: Path | None = None


#: A runner executes a podman argv and returns a PodmanResult. Production uses
#: ``default_runner`` (real subprocess); tests inject a fake to assert argv/behaviour.
Runner = Callable[[Sequence[str]], PodmanResult]


def _read_capped(handle: object) -> str:
    """Read a subprocess output file with a bounded memory footprint."""
    # ``TemporaryFile`` exposes seek/read, but keeping this helper duck-typed
    # makes it straightforward to use with file-like test doubles.
    handle.seek(0)  # type: ignore[attr-defined]
    raw = handle.read(MAX_OUTPUT_BYTES + 1)  # type: ignore[attr-defined]
    if len(raw) > MAX_OUTPUT_BYTES:
        return raw[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace") + _TRUNCATION_NOTICE
    return raw.decode("utf-8", errors="replace")


def default_runner(argv: Sequence[str], *, timeout_seconds: float | None = None) -> PodmanResult:
    """Run ``argv`` via subprocess (never shell) and capture stdout/stderr/exit_code.

    Never raises on a non-zero exit — the caller inspects ``exit_code``. Output is
    spooled to temporary files and capped when read back, so a noisy tool cannot
    exhaust the host process memory. Only a genuinely missing ``podman`` binary
    raises (a configuration error, fail-loud).
    """
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise PodmanCliError("timeout_seconds must be positive when provided")
    try:
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            try:
                completed = subprocess.run(  # noqa: S603 — fixed argv, no shell, injection-safe
                    list(argv),
                    stdout=stdout_file,
                    stderr=stderr_file,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return PodmanResult(
                    stdout=_read_capped(stdout_file),
                    stderr=_read_capped(stderr_file)
                    + f"\ncommand timed out after {timeout_seconds}s",
                    exit_code=124,
                    timed_out=True,
                )
            return PodmanResult(
                stdout=_read_capped(stdout_file),
                stderr=_read_capped(stderr_file),
                exit_code=completed.returncode,
            )
    except FileNotFoundError as exc:
        raise PodmanCliError(
            f"podman binary not found while running {list(argv)!r}; is Podman installed?"
        ) from exc
    except OSError as exc:
        return PodmanResult(
            stdout="",
            stderr=f"podman invocation failed: {exc}",
            exit_code=-1,
        )


def _safe_emit(
    sink: OutputSink | None,
    stream: str,
    text: str,
) -> None:
    if sink is None or not text:
        return
    try:
        sink(OutputChunk(stream=stream, text=text))  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - an observer cannot break execution
        logger.warning("output sink failed with %s", type(exc).__name__)


def streaming_runner(
    argv: Sequence[str],
    *,
    timeout_seconds: float | None = None,
    on_output: OutputSink | None = None,
    cancellation: CancellationToken | None = None,
) -> PodmanResult:
    """Run an ordinary argv with live output and cooperative cancellation.

    This generic helper is useful for tests and non-Podman subprocesses. Production
    ``podman exec`` uses :func:`_streaming_podman_exec`, whose container-side spool
    avoids a rootless Podman relay bug for large output. Both paths expose the same
    Pi-like chunks, bounded tail, and complete capture contract.
    """
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise PodmanCliError("timeout_seconds must be positive when provided")
    stdout = OutputAccumulator(temp_file_prefix="apollo-podman-stdout-")
    stderr = OutputAccumulator(temp_file_prefix="apollo-podman-stderr-")
    process: subprocess.Popen[bytes] | None = None
    output_reader: threading.Thread | None = None
    output_done = threading.Event()
    started_at = time.monotonic()
    timed_out = False
    cancelled = False
    reader_errors: list[BaseException] = []
    stdout_source = tempfile.NamedTemporaryFile(
        prefix="apollo-podman-source-stdout-",
        delete=False,
    )
    stderr_source = tempfile.NamedTemporaryFile(
        prefix="apollo-podman-source-stderr-",
        delete=False,
    )
    stdout_source_path = Path(stdout_source.name)
    stderr_source_path = Path(stderr_source.name)

    def follow_output_files() -> None:
        try:
            with (
                stdout_source_path.open("rb", buffering=0) as stdout_reader,
                stderr_source_path.open("rb", buffering=0) as stderr_reader,
            ):
                streams = (
                    ("stdout", stdout_reader, stdout),
                    ("stderr", stderr_reader, stderr),
                )
                drain_deadline: float | None = None
                while True:
                    made_progress = False
                    for stream_name, reader, accumulator in streams:
                        chunk = reader.read(32 * 1024)
                        if not chunk:
                            continue
                        made_progress = True
                        text = accumulator.append(chunk)
                        _safe_emit(on_output, stream_name, text)
                    # Once the process has stopped, keep looping until both files
                    # are drained. A no-progress pass then proves their EOF stable.
                    # A background child that keeps writing never reaches EOF, so
                    # also cap the post-exit drain by a wall-clock budget — without
                    # it, ``output_reader.join()`` hangs the surrounding execution.
                    if output_done.is_set():
                        if not made_progress:
                            break
                        if drain_deadline is None:
                            drain_deadline = time.monotonic() + _OUTPUT_DRAIN_TIMEOUT
                        elif time.monotonic() >= drain_deadline:
                            break
                    if not made_progress:
                        output_done.wait(0.02)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the owner thread
            reader_errors.append(exc)

    try:
        process = subprocess.Popen(  # noqa: S603 - fixed argv, never shell
            list(argv),
            stdout=stdout_source,
            stderr=stderr_source,
        )
        # Popen duplicated these descriptors for the child. Closing the parent's
        # writers lets the follower read independently and ensures clean teardown.
        stdout_source.close()
        stderr_source.close()
        output_reader = threading.Thread(
            target=follow_output_files,
            name="apollo-podman-output",
            daemon=True,
        )
        output_reader.start()

        stop_requested_at: float | None = None
        while process.poll() is None:
            if cancellation is not None and cancellation.cancelled:
                if not cancelled and not timed_out:
                    cancelled = True
                    stop_requested_at = time.monotonic()
                    process.terminate()
            elif (
                timeout_seconds is not None
                and time.monotonic() - started_at >= timeout_seconds
                and not cancelled
                and not timed_out
            ):
                timed_out = True
                stop_requested_at = time.monotonic()
                process.terminate()
            if (
                stop_requested_at is not None
                and time.monotonic() - stop_requested_at >= 0.5
                and process.returncode is None
            ):
                process.kill()
            if cancellation is not None and not cancelled:
                cancellation.wait(0.02)
            else:
                time.sleep(0.02)

        try:
            exit_code = process.wait(timeout=0.5 if (timed_out or cancelled) else None)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait()
        output_done.set()
        output_reader.join()
        if reader_errors:
            raise RuntimeError(
                f"stream reader failed with {type(reader_errors[0]).__name__}"
            ) from reader_errors[0]
        stdout_snapshot = stdout.finish()
        stderr_snapshot = stderr.finish()
        if timed_out:
            exit_code = 124
        elif cancelled:
            exit_code = 130
        return PodmanResult(
            stdout=stdout_snapshot.content,
            stderr=stderr_snapshot.content,
            exit_code=exit_code,
            timed_out=timed_out,
            cancelled=cancelled,
            stdout_truncation=(
                stdout_snapshot.truncation if stdout_snapshot.truncation.truncated else None
            ),
            stderr_truncation=(
                stderr_snapshot.truncation if stderr_snapshot.truncation.truncated else None
            ),
            stdout_capture_path=stdout_snapshot.capture_path,
            stderr_capture_path=stderr_snapshot.capture_path,
        )
    except FileNotFoundError as exc:
        stdout.discard()
        stderr.discard()
        raise PodmanCliError(
            f"podman binary not found while running {list(argv)!r}; is Podman installed?"
        ) from exc
    except OSError as exc:
        stdout.discard()
        stderr.discard()
        return PodmanResult(
            stdout="",
            stderr=f"podman invocation failed: {exc}",
            exit_code=-1,
        )
    except Exception:
        stdout.discard()
        stderr.discard()
        raise
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        stdout_source.close()
        stderr_source.close()
        output_done.set()
        if output_reader is not None and output_reader.is_alive():
            output_reader.join()
        stdout_source_path.unlink(missing_ok=True)
        stderr_source_path.unlink(missing_ok=True)


def _streaming_podman_exec(
    name: str,
    command: str,
    *,
    timeout_seconds: float | None,
    on_output: OutputSink | None,
    cancellation: CancellationToken | None,
) -> PodmanResult:
    """Stream a sandbox command through bounded reads of container-side files.

    Rootless Podman 5.x can prematurely stop relaying a large ``podman exec``
    stream when its client is managed with ``Popen``.  The command therefore writes
    to private files *inside the sandbox*, while short, bounded ``podman exec``
    reads follow those files.  User input is still a distinct argv element and is
    never interpolated into the host or wrapper shell.
    """
    invocation_id = uuid.uuid4().hex
    remote_stdout = f"/tmp/alphaapollo-{invocation_id}.stdout"
    remote_stderr = f"/tmp/alphaapollo-{invocation_id}.stderr"
    wrapper = 'bash -c "$1" >"$2" 2>"$3"; alphaapollo_code=$?; exit "$alphaapollo_code"'
    argv = [
        PODMAN,
        "exec",
        "--workdir",
        WORKSPACE,
        name,
        "bash",
        "-c",
        wrapper,
        "alphaapollo-bash",
        command,
        remote_stdout,
        remote_stderr,
    ]
    stdout = OutputAccumulator(temp_file_prefix="apollo-podman-stdout-")
    stderr = OutputAccumulator(temp_file_prefix="apollo-podman-stderr-")
    process: subprocess.Popen[bytes] | None = None
    offsets = {"stdout": 0, "stderr": 0}
    started_at = time.monotonic()
    timed_out = False
    cancelled = False

    def read_chunk(stream_name: str, remote_path: str) -> bool:
        start_byte = offsets[stream_name] + 1
        read_argv = [
            PODMAN,
            "exec",
            name,
            "bash",
            "-c",
            'test ! -f "$1" || tail -c "+$2" "$1" | head -c 32768',
            "alphaapollo-read",
            remote_path,
            str(start_byte),
        ]
        try:
            completed = subprocess.run(  # noqa: S603 - fixed argv, never shell
                read_argv,
                capture_output=True,
                timeout=2,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        data = completed.stdout
        if not data:
            return False
        offsets[stream_name] += len(data)
        accumulator = stdout if stream_name == "stdout" else stderr
        text = accumulator.append(data)
        _safe_emit(on_output, stream_name, text)
        return True

    def poll_once() -> bool:
        stdout_progress = read_chunk("stdout", remote_stdout)
        stderr_progress = read_chunk("stderr", remote_stderr)
        return stdout_progress or stderr_progress

    try:
        process = subprocess.Popen(  # noqa: S603 - fixed argv, never shell
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        stop_requested_at: float | None = None
        while process.poll() is None:
            poll_once()
            if cancellation is not None and cancellation.cancelled:
                cancelled = True
                stop_requested_at = time.monotonic()
                process.terminate()
                break
            if timeout_seconds is not None and time.monotonic() - started_at >= timeout_seconds:
                timed_out = True
                stop_requested_at = time.monotonic()
                process.terminate()
                break
            if cancellation is not None:
                cancellation.wait(0.02)
            else:
                time.sleep(0.02)

        try:
            exit_code = process.wait(timeout=0.5 if stop_requested_at is not None else None)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = process.wait()

        # A normally completed command has closed both files, so drain every
        # remaining bounded chunk. On cancellation/timeout the backend immediately
        # kills the container; do not wait on a still-running sandbox process here.
        # The drain is still bounded: a command that spawned a background writer
        # keeps the remote files growing forever, so cap the drain by a wall-clock
        # budget and stop early on cancellation, or the episode hangs here.
        if not timed_out and not cancelled:
            drain_deadline = time.monotonic() + _OUTPUT_DRAIN_TIMEOUT
            while (
                poll_once()
                and (cancellation is None or not cancellation.cancelled)
                and time.monotonic() < drain_deadline
            ):
                pass
        stdout_snapshot = stdout.finish()
        stderr_snapshot = stderr.finish()
        if timed_out:
            exit_code = 124
        elif cancelled:
            exit_code = 130
        return PodmanResult(
            stdout=stdout_snapshot.content,
            stderr=stderr_snapshot.content,
            exit_code=exit_code,
            timed_out=timed_out,
            cancelled=cancelled,
            stdout_truncation=(
                stdout_snapshot.truncation if stdout_snapshot.truncation.truncated else None
            ),
            stderr_truncation=(
                stderr_snapshot.truncation if stderr_snapshot.truncation.truncated else None
            ),
            stdout_capture_path=stdout_snapshot.capture_path,
            stderr_capture_path=stderr_snapshot.capture_path,
        )
    except FileNotFoundError as exc:
        stdout.discard()
        stderr.discard()
        raise PodmanCliError(
            f"podman binary not found while running {argv!r}; is Podman installed?"
        ) from exc
    except Exception:
        stdout.discard()
        stderr.discard()
        raise
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        # Cleanup is best-effort: cancellation/timeout may already have killed the
        # entire container, which is the stronger isolation guarantee.
        try:
            default_runner(
                [PODMAN, "exec", name, "rm", "-f", remote_stdout, remote_stderr],
                timeout_seconds=2,
            )
        except Exception as exc:  # noqa: BLE001 - teardown cannot mask execution
            logger.debug(
                "failed to clean sandbox output files for %s with %s",
                name,
                type(exc).__name__,
            )


def _build_run_argv(
    *,
    image: str,
    name: str,
    network: bool,
    memory_bytes: int | None,
    cpus: float | None,
    cpu_seconds: int | None,
    max_open_files: int | None,
    pids_limit: int | None,
) -> list[str]:
    """Build the ``podman run`` argv for a long-lived container.

    Emits ``-d`` (detached), a fixed ``--name``, ``--network none`` when
    ``network`` is False, and resource caps when provided. It NEVER emits a
    ``-v``/``--volume`` (no host mounts — the security boundary). The container's
    command is ``sleep infinity`` so it stays alive for subsequent ``podman exec``.
    """
    if not image or not image.strip():
        raise PodmanCliError("run_container requires a non-empty image")
    if not name or not name.strip():
        raise PodmanCliError("run_container requires a non-empty container name")
    argv: list[str] = [PODMAN, "run", "-d", "--name", name]
    if not network:
        argv += ["--network", "none"]
    if memory_bytes is not None:
        if memory_bytes <= 0:
            raise PodmanCliError("memory_bytes must be positive when provided")
        argv += ["--memory", f"{int(memory_bytes)}b"]
    if cpus is not None:
        if cpus <= 0:
            raise PodmanCliError("cpus must be positive when provided")
        argv += ["--cpus", str(cpus)]
    if cpu_seconds is not None:
        if cpu_seconds <= 0:
            raise PodmanCliError("cpu_seconds must be positive when provided")
        # --ulimit cpu= is RLIMIT_CPU (total CPU seconds) — the same mechanism the
        # local backend uses; it SIGKILLs a runaway command, unlike --cpus (rate).
        argv += ["--ulimit", f"cpu={int(cpu_seconds)}"]
    if max_open_files is not None:
        if max_open_files <= 0:
            raise PodmanCliError("max_open_files must be positive when provided")
        # Floor at 64: crun needs a handful of fds to create /dev/pts, so a tiny
        # nofile (e.g. 16, which SandboxProfile accepts) makes the container fail
        # to start. 64 is the profile default and the safe minimum here.
        argv += ["--ulimit", f"nofile={max(int(max_open_files), 64)}"]
    if pids_limit is not None:
        if pids_limit <= 0:
            raise PodmanCliError("pids_limit must be positive when provided")
        argv += ["--pids-limit", str(int(pids_limit))]
    # No -v / --volume: host mounts are never allowed (security boundary).  The
    # bootstrap command creates the common workspace path before keeping the
    # container alive.  ``sh`` is the POSIX baseline required by OCI images used
    # by this substrate; tool commands themselves still run through bash.
    argv += [image, "sh", "-c", f"mkdir -p {WORKSPACE} && exec sleep infinity"]
    return argv


def run_container(
    name: str,
    image: str,
    *,
    network: bool = False,
    memory_bytes: int | None = None,
    cpus: float | None = None,
    cpu_seconds: int | None = None,
    max_open_files: int | None = None,
    pids_limit: int | None = None,
    timeout_seconds: float | None = None,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Start a long-lived detached container named ``name`` from ``image``.

    No network unless ``network=True``; never mounts a host path. Returns the run
    result (its stdout is the container id on success). A non-zero exit is returned,
    not raised — the caller decides.
    """
    argv = _build_run_argv(
        image=image,
        name=name,
        network=network,
        memory_bytes=memory_bytes,
        cpus=cpus,
        cpu_seconds=cpu_seconds,
        max_open_files=max_open_files,
        pids_limit=pids_limit,
    )
    logger.debug("podman run: %s", argv)
    return _invoke_runner(runner, argv, timeout_seconds=timeout_seconds)


def _invoke_runner(
    runner: Runner,
    argv: Sequence[str],
    *,
    timeout_seconds: float | None = None,
) -> PodmanResult:
    """Invoke an injectable runner while preserving the one-argument test seam.

    Production uses ``default_runner`` and receives the wall-clock timeout.  Test
    doubles historically accept only ``argv``; keeping that shape avoids forcing
    every caller to change just to exercise argument construction.
    """
    if timeout_seconds is not None and runner is default_runner:
        return default_runner(argv, timeout_seconds=timeout_seconds)
    return runner(argv)


def exec_in(
    name: str,
    command: str,
    *,
    timeout_seconds: float | None = None,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Run ``command`` inside container ``name`` via ``podman exec ... bash -c``.

    The command is passed as a SINGLE argv element to ``bash -c`` (no shell on the
    host side), so shell metacharacters in ``command`` run inside the container but
    cannot inject into the host podman invocation.
    """
    if not name or not name.strip():
        raise PodmanCliError("exec_in requires a non-empty container name")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise PodmanCliError("timeout_seconds must be positive when provided")
    argv = [PODMAN, "exec", "--workdir", WORKSPACE, name, "bash", "-c", command]
    logger.debug("podman exec: %s ...", name)
    if runner is default_runner:
        return _streaming_podman_exec(
            name,
            command,
            timeout_seconds=timeout_seconds,
            on_output=None,
            cancellation=None,
        )
    return runner(argv)


def exec_in_streaming(
    name: str,
    command: str,
    *,
    timeout_seconds: float | None = None,
    on_output: OutputSink | None = None,
    cancellation: CancellationToken | None = None,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Run a command through the one canonical streaming Podman exec path."""
    if not name or not name.strip():
        raise PodmanCliError("exec_in_streaming requires a non-empty container name")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise PodmanCliError("timeout_seconds must be positive when provided")
    argv = [PODMAN, "exec", "--workdir", WORKSPACE, name, "bash", "-c", command]
    logger.debug("streaming podman exec: %s ...", name)
    if runner is default_runner:
        return _streaming_podman_exec(
            name,
            command,
            timeout_seconds=timeout_seconds,
            on_output=on_output,
            cancellation=cancellation,
        )
    result = runner(argv)
    _safe_emit(on_output, "stdout", result.stdout)
    _safe_emit(on_output, "stderr", result.stderr)
    return result


def remove_container(name: str, *, runner: Runner = default_runner) -> PodmanResult:
    """Force-remove container ``name`` (``podman rm -f``). Idempotent-friendly.

    ``rm -f`` on a missing container returns non-zero rather than raising; the
    result is returned so the caller can treat teardown as best-effort.
    """
    if not name or not name.strip():
        raise PodmanCliError("remove_container requires a non-empty container name")
    argv = [PODMAN, "rm", "-f", name]
    logger.debug("podman rm -f %s", name)
    return runner(argv)


def kill_container(name: str, *, runner: Runner = default_runner) -> PodmanResult:
    """Kill a container after an exec timeout so the timed-out command cannot run on."""
    if not name or not name.strip():
        raise PodmanCliError("kill_container requires a non-empty container name")
    argv = [PODMAN, "kill", name]
    logger.debug("podman kill %s", name)
    return runner(argv)


def container_exists(name: str, *, runner: Runner = default_runner) -> bool:
    """Return True iff a container named ``name`` exists (``podman container exists``)."""
    if not name or not name.strip():
        raise PodmanCliError("container_exists requires a non-empty container name")
    argv = [PODMAN, "container", "exists", name]
    return runner(argv).exit_code == 0


def copy_out(
    name: str,
    container_path: str,
    host_dest: str,
    *,
    runner: Runner = default_runner,
) -> PodmanResult:
    """Copy ``container_path`` from container ``name`` to ``host_dest`` (``podman cp``).

    This is the workspace-export primitive: after a problem finishes, the final
    ``/workspace`` state is copied OUT of the container to the host filesystem so it
    can be persisted, replayed, or fed to training. It mirrors ``docker cp``.

    The paths are passed as fixed argv elements (no shell), so this shares the
    injection-safe posture of the other podman_cli calls. A non-zero exit (e.g. a
    missing source path) is returned, not raised — the caller decides.
    """
    if not name or not name.strip():
        raise PodmanCliError("copy_out requires a non-empty container name")
    if not container_path or not container_path.strip():
        raise PodmanCliError("copy_out requires a non-empty container path")
    if not host_dest or not str(host_dest).strip():
        raise PodmanCliError("copy_out requires a non-empty host destination")
    argv = [PODMAN, "cp", f"{name}:{container_path}", str(host_dest)]
    logger.debug("podman cp %s:%s -> %s", name, container_path, host_dest)
    return runner(argv)


def _unlink_capture(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def _materialize_streams(
    result: PodmanResult,
    artifact_store: ArtifactStore | None,
) -> tuple[str, str, list, dict[str, object], int]:
    rendered: dict[str, str] = {}
    artifacts: list[ArtifactRef] = []
    metadata: dict[str, object] = {}
    produced = 0
    for stream, content, truncation, capture_path in (
        (
            "stdout",
            result.stdout,
            result.stdout_truncation,
            result.stdout_capture_path,
        ),
        (
            "stderr",
            result.stderr,
            result.stderr_truncation,
            result.stderr_capture_path,
        ),
    ):
        artifact_id: str | None = None
        try:
            if truncation is not None and artifact_store is not None and capture_path is not None:
                artifact = artifact_store.put_file(
                    capture_path,
                    type_=f"bash_{stream}",
                    created_by="bash",
                )
                ref = artifact_store.ref(artifact)
                artifacts.append(ref)
                artifact_id = ref.id
                produced += 1
        except Exception as exc:  # noqa: BLE001 - preserve the attempted call
            logger.warning(
                "bash %s streaming artifact persistence failed with %s",
                stream,
                type(exc).__name__,
            )
        finally:
            _unlink_capture(capture_path)

        if truncation is None:
            rendered[stream] = content
            continue
        stream_metadata = asdict(truncation)
        stream_metadata.pop("content")
        stream_metadata["artifact_id"] = artifact_id
        metadata[stream] = stream_metadata
        rendered[stream] = format_truncated_output(stream, truncation, artifact_id)
    return rendered["stdout"], rendered["stderr"], artifacts, metadata, produced


class PodmanBackendError(Exception):
    """Raised when the Podman container cannot be started/managed (fail-loud)."""


class PodmanBackend:
    """Long-lived rootless-Podman sandbox backend (mirrors DockerBackend's contract).

    Starts a container from ``profile.image`` at construction and runs commands in it
    until ``release``. Distinct ``instance_id``s give distinct container names so two
    backends never share a container (isolation).
    """

    def __init__(
        self,
        *,
        profile: SandboxProfile = PYTHON_DEFAULT,
        instance_id: str | None = None,
        tool_id: str = "podman",
        runner: Runner = default_runner,
    ) -> None:
        if profile.image is None or not str(profile.image).strip():
            raise PodmanBackendError(
                f"PodmanBackend requires a profile with a container image; "
                f"profile {profile.name!r} has image=None"
            )
        self._profile = profile
        self._tool_id = tool_id
        self._runner = runner
        self._instance_id = instance_id or uuid.uuid4().hex[:12]
        self._name = f"apollo_pod_{self._instance_id}"
        self._released = False
        self._poisoned = False

        result = run_container(
            self._name,
            profile.image,
            network=profile.network,
            memory_bytes=profile.memory_bytes,
            cpus=profile.cpus,
            cpu_seconds=profile.cpu_seconds,
            max_open_files=profile.max_open_files,
            pids_limit=profile.max_processes,
            timeout_seconds=profile.timeout_seconds,
            runner=runner,
        )
        if result.exit_code != 0:
            raise PodmanBackendError(
                f"failed to start Podman container {self._name!r} from image "
                f"{profile.image!r}: exit={result.exit_code} stderr={result.stderr!r}"
            )
        logger.debug("PodmanBackend started container %s (profile=%s)", self._name, profile.name)

    @property
    def instance_id(self) -> str:
        """The distinct container instance id (container = ``apollo_pod_{id}``)."""
        return self._instance_id

    @property
    def container_name(self) -> str:
        """The container name this backend manages."""
        return self._name

    def exec(self, cmd: str) -> ToolCallRecord:
        """Compatibility entry point; execution itself is always streaming."""
        return self.exec_stream(cmd)

    def exec_with_timeout(
        self,
        cmd: str,
        *,
        timeout_seconds: float | None,
    ) -> ToolCallRecord:
        """Run one command with a per-call timeout in a persistent container."""
        return self.exec_stream_with_timeout(cmd, timeout_seconds=timeout_seconds)

    def exec_stream(
        self,
        cmd: str,
        *,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> ToolCallRecord:
        return self._exec_stream(
            cmd,
            timeout_seconds=self._profile.timeout_seconds,
            on_output=on_output,
            cancellation=cancellation,
            artifact_store=artifact_store,
        )

    def exec_stream_with_timeout(
        self,
        cmd: str,
        *,
        timeout_seconds: float | None,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> ToolCallRecord:
        """Stream one command with a timeout that does not mutate the profile."""
        return self._exec_stream(
            cmd,
            timeout_seconds=timeout_seconds,
            on_output=on_output,
            cancellation=cancellation,
            artifact_store=artifact_store,
        )

    def _exec_stream(
        self,
        cmd: str,
        *,
        timeout_seconds: float | None,
        on_output: OutputSink | None,
        cancellation: CancellationToken | None,
        artifact_store: ArtifactStore | None,
    ) -> ToolCallRecord:
        """Run ``cmd`` in the container; map the PodmanResult onto a ToolCallRecord.

        A tool command failure is captured into the record's ``exit_code``/``stderr``
        (never raised) — the never-crash contract. Only calling after ``release``
        raises (a programming error).
        """
        if self._released:
            raise PodmanBackendError("backend has been released")
        if self._poisoned:
            return ToolCallRecord(
                tool_id=self._tool_id,
                exit_code=-1,
                stderr="sandbox is unavailable after a timed-out command; release it",
            )
        try:
            result = exec_in_streaming(
                self._name,
                cmd,
                timeout_seconds=timeout_seconds,
                on_output=on_output,
                cancellation=cancellation,
                runner=self._runner,
            )
        except PodmanCliError:
            logger.warning("Podman exec failed with PodmanCliError")
            return ToolCallRecord(
                tool_id=self._tool_id,
                stderr="podman exec failed",
                exit_code=-1,
            )
        except Exception as exc:  # noqa: BLE001 — never-crash execution boundary
            logger.warning(
                "unexpected Podman exec failure in %s with %s",
                self._name,
                type(exc).__name__,
            )
            return ToolCallRecord(
                tool_id=self._tool_id,
                stderr="podman exec failed",
                exit_code=-1,
            )
        stdout, stderr, artifacts, truncation, produced = _materialize_streams(
            result,
            artifact_store,
        )
        if result.timed_out or result.cancelled:
            self._poisoned = True
            try:
                killed = kill_container(self._name, runner=self._runner)
                if killed.exit_code != 0:
                    logger.error(
                        "failed to kill timed-out Podman container %s: exit=%s stderr=%r",
                        self._name,
                        killed.exit_code,
                        killed.stderr,
                    )
            except Exception as exc:  # noqa: BLE001 — preserve the timeout record
                logger.warning(
                    "error killing timed-out Podman container %s with %s",
                    self._name,
                    type(exc).__name__,
                )
                message = "failed to kill sandbox"
                stderr = f"{stderr}\n{message}" if stderr else message
            if result.timed_out:
                status = f"command timed out after {timeout_seconds}s"
                exit_code = 124
            else:
                status = "command cancelled"
                exit_code = 130
            stderr = f"{stderr}\n{status}" if stderr else status
            return ToolCallRecord(
                tool_id=self._tool_id,
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                fs_diff={},
                sandbox={"output_truncation": truncation} if truncation else None,
                artifacts=artifacts,
                cost=CostProgressRecord(artifacts_produced=produced),
            )
        return ToolCallRecord(
            tool_id=self._tool_id,
            stdout=stdout,
            stderr=stderr,
            exit_code=result.exit_code,
            fs_diff={},  # podman backend does not compute a git fs_diff here
            sandbox={"output_truncation": truncation} if truncation else None,
            artifacts=artifacts,
            cost=CostProgressRecord(artifacts_produced=produced),
        )

    def copy_out(self, container_path: str, host_dest: str) -> None:
        """Copy ``container_path`` from this backend's container to ``host_dest``.

        The workspace-export primitive (``podman cp``): after a problem finishes, the
        caller copies the final ``/workspace`` state OUT to the host so it can be
        persisted. Fails loud (``PodmanBackendError``) on a non-zero ``podman cp`` — an
        export must never silently produce an empty/partial directory.
        """
        if self._released:
            raise PodmanBackendError("backend has been released")
        result = copy_out(self._name, container_path, host_dest, runner=self._runner)
        if result.exit_code != 0:
            raise PodmanBackendError(
                f"failed to copy {container_path!r} out of container {self._name!r}: "
                f"exit={result.exit_code} stderr={result.stderr!r}"
            )

    def release(self) -> None:
        """Remove the container. Failed cleanup remains retryable and is observable."""
        if self._released:
            return
        try:
            # Podman 3.x waits roughly ten seconds when ``rm -f`` stops a running
            # container. Killing first keeps per-invocation teardown fast; removal
            # remains the authoritative, observable cleanup step.
            try:
                killed = kill_container(self._name, runner=self._runner)
                if killed.exit_code != 0:
                    logger.debug(
                        "Podman container %s was already stopped before removal (exit=%s)",
                        self._name,
                        killed.exit_code,
                    )
            except Exception as exc:  # noqa: BLE001 — still attempt authoritative removal
                logger.warning(
                    "error stopping Podman container %s with %s",
                    self._name,
                    type(exc).__name__,
                )
            result = remove_container(self._name, runner=self._runner)
            if result.exit_code != 0:
                raise PodmanBackendError(
                    f"failed to remove Podman container {self._name!r}: "
                    f"exit={result.exit_code} stderr={result.stderr!r}"
                )
        except Exception as exc:  # noqa: BLE001 — teardown is best-effort
            logger.warning(
                "error releasing Podman container %s with %s",
                self._name,
                type(exc).__name__,
            )
            raise
        self._released = True
