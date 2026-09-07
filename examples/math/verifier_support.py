"""Shared process and configuration boundaries for Math Verifiers."""

from __future__ import annotations

import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.process_group import signal_process_group
from alphaapollo.reasoning.verification import VerificationRequest

_SAFE_PROCESS_ENVIRONMENT = (
    "CONDA_PREFIX",
    "DYLD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "PATH",
    "PYTHONPATH",
    "SYSTEMROOT",
    "TZ",
    "VIRTUAL_ENV",
)
_PROCESS_SUPERVISOR = """
import json
import os
import signal
import subprocess
import sys
import time


def preserve_process_group(_signum, _frame):
    # Keep the group leader addressable until the parent sends the hard stop.
    # A caught disposition resets on exec, so the evaluator still receives SIGTERM.
    pass


signal.signal(signal.SIGTERM, preserve_process_group)
status_fd = int(sys.argv[1])
command = json.loads(sys.argv[2])
try:
    completed = subprocess.run(command, check=False)
    status = {"returncode": completed.returncode}
except OSError as exc:
    status = {"error": str(exc), "errno": exc.errno}
except BaseException as exc:
    status = {"error": f"{type(exc).__name__}: {exc}", "errno": None}
os.write(status_fd, json.dumps(status).encode("utf-8"))
os.close(status_fd)
while True:
    time.sleep(3600)
"""


@dataclass(frozen=True, slots=True)
class FeedbackVerifierConfig:
    """Resolved filesystem and execution settings supplied by ``type: custom``."""

    suite: Path
    workspace: Path
    algorithm_versions: Path
    round_budget: int
    timeout_s: float
    evidence_path: Path | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FeedbackVerifierConfig:
        if not isinstance(value, Mapping):
            raise TypeError("Math Verifier config must be a mapping")
        raw = dict(value)
        allowed = {
            "suite",
            "workspace",
            "algorithm_versions",
            "round_budget",
            "timeout_s",
            "evidence_path",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Math Verifier config contains unknown keys: {unknown}")
        missing = sorted(
            {"suite", "workspace", "algorithm_versions", "round_budget", "timeout_s"} - set(raw)
        )
        if missing:
            raise ValueError(f"Math Verifier config is missing required keys: {missing}")
        round_budget = raw["round_budget"]
        if isinstance(round_budget, bool) or not isinstance(round_budget, int) or round_budget < 1:
            raise ValueError("Math Verifier round_budget must be a positive int")
        timeout_s = raw["timeout_s"]
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Math Verifier timeout_s must be finite and positive")
        evidence = raw.get("evidence_path")
        return cls(
            suite=_path(raw["suite"], "suite"),
            workspace=_path(raw["workspace"], "workspace"),
            algorithm_versions=_path(raw["algorithm_versions"], "algorithm_versions"),
            round_budget=round_budget,
            timeout_s=float(timeout_s),
            evidence_path=None if evidence is None else _path(evidence, "evidence_path"),
        )


def candidate_runtime_seconds(request: VerificationRequest) -> float | None:
    """Read the Runtime-owned wall time attached to the candidate being checked."""

    value = request.metadata.get("candidate_runtime_seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return float(value)


def candidate_process_environment(workspace: Path) -> dict[str, str]:
    """Build a deterministic child environment without forwarding credentials."""

    temporary = str(workspace)
    environment = {key: os.environ[key] for key in _SAFE_PROCESS_ENVIRONMENT if key in os.environ}
    environment.update(
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPYCACHEPREFIX=str(workspace / "pycache"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PWD=temporary,
        TEMP=temporary,
        TMP=temporary,
        TMPDIR=temporary,
        XDG_CACHE_HOME=str(workspace / "cache"),
    )
    return environment


def run_candidate_process(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float,
    env: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run an evaluator and stop its inherited POSIX process group on exit.

    This is lifecycle cleanup, not a security boundary: a candidate can create a
    new session or process group that this helper cannot discover or terminate.
    Callers that execute untrusted code must provide an external sandbox.
    """

    if not command:
        raise ValueError("candidate process command must not be empty")
    if os.name != "posix":
        raise RuntimeError("Math benchmark evaluator cleanup requires POSIX process groups")

    encoded_command = json.dumps(tuple(command))
    with tempfile.TemporaryDirectory(prefix="alphaapollo-process-") as control_directory:
        control = Path(control_directory)
        with (
            (control / "stdout").open("w+b") as stdout_file,
            (control / "stderr").open("w+b") as stderr_file,
        ):
            status_reader, status_writer = os.pipe()
            try:
                process = subprocess.Popen(  # noqa: S603 - command runs below the supervisor.
                    (
                        sys.executable,
                        "-c",
                        _PROCESS_SUPERVISOR,
                        str(status_writer),
                        encoded_command,
                    ),
                    cwd=cwd,
                    env=dict(env),
                    stdout=stdout_file,
                    stderr=stderr_file,
                    pass_fds=(status_writer,),
                    start_new_session=True,
                )
            except BaseException:
                os.close(status_reader)
                os.close(status_writer)
                raise
            os.close(status_writer)
            stopped = False
            try:
                ready, _, _ = select.select((status_reader,), (), (), timeout_s)
                if not ready:
                    _stop_process_group(process, grace_s=0.25)
                    stopped = True
                    stdout = _captured_text(stdout_file)
                    stderr = _captured_text(stderr_file)
                    raise subprocess.TimeoutExpired(
                        tuple(command),
                        timeout_s,
                        output=stdout,
                        stderr=stderr,
                    )
                status_bytes = os.read(status_reader, 65536)
                status = _process_status(status_bytes)
            except BaseException:
                if not stopped:
                    _stop_process_group(process, grace_s=0.25)
                raise
            finally:
                os.close(status_reader)

            _stop_process_group(process, grace_s=0.05)
            stdout = _captured_text(stdout_file)
            stderr = _captured_text(stderr_file)

    error = status.get("error")
    if isinstance(error, str):
        error_number = status.get("errno")
        raise OSError(error_number if isinstance(error_number, int) else 0, error)
    returncode = status.get("returncode")
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise RuntimeError("candidate process supervisor returned an invalid exit status")
    return subprocess.CompletedProcess(tuple(command), returncode, stdout, stderr)


def _stop_process_group(process: subprocess.Popen[bytes], *, grace_s: float) -> None:
    """Best-effort teardown of the supervisor's inherited process group."""

    signal_process_group(process, signal.SIGTERM)
    try:
        time.sleep(grace_s)
    except OSError:
        pass
    signal_process_group(process, signal.SIGKILL)
    try:
        process.wait(timeout=1.0)
    except (OSError, subprocess.TimeoutExpired):
        signal_process_group(process, signal.SIGKILL)
        try:
            process.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _captured_text(stream: Any) -> str:
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


def _process_status(value: bytes) -> dict[str, Any]:
    if not value:
        raise RuntimeError("candidate process supervisor exited without a status")
    try:
        status = json.loads(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("candidate process supervisor returned an invalid status") from exc
    if not isinstance(status, dict):
        raise RuntimeError("candidate process supervisor status must be an object")
    return status


def audit_git_checkout(
    root: Path,
    *,
    expected_revision: str,
    relevant_paths: Sequence[str],
) -> bool:
    """Verify a Git-backed upstream checkout and report whether it was attestable.

    Constructed test fixtures and source archives can omit ``.git``; callers
    should retain file digests for those cases. A real Git checkout must match
    the audited commit and have no changes under the files used for evaluation.
    """

    if not (root / ".git").exists():
        return False
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to verify the upstream checkout revision")
    revision = _git_output(git, root, ("rev-parse", "HEAD")).strip()
    if revision != expected_revision:
        raise ValueError(
            f"upstream checkout revision {revision!r} does not match {expected_revision!r}"
        )
    status = _git_output(
        git,
        root,
        ("status", "--porcelain", "--", *relevant_paths),
    ).strip()
    if status:
        raise ValueError("upstream checkout has changes in files used by the adapter")
    return True


def _git_output(git: str, root: Path, arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        (git, "-C", str(root), *arguments),
        check=False,
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    if completed.returncode != 0:
        diagnostic = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"could not inspect upstream Git checkout: {diagnostic}")
    return completed.stdout


def _path(value: object, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Math Verifier {name} must be a non-empty path string")
    return Path(value).resolve()
