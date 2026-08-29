"""Isolated execution of one circle-packing candidate program."""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphaapollo.common.execution import ExecutionContext, ExecutionRuntime, ToolError, ToolRequest
from alphaapollo.common.execution.sandbox.base import PODMAN_DEFAULT
from alphaapollo.common.execution.tools.schemas import ToolCallRecord

DEFAULT_CIRCLE_PACKING_IMAGE = "alphaapollo-circle-packing:py311"
DEFAULT_TIMEOUT_SECONDS = 600.0
_RESULT_MARKER = "__ALPHAAPOLLO_CIRCLE_PACKING_RESULT__="
_MAX_DIAGNOSTIC_CHARS = 500


@dataclass(frozen=True, slots=True)
class CandidateRun:
    """Candidate execution outcome before trusted host-side evaluation."""

    payload: dict[str, Any] | None = None
    failure_code: str | None = None
    failure_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.payload is not None and self.failure_code is None


class CandidateRunner(Protocol):
    def run(self, program: str, context: ExecutionContext) -> CandidateRun: ...


class _Runtime(Protocol):
    def invoke(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolCallRecord | ToolError: ...


class SandboxedCandidateRunner:
    """Execute candidate Python once in the canonical no-network Podman runtime."""

    def __init__(
        self,
        *,
        runtime: _Runtime | None = None,
        image: str = DEFAULT_CIRCLE_PACKING_IMAGE,
        timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive number")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("image must be a non-empty string")
        self.timeout_s = float(timeout_s)
        if runtime is None:
            profile = PODMAN_DEFAULT.with_overrides(
                name="circle_packing",
                image=image,
                timeout_seconds=self.timeout_s,
                cpu_seconds=max(PODMAN_DEFAULT.cpu_seconds, int(self.timeout_s)),
            )
            runtime = ExecutionRuntime(sandbox_profile=profile)
        self._runtime = runtime

    def run(self, program: str, context: ExecutionContext) -> CandidateRun:
        if not isinstance(program, str) or not program.strip():
            raise ValueError("program must be a non-empty string")
        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext")
        bounded_context = ExecutionContext(
            session_id=context.session_id,
            branch_id=context.branch_id,
            workspace_snapshot_ref=context.workspace_snapshot_ref,
            actor=context.actor,
            mode=context.mode,
            timeout_s=(
                self.timeout_s
                if context.timeout_s is None
                else min(context.timeout_s, self.timeout_s)
            ),
        )
        request = ToolRequest(
            call_id="circle-packing-candidate",
            tool_id="python",
            arguments={"code": _candidate_harness(program)},
            source="python_code",
        )
        result = self._runtime.invoke(request, bounded_context)
        if isinstance(result, ToolError):
            return CandidateRun(
                failure_code="sandbox_unavailable",
                failure_message=result.message,
                metadata={"execution_stage": result.stage, "execution_code": result.code},
            )
        metadata = {
            "candidate_exit_code": result.exit_code,
            "sandbox": dict(result.sandbox or {}),
        }
        if result.exit_code == 124:
            return CandidateRun(
                failure_code="timeout",
                failure_message=f"candidate exceeded the {bounded_context.timeout_s:g}s timeout",
                metadata=metadata,
            )
        if result.exit_code != 0:
            return CandidateRun(
                failure_code="candidate_process_error",
                failure_message=_bounded_diagnostic(result.stderr, result.exit_code),
                metadata=metadata,
            )
        payload = _result_payload(result.stdout)
        if payload is None:
            return CandidateRun(
                failure_code="malformed_result",
                failure_message="candidate produced no parseable run_packing result",
                metadata=metadata,
            )
        if "candidate_error" in payload:
            return CandidateRun(
                failure_code="candidate_exception",
                failure_message=str(payload["candidate_error"]),
                metadata=metadata,
            )
        return CandidateRun(payload=payload, metadata=metadata)


def _candidate_harness(program: str) -> str:
    encoded = base64.b64encode(program.encode("utf-8")).decode("ascii")
    return f"""\
import base64 as __aa_base64
import json as __aa_json
import sys as __aa_sys

__aa_namespace = {{"__name__": "circle_packing_candidate"}}
try:
    __aa_source = __aa_base64.b64decode({encoded!r}).decode("utf-8")
    exec(compile(__aa_source, "<circle_packing_candidate>", "exec"), __aa_namespace)
    __aa_result = __aa_namespace["run_packing"]()
    if not isinstance(__aa_result, (tuple, list)) or len(__aa_result) != 3:
        raise TypeError("run_packing() must return centers, radii, reported_sum")
    __aa_centers, __aa_radii, __aa_reported = __aa_result
    if hasattr(__aa_centers, "tolist"):
        __aa_centers = __aa_centers.tolist()
    if hasattr(__aa_radii, "tolist"):
        __aa_radii = __aa_radii.tolist()
    if hasattr(__aa_reported, "item"):
        __aa_reported = __aa_reported.item()
    __aa_payload = {{
        "centers": __aa_centers,
        "radii": __aa_radii,
        "reported_sum": __aa_reported,
    }}
except BaseException as __aa_exc:
    __aa_payload = {{
        "candidate_error": f"{{type(__aa_exc).__name__}}: {{__aa_exc}}",
    }}
__aa_sys.__stdout__.write({_RESULT_MARKER!r} + __aa_json.dumps(__aa_payload) + "\\n")
"""


def _result_payload(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if not line.startswith(_RESULT_MARKER):
            continue
        try:
            payload = json.loads(line.removeprefix(_RESULT_MARKER))
        except (json.JSONDecodeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None
    return None


def _bounded_diagnostic(stderr: str, exit_code: int) -> str:
    detail = stderr.strip()
    if not detail:
        detail = "no stderr"
    elif len(detail) > _MAX_DIAGNOSTIC_CHARS:
        marker = "\n...[stderr truncated]...\n"
        head_chars = (_MAX_DIAGNOSTIC_CHARS - len(marker)) // 2
        tail_chars = _MAX_DIAGNOSTIC_CHARS - len(marker) - head_chars
        detail = f"{detail[:head_chars]}{marker}{detail[-tail_chars:]}"
    return f"candidate exited with code {exit_code}: {detail}"
