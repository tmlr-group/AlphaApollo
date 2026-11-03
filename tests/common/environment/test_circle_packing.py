"""OpenEvolve parity and lifecycle tests for CirclePackingEnvironment."""

from __future__ import annotations

import copy
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from alphaapollo.common.environment import (
    EnvironmentContext,
    available_environments,
    create_environment,
)
from alphaapollo.common.environment.circle_packing import (
    CONSTRAINT_TOLERANCE,
    TARGET_SUM_RADII,
    CandidateRun,
    CirclePackingEnvironment,
    SandboxedCandidateRunner,
    evaluate_packing,
    project_program,
)
from alphaapollo.common.environment.circle_packing import evaluation as circle_packing_evaluation
from alphaapollo.common.execution import ExecutionContext, ExecutionRuntime, ToolRequest
from alphaapollo.common.execution.tools.schemas import ToolCallRecord


def _context(**kwargs: Any) -> EnvironmentContext:
    return EnvironmentContext(
        session_id="circle-test",
        actor="solver",
        environment_config={"execution_mode": "isolated"},
        **kwargs,
    )


def _valid_payload() -> dict[str, Any]:
    axis = np.linspace(0.1, 0.9, 5)
    centers = np.array([(x, y) for y in axis for x in axis] + [(0.0, 0.0)])
    radii = np.array([0.1] * 25 + [0.0])
    return {
        "centers": centers,
        "radii": radii,
        "reported_sum": float(np.sum(radii)),
    }


class _FakeRunner:
    def __init__(self, result: CandidateRun) -> None:
        self.result = result
        self.calls: list[tuple[str, ExecutionContext]] = []

    def run(self, program: str, context: ExecutionContext) -> CandidateRun:
        self.calls.append((program, context))
        return self.result


class _FalsyRunner(_FakeRunner):
    def __bool__(self) -> bool:
        return False


def test_registry_discovers_and_constructs_circle_packing_lazily() -> None:
    assert "circle_packing" in available_environments()
    runner = _FakeRunner(CandidateRun(payload=_valid_payload()))

    environment = create_environment("circle_packing", runner=runner)

    assert isinstance(environment, CirclePackingEnvironment)


def test_constructor_preserves_a_falsy_injected_runner() -> None:
    runner = _FalsyRunner(CandidateRun(payload=_valid_payload()))
    environment = CirclePackingEnvironment(runner=runner)
    environment.init(_context())

    transition = environment.step("<program>def run_packing(): return [], [], 0</program>")

    assert transition.success is True
    assert len(runner.calls) == 1


def test_run_deadline_bounds_owned_candidate_execution() -> None:
    from alphaapollo.common.execution.control import RunControl

    control = RunControl(timeout_s=1)
    runner = _FakeRunner(CandidateRun(payload=_valid_payload()))
    environment = CirclePackingEnvironment(runner=runner, timeout_s=600, execution_control=control)
    environment.init(_context())
    environment.step("<program>def run_packing(): return [], [], 0</program>")
    assert 0 < runner.calls[0][1].timeout_s <= 1
    environment.close()


@pytest.mark.parametrize("timeout_s", [None, 30, 2.5])
def test_init_describes_complete_upstream_contract_and_context_instruction(
    timeout_s: float | None,
) -> None:
    runner = _FakeRunner(CandidateRun(payload=_valid_payload()))
    environment = CirclePackingEnvironment(
        runner=runner,
        **({} if timeout_s is None else {"timeout_s": timeout_s}),
    )

    result = environment.init(_context(user_prompt="Prefer an asymmetric constructor."))

    assert "exactly 26" in result.observation
    assert "run_packing()" in result.observation
    assert "<program>" in result.observation
    assert "2.635" in result.observation
    assert "not capped at 1" in result.observation
    assert "1e-06" in result.observation
    assert "Prefer an asymmetric constructor." in result.observation
    expected_timeout = 600.0 if timeout_s is None else timeout_s
    assert f"{expected_timeout:g}-second timeout" in result.observation
    assert result.metadata["candidate_timeout_s"] == expected_timeout
    assert result.metadata["upstream_commit"] == "411fb59c886c18704caaffb611e17cf9e7d824d2"
    environment.step("<program>def run_packing(): return [], [], 0</program>")
    assert runner.calls[0][1].timeout_s == expected_timeout


def test_valid_program_is_one_terminal_success_with_trusted_score() -> None:
    payload = _valid_payload()
    payload["reported_sum"] = 999.0
    runner = _FakeRunner(CandidateRun(payload=payload, metadata={"sandbox": {"network": False}}))
    environment = CirclePackingEnvironment(runner=runner)
    environment.init(_context())

    transition = environment.step("<program>\ndef run_packing():\n    return [], [], 0\n</program>")

    assert transition.done is True
    assert transition.success is True
    assert transition.reward == pytest.approx(2.5 / TARGET_SUM_RADII)
    assert transition.response_format_valid is True
    assert transition.env_action_valid is True
    assert transition.termination_reason == "success"
    assert transition.metadata["sum_radii"] == pytest.approx(2.5)
    assert transition.metadata["reported_sum"] == 999.0
    assert transition.metadata["reported_sum_matches"] is False
    assert "reported_sum_warning" in transition.metadata
    assert runner.calls[0][0].startswith("def run_packing")
    assert runner.calls[0][1].actor == "solver"
    assert runner.calls[0][1].mode == "isolated"
    assert runner.calls[0][1].timeout_s == 600.0
    with pytest.raises(RuntimeError, match="must be active"):
        environment.step("<program>pass</program>")


def test_invalid_response_format_is_terminal_zero_without_execution() -> None:
    runner = _FakeRunner(CandidateRun(payload=_valid_payload()))
    environment = CirclePackingEnvironment(runner=runner)
    environment.init(_context())

    transition = environment.step("```python\npass\n```")

    assert transition.done is True
    assert transition.success is False
    assert transition.reward == 0.0
    assert transition.response_format_valid is False
    assert transition.env_action_valid is False
    assert transition.termination_reason == "invalid_response_format"
    assert transition.metadata["validity"] == 0.0
    assert runner.calls == []


def test_project_response_preserves_generation_content() -> None:
    environment = CirclePackingEnvironment(
        runner=_FakeRunner(CandidateRun(payload=_valid_payload()))
    )

    assert environment.project_response(SimpleNamespace(content="<program>pass</program>")) == (
        "<program>pass</program>"
    )
    with pytest.raises(TypeError, match="content must be a string"):
        environment.project_response(SimpleNamespace(content=None))


@pytest.mark.parametrize(
    ("failure_code", "reason"),
    [
        ("timeout", "candidate_timeout"),
        ("candidate_exception", "candidate_error"),
        ("candidate_process_error", "candidate_error"),
        ("malformed_result", "candidate_error"),
        ("sandbox_unavailable", "internal_error"),
    ],
)
def test_execution_failures_are_explicit_terminal_zeroes(
    failure_code: str,
    reason: str,
) -> None:
    environment = CirclePackingEnvironment(
        runner=_FakeRunner(
            CandidateRun(
                failure_code=failure_code,
                failure_message="controlled failure",
                metadata={"execution_stage": "test"},
            )
        )
    )
    environment.init(_context())

    transition = environment.step("<program>def run_packing(): return [], [], 0</program>")

    assert transition.done is True
    assert transition.success is False
    assert transition.reward == 0.0
    assert transition.response_format_valid is True
    assert transition.env_action_valid is False
    assert transition.termination_reason == reason
    assert transition.metadata["failure_code"] == failure_code
    assert transition.metadata["combined_score"] == 0.0


def test_terminate_and_close_are_idempotent_and_prevent_further_use() -> None:
    environment = CirclePackingEnvironment(
        runner=_FakeRunner(CandidateRun(payload=_valid_payload()))
    )
    environment.init(_context())
    environment.terminate("test_stop")
    with pytest.raises(RuntimeError, match="must be active"):
        environment.step("<program>pass</program>")
    environment.close()
    environment.close()
    with pytest.raises(RuntimeError, match="cannot initialize"):
        environment.init(_context())


@pytest.mark.parametrize(
    "response",
    [
        "",
        "print('plain source')",
        "<program>   </program>",
        "<program>a</program><program>b</program>",
        7,
    ],
)
def test_program_projection_requires_exactly_one_nonempty_block(response: Any) -> None:
    assert project_program(response) == ("", False)


def test_upstream_compatible_reference_payload_has_metric_parity() -> None:
    evaluation = evaluate_packing(_valid_payload())

    assert evaluation.valid is True
    assert evaluation.sum_radii == pytest.approx(2.5)
    assert evaluation.validity == 1.0
    assert evaluation.target_ratio == pytest.approx(2.5 / 2.635)
    assert evaluation.combined_score == evaluation.target_ratio


def test_valid_score_is_not_capped_at_the_reference_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _valid_payload()
    monkeypatch.setattr(circle_packing_evaluation, "TARGET_SUM_RADII", 2.0)

    evaluation = evaluate_packing(payload)

    assert evaluation.valid is True
    assert evaluation.sum_radii == pytest.approx(2.5)
    assert evaluation.combined_score > 1.0


@pytest.mark.parametrize(
    ("field", "value", "failure_code"),
    [
        ("centers", [[0.0, 0.0]], "invalid_shape"),
        ("radii", [0.0], "invalid_shape"),
        ("centers", "not numeric", "non_numeric_result"),
        ("radii", ["bad"] * 26, "non_numeric_result"),
        ("centers", [[False, 0.0]] * 26, "non_numeric_result"),
        ("radii", [False] * 26, "non_numeric_result"),
        ("reported_sum", "2.5", "non_numeric_result"),
        ("reported_sum", True, "non_numeric_result"),
    ],
)
def test_malformed_shapes_and_non_numeric_values_fail(
    field: str,
    value: Any,
    failure_code: str,
) -> None:
    payload = _valid_payload()
    payload[field] = value

    evaluation = evaluate_packing(payload)

    assert evaluation.valid is False
    assert evaluation.failure_code == failure_code
    assert evaluation.combined_score == 0.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["centers", "radii", "reported_sum"])
def test_all_non_finite_outputs_fail(field: str, value: float) -> None:
    payload = _valid_payload()
    if field == "centers":
        payload[field][0, 0] = value
    elif field == "radii":
        payload[field][0] = value
    else:
        payload[field] = value

    evaluation = evaluate_packing(payload)

    assert evaluation.valid is False
    assert evaluation.failure_code == "non_finite_result"


def test_negative_radius_fails() -> None:
    payload = _valid_payload()
    payload["radii"][0] = -1e-12

    evaluation = evaluate_packing(payload)

    assert evaluation.failure_code == "negative_radius"


@pytest.mark.parametrize(
    ("axis", "center"),
    [
        (0, 0.1 - CONSTRAINT_TOLERANCE + 1e-12),
        (0, 0.9 + CONSTRAINT_TOLERANCE - 1e-12),
        (1, 0.1 - CONSTRAINT_TOLERANCE + 1e-12),
        (1, 0.9 + CONSTRAINT_TOLERANCE - 1e-12),
    ],
)
def test_each_boundary_accepts_exact_upstream_tolerance(axis: int, center: float) -> None:
    payload = {
        "centers": np.full((26, 2), 0.5),
        "radii": np.zeros(26),
        "reported_sum": 0.1,
    }
    payload["centers"][:-1] = [0.0, 0.0]
    payload["centers"][-1] = [0.5, 0.5]
    payload["centers"][-1, axis] = center
    payload["radii"][-1] = 0.1

    evaluation = evaluate_packing(payload)

    assert evaluation.valid is True


@pytest.mark.parametrize(
    ("axis", "center"),
    [
        (0, 0.1 - CONSTRAINT_TOLERANCE - 1e-9),
        (0, 0.9 + CONSTRAINT_TOLERANCE + 1e-9),
        (1, 0.1 - CONSTRAINT_TOLERANCE - 1e-9),
        (1, 0.9 + CONSTRAINT_TOLERANCE + 1e-9),
    ],
)
def test_each_boundary_rejects_beyond_upstream_tolerance(axis: int, center: float) -> None:
    payload = {
        "centers": np.zeros((26, 2)),
        "radii": np.zeros(26),
        "reported_sum": 0.1,
    }
    payload["centers"][-1] = [0.5, 0.5]
    payload["centers"][-1, axis] = center
    payload["radii"][-1] = 0.1

    evaluation = evaluate_packing(payload)

    assert evaluation.failure_code == "outside_unit_square"


def test_overlap_accepts_exact_tolerance_and_rejects_beyond_it() -> None:
    payload = {
        "centers": np.zeros((26, 2)),
        "radii": np.zeros(26),
        "reported_sum": 0.2,
    }
    payload["centers"][0] = [0.2, 0.5]
    payload["centers"][1] = [0.4 - CONSTRAINT_TOLERANCE, 0.5]
    payload["radii"][:2] = 0.1

    assert evaluate_packing(payload).valid is True

    overlapping = copy.deepcopy(payload)
    overlapping["centers"][1, 0] -= 1e-9
    assert evaluate_packing(overlapping).failure_code == "overlap"


class _LocalHarnessRuntime:
    def invoke(self, request: ToolRequest, context: ExecutionContext) -> ToolCallRecord:
        result = subprocess.run(
            [sys.executable, "-c", request.arguments["code"]],
            capture_output=True,
            text=True,
            check=False,
            timeout=context.timeout_s,
        )
        return ToolCallRecord(
            tool_id="python",
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.returncode,
            sandbox={"kind": "test", "network": False},
        )


class _FailedRuntime:
    def __init__(self, stderr: str) -> None:
        self.stderr = stderr

    def invoke(self, request: ToolRequest, context: ExecutionContext) -> ToolCallRecord:
        del request, context
        return ToolCallRecord(tool_id="python", stderr=self.stderr, exit_code=139)


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        ("this is invalid Python !!!", "SyntaxError"),
        ("import module_that_does_not_exist", "ModuleNotFoundError"),
        ("raise RuntimeError('boom')", "RuntimeError: boom"),
    ],
)
def test_harness_reports_syntax_import_and_runtime_exceptions(
    program: str,
    expected: str,
) -> None:
    runner = SandboxedCandidateRunner(runtime=_LocalHarnessRuntime(), timeout_s=2)

    result = runner.run(program, ExecutionContext(session_id="harness", actor="solver"))

    assert result.failure_code == "candidate_exception"
    assert expected in (result.failure_message or "")


def test_process_failure_diagnostic_preserves_bounded_root_cause_and_tail() -> None:
    stderr = "OpenBLAS failed to create thread 63 of 64\n" + "middle" * 100 + "\nfinal detail"
    runner = SandboxedCandidateRunner(runtime=_FailedRuntime(stderr), timeout_s=2)

    result = runner.run(
        "def run_packing(): return [], [], 0",
        ExecutionContext(session_id="diagnostic", actor="solver"),
    )

    assert result.failure_code == "candidate_process_error"
    assert result.failure_message is not None
    assert "OpenBLAS failed to create thread 63 of 64" in result.failure_message
    assert "...[stderr truncated]..." in result.failure_message
    assert result.failure_message.endswith("final detail")
    assert len(result.failure_message.removeprefix("candidate exited with code 139: ")) == 500


@dataclass
class _Backend:
    released: bool = False
    timeout: float | None = None

    def exec_with_timeout(self, command: str, *, timeout_seconds: float | None) -> ToolCallRecord:
        del command
        self.timeout = timeout_seconds
        return ToolCallRecord(tool_id="python", stderr="timed out", exit_code=124)

    def exec(self, command: str) -> ToolCallRecord:
        del command
        return ToolCallRecord(tool_id="python", stderr="timed out", exit_code=124)

    def release(self) -> None:
        self.released = True


class _Manager:
    def __init__(self, backend: _Backend) -> None:
        self.backend = backend
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def acquire(self, kind: str, **kwargs: Any) -> _Backend:
        self.calls.append((kind, kwargs))
        return self.backend


def test_timeout_uses_task_image_no_network_and_releases_sandbox() -> None:
    backend = _Backend()
    manager = _Manager(backend)
    runtime = ExecutionRuntime(sandbox_manager=manager)  # type: ignore[arg-type]
    runner = SandboxedCandidateRunner(runtime=runtime, timeout_s=7)

    result = runner.run(
        "def run_packing(): return [], [], 0",
        ExecutionContext(session_id="timeout", actor="solver"),
    )

    assert result.failure_code == "timeout"
    assert backend.released is True
    assert manager.calls[0][1]["profile"].timeout_seconds == 7
    assert manager.calls[0][0] == "podman"
    assert manager.calls[0][1]["network"] is False


def test_registry_listing_does_not_import_scientific_candidate_dependencies() -> None:
    script = """
import sys
sys.modules['scipy'] = None
sys.modules['matplotlib'] = None
from alphaapollo.common.environment import available_environments
assert 'circle_packing' in available_environments()
assert 'alphaapollo.common.environment.circle_packing' not in sys.modules
print('OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"
