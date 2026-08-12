from __future__ import annotations

import hashlib

import pytest

from alphaapollo.reasoning.verification import (
    Lean4CheckResult,
    Lean4RunResult,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    VerificationRequest,
    VerificationResult,
    build_lean4_command,
)


def _request(request_id: str, candidate: str = "by decide") -> VerificationRequest:
    return VerificationRequest(
        request_id=request_id,
        problem="theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}",
        candidate=candidate,
    )


class ScriptedRunner:
    def __init__(self) -> None:
        self.sources: list[str] = []

    def run(self, source: str) -> Lean4RunResult:
        self.sources.append(source)
        if "by boom" in source:
            raise RuntimeError("sandbox unavailable")
        if "by rfl" in source:
            return Lean4RunResult(exit_code=1, stderr="type mismatch")
        return Lean4RunResult(exit_code=0, stdout="compiled", details={"network": False})


def test_lean4_runner_results_share_shape_and_preserve_batch_order() -> None:
    runner = ScriptedRunner()
    verifier = Lean4Verifier(runner)
    requests = [
        _request("ok", "by decide"),
        _request("compile-fail", "by rfl"),
        _request("runner-fail", "by boom"),
    ]

    results = verifier.verify_batch(requests)

    assert [result.request_id for result in results] == [
        "ok",
        "compile-fail",
        "runner-fail",
    ]
    assert [result.verdict for result in results] == ["pass", "fail", "inconclusive"]
    assert all(isinstance(result, VerificationResult) for result in results)
    assert all(result.agent_result is None and result.trajectory is None for result in results)
    assert results[0].details["certified"] is True
    assert results[0].details["false_positive_risk"] == 0.0
    assert results[1].feedback == "type mismatch"
    assert results[2].details["failure_stage"] == "runner"


def test_forbidden_proof_is_a_deterministic_failure_without_execution() -> None:
    runner = ScriptedRunner()
    result = Lean4Verifier(runner).verify(_request("unsafe", "by sorry"))

    assert result.verdict == "fail"
    assert "forbidden construct" in result.feedback
    assert result.details["failure_stage"] == "proof_validation"
    assert runner.sources == []


def test_invalid_trusted_template_is_inconclusive_without_execution() -> None:
    runner = ScriptedRunner()
    request = VerificationRequest("bad-template", "theorem x : True := by trivial", "by decide")

    result = Lean4Verifier(runner).verify(request)

    assert result.verdict == "inconclusive"
    assert result.details["failure_stage"] == "source_builder"
    assert runner.sources == []


def test_injected_checker_is_deterministic_ordered_and_failure_isolated() -> None:
    def checker(request: VerificationRequest):  # noqa: ANN202
        if request.request_id == "error":
            raise TimeoutError("checker timeout")
        if request.request_id == "unknown":
            return Lean4CheckResult(None, "no supported theorem")
        return {"passed": request.request_id == "pass", "feedback": request.request_id}

    verifier = Lean4Verifier(checker=checker, checker_id="test.lean4")
    requests = [_request("pass"), _request("fail"), _request("error"), _request("unknown")]

    results = verifier.verify_batch(requests)

    assert [result.request_id for result in results] == [
        "pass",
        "fail",
        "error",
        "unknown",
    ]
    assert [result.verdict for result in results] == [
        "pass",
        "fail",
        "inconclusive",
        "inconclusive",
    ]
    assert results[2].details["error_type"] == "TimeoutError"


def test_template_builder_binds_only_the_fenced_proof() -> None:
    request = _request("fenced", "Explanation\n```lean4\nby decide\n```\nDone")

    built = TemplateLean4SourceBuilder().build(request)

    assert "theorem alphaapollo_add : 2 + 2 = 4 := by decide" in built.source
    assert "Explanation" not in built.source
    assert "set_option warningAsError true" in built.source
    assert built.template_sha256 == hashlib.sha256(request.problem.encode()).hexdigest()


class _RecordingBackend:
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.released = False

    def exec(self, command: str):  # noqa: ANN201
        self.commands.append(command)
        return {"exit_code": 0, "stdout": "ok"}

    def release(self) -> None:
        self.released = True


class _RecordingManager:
    def __init__(self) -> None:
        self.backend = _RecordingBackend()
        self.calls: list[tuple[str, bool | None, dict[str, object]]] = []

    def acquire(self, kind: str, *, network=None, **kwargs):  # noqa: ANN001, ANN201
        self.calls.append((kind, network, kwargs))
        return self.backend


def test_sandbox_runner_is_no_network_and_never_embeds_raw_source() -> None:
    manager = _RecordingManager()
    runner = SandboxLean4Runner(
        image="lean:test",
        command=("lean",),
        workdir="/formal",
        timeout_s=7.2,
        sandbox_manager=manager,
    )
    source = "example : True := by trivial; echo injected"

    result = runner.run(source)

    assert result.exit_code == 0
    assert manager.calls == [("lean", False, {"image": "lean:test", "workdir": "/formal"})]
    assert "timeout --signal=KILL 8s lean" in manager.backend.commands[0]
    assert source not in manager.backend.commands[0]
    assert manager.backend.released is True
    assert source not in build_lean4_command(source, ("lean",), 3)


def test_sandbox_runner_releases_backend_when_execution_raises() -> None:
    class FailingBackend(_RecordingBackend):
        def exec(self, command: str):  # noqa: ANN201
            self.commands.append(command)
            raise RuntimeError("container crashed")

    manager = _RecordingManager()
    manager.backend = FailingBackend()
    runner = SandboxLean4Runner(sandbox_manager=manager)

    with pytest.raises(RuntimeError, match="container crashed"):
        runner.run("example : True := by trivial")

    assert manager.backend.released is True
