from __future__ import annotations

import hashlib
import sys
import types
from dataclasses import dataclass

import pytest

from alphaapollo.reasoning.verification import (
    Lean4ProofError,
    Lean4RunResult,
    Lean4TemplateError,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    VerificationRequest,
    VerificationResult,
    build_lean4_command,
)
from alphaapollo.reasoning.verification import lean4 as lean4_module


def _request(request_id: str, candidate: str = "by decide") -> VerificationRequest:
    return VerificationRequest(
        request_id=request_id,
        problem="theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}",
        candidate=candidate,
    )


@dataclass(frozen=True)
class _Ref:
    id: str
    hash: str
    type: str
    created_by: str


class _MemoryStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put_blob(self, content: bytes, *, type_: str, created_by: str) -> _Ref:
        digest = hashlib.sha256(content).hexdigest()
        self.blobs[digest] = content
        return _Ref(digest, digest, type_, created_by)

    def get_blob(self, ref: _Ref) -> bytes:
        return self.blobs[ref.id]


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
    verifier = Lean4Verifier(runner, store=_MemoryStore())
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
    assert all(result.agent_result is None for result in results)
    assert results[0].certified is True
    assert results[0].false_positive_risk == 0.0
    assert results[0].witness is not None
    assert results[1].feedback == "type mismatch"
    assert results[1].trust_level == 2
    assert results[1].false_positive_risk == 0.0
    assert results[2].details["failure_stage"] == "runner"
    assert all(
        result.candidate == request.candidate
        for result, request in zip(results, requests, strict=True)
    )
    assert all(
        result.candidate_sha256 == request.candidate_sha256
        for result, request in zip(results, requests, strict=True)
    )


@pytest.mark.parametrize(
    ("record", "failure_class"),
    [
        (Lean4RunResult(exit_code=124, stderr="timed out"), "timeout"),
        (Lean4RunResult(exit_code=130, stderr="command cancelled"), "cancellation"),
        (Lean4RunResult(exit_code=-1, details={"transport_error": "closed"}), "transport"),
        (Lean4RunResult(exit_code=1, details={"cleanup_error": "RuntimeError"}), "cleanup"),
    ],
)
def test_infrastructure_outcomes_are_inconclusive(
    record: Lean4RunResult,
    failure_class: str,
) -> None:
    class Runner:
        def run(self, _source: str) -> Lean4RunResult:
            return record

    result = Lean4Verifier(Runner(), store=_MemoryStore()).verify(_request("infra"))

    assert result.verdict == "inconclusive"
    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0
    assert result.witness is None
    assert result.certified is False
    assert result.details["failure_stage"] == "runner"
    assert result.details["failure_class"] == failure_class


@pytest.mark.parametrize(
    ("error", "failure_class"),
    [
        (TimeoutError(), "timeout"),
        (ConnectionError(), "transport"),
    ],
)
def test_runner_infrastructure_exceptions_are_inconclusive(
    error: Exception,
    failure_class: str,
) -> None:
    class Runner:
        def run(self, _source: str) -> Lean4RunResult:
            raise error

    result = Lean4Verifier(Runner()).verify(_request("runner-error"))

    assert result.verdict == "inconclusive"
    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0
    assert result.details["failure_class"] == failure_class


def test_forbidden_proof_is_a_deterministic_failure_without_execution() -> None:
    runner = ScriptedRunner()
    result = Lean4Verifier(runner).verify(_request("unsafe", "by sorry"))

    assert result.verdict == "fail"
    assert "forbidden construct" in result.feedback
    assert result.details["failure_stage"] == "proof_validation"
    assert runner.sources == []


def test_pass_without_durable_store_is_explicitly_non_certifying() -> None:
    result = Lean4Verifier(ScriptedRunner()).verify(_request("unwitnessed"))

    assert result.verdict == "pass"
    assert result.trust_level == 2
    assert result.false_positive_risk == 0.0
    assert result.witness is None
    assert result.certified is False


@pytest.mark.parametrize(
    "candidate",
    [
        "by native_decide",
        "by NATIVE_DECIDE",
        "by exact Lean.ofReduceBool true",
        "by exact Trusted.Lean.ofReduceNat 0",
    ],
)
def test_kernel_bypass_constructs_are_rejected_without_execution(candidate: str) -> None:
    runner = ScriptedRunner()

    result = Lean4Verifier(runner).verify(_request("unsafe-reduction", candidate))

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


def test_commented_placeholder_cannot_certify_an_unrelated_theorem() -> None:
    runner = ScriptedRunner()
    request = VerificationRequest(
        "commented-hole",
        "theorem t : True := by trivial\n-- {{proof}}",
        "this is not valid Lean",
    )

    result = Lean4Verifier(runner, store=_MemoryStore()).verify(request)

    assert result.verdict == "inconclusive"
    assert result.certified is False
    assert result.false_positive_risk == 1.0
    assert result.details["failure_stage"] == "source_builder"
    assert runner.sources == []


@pytest.mark.parametrize(
    "template",
    [
        "theorem t : True := by trivial\n/- {{proof}} -/",
        'theorem t : True := by trivial\n#check "{{proof}}"',
        "theorem t : True := by trivial\n#check {{proof}}",
        "def ignored : True := {{proof}}\ntheorem t : True := by trivial",
        "theorem t : {{proof}} := by trivial",
        "theorem t : True := {{proof}}\n#check t",
        "namespace Trusted\ntheorem t : True := {{proof}}\nend Trusted\n#check t",
        'syntax "trustedButAmbiguous" : command\ntheorem t : True := {{proof}}',
        '@[builtin_command_elab] elab "fake" : command => pure ()\ntheorem t : True := {{proof}}',
        ('elab "quoted" : command => do\n  let _ ← `(command|\ntheorem t : True := {{proof}}'),
        ('macro "quoted" : command => `(command|\ntheorem t : True := {{proof}}'),
    ],
)
def test_placeholder_must_be_the_complete_active_proof_body(template: str) -> None:
    request = VerificationRequest("misplaced-hole", template, "by trivial")

    with pytest.raises(Lean4TemplateError):
        TemplateLean4SourceBuilder().build(request)


def test_template_accepts_prelude_multiline_theorem_and_trailing_comments() -> None:
    request = VerificationRequest(
        "multiline-hole",
        (
            "import Mathlib\n\n"
            "namespace Trusted\n\n"
            "@[simp] theorem alphaapollo_add :\n"
            "    2 + 2 = 4 :=\n"
            "  {{proof}}\n"
            "-- the proof hole remains the final active source\n"
            "end Trusted\n"
        ),
        "by decide",
    )

    built = TemplateLean4SourceBuilder().build(request)

    assert "2 + 2 = 4 :=\n  by decide" in built.source
    assert "end Trusted" in built.source


def test_comment_only_candidate_is_rejected_before_execution() -> None:
    runner = ScriptedRunner()

    result = Lean4Verifier(runner).verify(_request("comment-only", "-- no proof"))

    assert result.verdict == "fail"
    assert result.details["failure_stage"] == "proof_validation"
    assert runner.sources == []

    with pytest.raises(Lean4ProofError, match="active Lean code"):
        TemplateLean4SourceBuilder().build(_request("comment-only-direct", "-- no proof"))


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


def test_default_sandbox_manager_prefers_canonical_common_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CanonicalManager:
        pass

    backends = types.ModuleType("alphaapollo.common.execution.backends")
    backends.__path__ = []  # type: ignore[attr-defined]
    docker = types.ModuleType("alphaapollo.common.execution.backends.docker")
    docker.SandboxManager = CanonicalManager  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, backends.__name__, backends)
    monkeypatch.setitem(sys.modules, docker.__name__, docker)
    monkeypatch.setattr(lean4_module.Path, "is_file", lambda _path: True)

    manager = lean4_module._default_sandbox_manager()

    assert isinstance(manager, CanonicalManager)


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
