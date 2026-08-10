from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.verifier import (
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    assert_safe_lean4_proof,
    build_lean4_command,
    extract_lean4_proof,
)
from alphaapollo.reasoning.workflows import (
    EvaluationConfig,
    Lean4Config,
    RoleConfig,
    ScriptedBackend,
    ToolConfig,
    VerifierConfig,
    WorkflowConfig,
    build_vanilla_workflow,
)
from alphaapollo.schema import (
    ArtifactRef,
    CandidateSubmission,
    Domain,
    ProblemView,
    ProvenanceRef,
    ToolCallRecord,
    Verdict,
)


class MemoryWitnessStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put_blob(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> ArtifactRef:
        digest = hashlib.sha256(content).hexdigest()
        self.blobs[digest] = content
        return ArtifactRef(
            id=digest,
            location=f"{digest[:2]}/{digest}",
            hash=digest,
            type=type_,
            created_by=created_by,
            provenance=provenance,
            contamination_flags=contamination_flags or [],
        )

    def get_blob(self, ref: ArtifactRef) -> bytes:
        return self.blobs[ref.id]


class ScriptedLean4Runner:
    def __init__(self, *, exit_code: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.sources: list[str] = []

    def run(self, source: str) -> ToolCallRecord:
        self.sources.append(source)
        return ToolCallRecord(
            tool_id="lean",
            exit_code=self.exit_code,
            stdout=self.stdout,
            stderr=self.stderr,
            sandbox={"kind": "lean", "network": False},
        )


class RecordingGenerationBackend:
    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return GenerationResponse(candidates=(GenerationCandidate(content=self.content),))


def _submission(proof: str = "by decide") -> CandidateSubmission:
    return CandidateSubmission(
        candidate_id="formal-1",
        session_id="session-1",
        branch_id="main",
        round=0,
        answer_text=proof,
        problem_view=ProblemView(
            statement="theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}",
            domain=Domain.MATH,
        ),
    )


def test_template_builder_binds_fenced_proof_to_trusted_statement() -> None:
    candidate = _submission("Explanation\n```lean4\nby decide\n```\nDone")

    built = TemplateLean4SourceBuilder().build(candidate)

    assert built.source.startswith(
        "set_option linter.unusedVariables false\nset_option warningAsError true\n"
    )
    assert "theorem alphaapollo_add : 2 + 2 = 4 := by decide" in built.source
    assert "Explanation" not in built.source
    assert (
        built.template_sha256
        == hashlib.sha256(candidate.problem_view.statement.encode()).hexdigest()
    )


def test_template_builder_keeps_imports_before_warning_option() -> None:
    candidate = _submission().model_copy(
        update={
            "problem_view": ProblemView(
                statement=(
                    "import Mathlib.Data.Real.Basic\n\n"
                    "theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}"
                ),
                domain=Domain.MATH,
            )
        }
    )

    source = TemplateLean4SourceBuilder().build(candidate).source

    assert source.index("import Mathlib") < source.index("set_option linter.unusedVariables false")
    assert source.index("set_option linter.unusedVariables false") < source.index(
        "set_option warningAsError true"
    )
    assert source.index("import Mathlib") < source.index("set_option warningAsError true")
    assert source.index("set_option warningAsError true") < source.index("theorem")


@pytest.mark.parametrize(
    "proof",
    [
        "by sorry",
        "by admit",
        "by exact sorryAx _ true",
        "by\n  set_option warningAsError false in\n  trivial",
        "by\n  unsafe def escape : Nat := 0\n  trivial",
    ],
)
def test_proof_escape_hatches_are_rejected(proof: str) -> None:
    with pytest.raises(ValueError, match="forbidden construct"):
        assert_safe_lean4_proof(proof)


def test_forbidden_words_in_comments_and_strings_do_not_false_positive() -> None:
    assert_safe_lean4_proof('by\n  -- no sorry is used\n  have s := "sorry"\n  decide')


def test_proof_extraction_rejects_ambiguous_or_wrong_fences() -> None:
    assert extract_lean4_proof("```lean\nby decide\n```") == "by decide"
    with pytest.raises(ValueError, match="at most one"):
        extract_lean4_proof("```lean\nby decide\n```\n```lean4\nby decide\n```")
    with pytest.raises(ValueError, match="labelled lean"):
        extract_lean4_proof("```python\nTrue\n```")


def test_lean4_pass_certifies_and_persists_candidate_bound_witness() -> None:
    store = MemoryWitnessStore()
    runner = ScriptedLean4Runner(stdout="compiled")
    verifier = Lean4Verifier(runner, store=store)
    candidate = _submission()

    report = verifier.verify(candidate)

    assert report.verdict is Verdict.PASS
    assert report.is_solve is True
    assert report.results[0].verifier_id == "reasoning.lean4"
    witness = report.results[0].witness
    assert witness is not None
    document = verifier.checker.recorder.read(witness, submission=candidate)
    assert document["producer_kind"] == "deterministic_checker"
    assert document["details"]["checker"] == "lean4"
    assert document["details"]["producer"] == {
        "kind": "execution_sandbox",
        "kernel": "lean4",
    }
    assert document["recompute_log"][0] == "producer=execution_sandbox/lean4_kernel"
    assert document["result"]["false_positive_risk"] == 0.0
    assert witness.created_by == "reasoning.verifier.deterministic:reasoning.lean4.kernel"
    assert witness.provenance == ProvenanceRef(id="reasoning.lean4.kernel", version="1")
    assert "model" not in witness.created_by
    assert "set_option warningAsError true" in runner.sources[0]


def test_lean4_compile_failure_is_witnessed_but_never_certifies() -> None:
    store = MemoryWitnessStore()
    verifier = Lean4Verifier(
        ScriptedLean4Runner(exit_code=1, stderr="type mismatch"),
        store=store,
    )

    report = verifier.verify(_submission("by rfl"))

    assert report.verdict is Verdict.FAIL
    assert report.is_solve is False
    assert report.results[0].witness is not None
    assert "type mismatch" in report.failures[0].message


class _RecordingBackend:
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.released = False

    def exec(self, command: str) -> ToolCallRecord:
        self.commands.append(command)
        return ToolCallRecord(tool_id="lean", exit_code=0)

    def release(self) -> None:
        self.released = True


class _RecordingManager:
    def __init__(self) -> None:
        self.backend = _RecordingBackend()
        self.calls: list[tuple[str, bool | None, dict[str, object]]] = []

    def acquire(
        self,
        kind: str,
        *,
        network: bool | None = None,
        **kwargs: object,
    ) -> _RecordingBackend:
        self.calls.append((kind, network, kwargs))
        return self.backend


def test_sandbox_runner_uses_pinned_no_network_lean_container() -> None:
    manager = _RecordingManager()
    runner = SandboxLean4Runner(
        image="lean:test",
        command=("lean",),
        workdir="/formal",
        timeout_s=7.2,
        sandbox_manager=manager,
    )

    runner.run("example : True := by trivial")

    assert manager.calls == [("lean", False, {"image": "lean:test", "workdir": "/formal"})]
    assert "timeout --signal=KILL 8s lean" in manager.backend.commands[0]
    assert "example : True" not in manager.backend.commands[0]
    assert manager.backend.released is True


def test_build_lean4_command_encodes_untrusted_source() -> None:
    source = "example : True := by trivial; echo injected"
    command = build_lean4_command(source, ("lean",), 3)
    assert source not in command
    assert "timeout --signal=KILL 3s lean" in command


def test_vanilla_workflow_selects_lean4_and_surfaces_certification(tmp_path: Path) -> None:
    config = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=VerifierConfig(
            backend="fake",
            kind="lean4",
            lean4=Lean4Config(command=("lean",)),
        ),
        tools=ToolConfig(solver=(), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool",), k=1),
        max_rounds=1,
    )
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    workflow = build_vanilla_workflow(
        config,
        condition="no_tool",
        session_id="formal",
        store=store,
        solver_backend=ScriptedBackend("```lean4\nby decide\n```"),
        lean4_runner=ScriptedLean4Runner(),
    )

    result = workflow.run(
        ProblemView(
            statement="theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}",
            domain=Domain.MATH,
        )
    )
    store.close()

    assert result.verifier_passed is True
    assert result.certified is True
    assert result.final_answer is None  # formal proof runs do not require a boxed AIME answer
    events = [json.loads(line) for line in (tmp_path / "traj.jsonl").read_text().splitlines()]
    understood = next(event for event in events if event["type"] == "ProblemUnderstood")
    assert understood["payload"]["config_snapshot"]["solver"]["max_tokens"] == 4096
    assert (
        understood["payload"]["config_snapshot"]["verifier"]["lean4"]["solver_max_tokens"] is None
    )
    verifier_event = next(event for event in events if event["type"] == "VerifierPassed")
    assert verifier_event["payload"]["certified"] is True
    assert len(verifier_event["artifact_refs"]) == 2  # witness + report


@pytest.mark.parametrize(
    ("override", "expected"),
    [(None, 4096), (256_000, 256_000)],
)
def test_lean4_workflow_only_overrides_explicit_solver_budget(
    tmp_path: Path, override: int | None, expected: int
) -> None:
    config = WorkflowConfig(
        solver=RoleConfig(backend="fake", max_tokens=4096),
        verifier=VerifierConfig(
            backend="fake",
            kind="lean4",
            lean4=Lean4Config(command=("lean",), solver_max_tokens=override),
        ),
        tools=ToolConfig(solver=(), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool",), k=1),
        max_rounds=1,
    )
    solver = RecordingGenerationBackend("by decide")
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    workflow = build_vanilla_workflow(
        config,
        condition="no_tool",
        session_id="formal-256k",
        store=store,
        solver_backend=solver,
        lean4_runner=ScriptedLean4Runner(),
    )

    workflow.run(
        ProblemView(
            statement="theorem alphaapollo_add : 2 + 2 = 4 := {{proof}}",
            domain=Domain.MATH,
        )
    )
    store.close()

    assert solver.requests[0].sampling.max_tokens == expected


def test_lean4_solver_prompt_requires_one_proof_only_fence_and_formal_revision(
    tmp_path: Path,
) -> None:
    calls: list[list[dict[str, object]]] = []

    def respond(messages):  # noqa: ANN001
        calls.append([dict(message) for message in messages])
        return "```lean4\nby\n  rfl\n```"

    config = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=VerifierConfig(backend="fake", kind="lean4"),
        tools=ToolConfig(solver=(), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool",), k=1),
        max_rounds=2,
    )
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    workflow = build_vanilla_workflow(
        config,
        condition="no_tool",
        session_id="formal-revise",
        store=store,
        solver_backend=ScriptedBackend(respond),
        lean4_runner=ScriptedLean4Runner(exit_code=1, stderr="type mismatch"),
    )

    workflow.run(
        ProblemView(
            statement="theorem alphaapollo_add : 2 + 2 = 5 := {{proof}}",
            domain=Domain.MATH,
        )
    )
    store.close()

    assert len(calls) == 2
    system = str(calls[0][0]["content"])
    assert "Return exactly one labelled Lean4 code block" in system
    assert "```lean4\nby\n  aesop\n```" in system
    assert "Do not include analysis" in system

    revision = str(calls[1][1]["content"])
    assert "type mismatch" in revision
    assert "corrected Lean4 proof term only" in revision
    assert "no theorem statement, imports" in revision
    assert "\\boxed" not in revision
