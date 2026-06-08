"""Shared synthetic builders + fixtures for tests/schema.

Each ``_make_*`` returns a minimal *valid* instance of a §3 contract so the
round-trip and validation suites exercise populated objects without reading any
on-disk fixture. The builders are exposed as pytest fixtures (house pattern, see
``tests/research/conftest.py``) AND importable as plain functions via
``conftest`` (pytest adds the test dir to ``sys.path``, so test modules can
``from conftest import _make_*``). CPU-only / pure-Python; no GPU, no network.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from alphaapollo.schema.enums import (
    Domain,
    TrajectoryEventType,
    Verdict,
    VerifierComposition,
    VerifierLayer,
)
from alphaapollo.schema.models import (
    Artifact,
    BranchState,
    Budget,
    Checkpoint,
    ComponentSpec,
    CostProgressRecord,
    Edge,
    ProblemSession,
    ProblemSpec,
    ProgramGraph,
    ProgramNode,
    Skill,
    SolutionPackage,
    ToolCallRecord,
    ToolSpec,
    TrajectoryEvent,
    VerifierGraphConfig,
    VerifierResult,
)
from alphaapollo.schema.refs import (
    ArtifactRef,
    ProvenanceRef,
    TrajectoryRef,
)

# A fixed timezone-aware UTC timestamp for deterministic round-trips.
_UTC_NOW = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _make_standard_budget() -> Budget:
    """Standard B: up to 8 branches x 4k tokens + <=8 tool/verifier calls (ROADMAP).

    The token/branch shape is expressed via ``per_branch_caps`` (OQ-2 mapping):
    a per-branch token cap plus a branch count, with ``max_tool_calls=8``.
    """
    return Budget(
        max_tool_calls=8,
        per_branch_caps={"branch_count": 8, "max_tokens_per_branch": 4000},
    )


def _make_aime_spec() -> ProblemSpec:
    """Minimal valid AIME 2024 ProblemSpec (success_criteria = exact-match, D-13)."""
    return ProblemSpec(
        problem_statement="Find the sum of all positive integers n such that ...",
        domain=Domain.MATH,
        constraints=["answer is an integer in 0..999"],
        assumptions=[],
        allowed_tools=["python"],
        budget=_make_standard_budget(),
        success_criteria=["final_answer == 42"],
        verifier_config=VerifierGraphConfig(composition=VerifierComposition.AND),
    )


def _make_minif2f_spec() -> ProblemSpec:
    """Minimal valid miniF2F Lean4 ProblemSpec (success_criteria = Lean, D-13)."""
    return ProblemSpec(
        problem_statement="Prove the theorem mathd_algebra_001.",
        domain=Domain.FORMAL,
        allowed_tools=["lean4"],
        budget=_make_standard_budget(),
        success_criteria=["lean4 theorem mathd_algebra_001 compiles with no sorry"],
        verifier_config=VerifierGraphConfig(composition=VerifierComposition.AND),
    )


def _make_cost_record(**overrides) -> CostProgressRecord:
    """A populated CostProgressRecord; overrides patch individual fields."""
    base = dict(
        tokens=120,
        reasoning_tokens=40,
        wall_clock_s=1.5,
        gpu_s=0.5,
        cpu_s=0.25,
        tool_calls=2,
        verifier_calls=1,
        sandbox_time_s=0.3,
        cache_hits=3,
        artifacts_produced=1,
        trust_level_improvement=1,
        branch_progress_score=0.2,
        budget_consumed_fraction=0.1,
    )
    base.update(overrides)
    return CostProgressRecord(**base)


def _make_verifier_result() -> VerifierResult:
    """A populated VerifierResult with a witness ArtifactRef."""
    return VerifierResult(
        verifier_id="exec-0",
        layer=VerifierLayer.EXECUTABLE,
        trust_level=2,
        verdict=Verdict.PASS,
        score=1.0,
        witness=ArtifactRef(id="art-1", hash="deadbeef"),
        cost=_make_cost_record(),
        false_positive_risk=0.01,
        details={"runtime_s": 0.4},
    )


def _make_solution_package() -> SolutionPackage:
    """A populated SolutionPackage referencing a TrajectoryRef + a VerifierResult."""
    return SolutionPackage(
        final_answer="42",
        reasoning_summary="By symmetry the sum collapses to 42.",
        proof_or_derivation="...",
        executable_evidence=[ArtifactRef(id="art-2")],
        verifier_results=[_make_verifier_result()],
        trust_level=3,
        assumptions=["n positive"],
        limitations=[],
        artifacts=[ArtifactRef(id="art-3")],
        reproducibility_instructions="run solve.py",
        trajectory_summary=TrajectoryRef(id="traj-1"),
        confidence=0.95,
    )


def _make_program_graph() -> ProgramGraph:
    """A two-node program graph with one edge."""
    return ProgramGraph(
        nodes=[
            ProgramNode(id="n0", type="propose"),
            ProgramNode(id="n1", type="verify"),
        ],
        edges=[Edge(source="n0", target="n1")],
        entry_node_id="n0",
        exit_node_ids=["n1"],
    )


def _make_branch_state() -> BranchState:
    """A populated BranchState."""
    return BranchState(
        branch_id="b0",
        parent_id=None,
        expected_next="n1",
        artifact_deps=[ArtifactRef(id="art-4")],
        priority=0.5,
        cost_so_far=_make_cost_record(),
        est_value_of_continuation=0.3,
        trust_level=1,
    )


def _make_trajectory_event() -> TrajectoryEvent:
    """A populated TrajectoryEvent with cost_delta + provenance."""
    return TrajectoryEvent(
        type=TrajectoryEventType.TOOL_CALLED,
        event_id="e0",
        session_id="s0",
        branch_id="b0",
        timestamp=_UTC_NOW,
        payload={"tool": "python"},
        cost_delta=_make_cost_record(),
        provenance=ProvenanceRef(id="prov-1"),
    )


def _make_component_spec() -> ComponentSpec:
    """A populated ComponentSpec."""
    return ComponentSpec(
        id="comp-0",
        allowed_tools=["python"],
        trust_level=2,
        verifier_relationship="self",
    )


def _make_tool_spec() -> ToolSpec:
    """A populated derived ToolSpec (inherits ComponentSpec fields)."""
    return ToolSpec(id="tool-0", allowed_tools=[], trust_level=1)


def _make_tool_call_record() -> ToolCallRecord:
    """A populated ToolCallRecord."""
    return ToolCallRecord(
        tool_id="python",
        args={"code": "print(42)"},
        stdout="42\n",
        exit_code=0,
        artifacts=[ArtifactRef(id="art-5")],
        cost=_make_cost_record(),
    )


def _make_artifact() -> Artifact:
    """A populated Artifact."""
    return Artifact(
        id="art-6",
        type="file",
        content_ref="store://art-6",
        hash="cafef00d",
        provenance=ProvenanceRef(id="prov-2"),
        contamination_flags=[],
        created_by="agent-0",
    )


def _make_skill() -> Skill:
    """A populated Skill."""
    return Skill(
        name="symmetry-reduction",
        domain=Domain.MATH,
        description="Collapse symmetric sums.",
        procedure="apply symmetry",
        version="0.1.0",
    )


def _make_checkpoint() -> Checkpoint:
    """A populated Checkpoint."""
    return Checkpoint(
        session_snapshot_ref="snap://s0",
        branch_snapshots=["snap://b0"],
        workspace_snapshot="snap://ws",
        timestamp=_UTC_NOW,
    )


def _make_problem_session() -> ProblemSession:
    """A populated ProblemSession wrapping an AIME spec + standard Budget."""
    return ProblemSession(
        id="sess-0",
        created_at=_UTC_NOW,
        spec=_make_aime_spec(),
        program_graph=_make_program_graph(),
        branches=[_make_branch_state()],
        checkpoints=[_make_checkpoint()],
        cost=_make_cost_record(),
        trajectory_ref=TrajectoryRef(id="traj-1"),
        solution_package=_make_solution_package(),
    )


class _Builders:
    """Namespace of every synthetic builder, exposed via the ``builders`` fixture.

    Conftest functions are not importable across test modules when ``tests/schema``
    is a package (no test dir on ``sys.path``), so the house ``@pytest.fixture``
    pattern (tests/research/conftest.py) is used to hand the builders to tests.
    """

    standard_budget = staticmethod(_make_standard_budget)
    aime_spec = staticmethod(_make_aime_spec)
    minif2f_spec = staticmethod(_make_minif2f_spec)
    cost_record = staticmethod(_make_cost_record)
    verifier_result = staticmethod(_make_verifier_result)
    solution_package = staticmethod(_make_solution_package)
    program_graph = staticmethod(_make_program_graph)
    branch_state = staticmethod(_make_branch_state)
    trajectory_event = staticmethod(_make_trajectory_event)
    component_spec = staticmethod(_make_component_spec)
    tool_spec = staticmethod(_make_tool_spec)
    tool_call_record = staticmethod(_make_tool_call_record)
    artifact = staticmethod(_make_artifact)
    skill = staticmethod(_make_skill)
    checkpoint = staticmethod(_make_checkpoint)
    problem_session = staticmethod(_make_problem_session)


@pytest.fixture
def builders() -> _Builders:
    """Hand every synthetic §3 builder to a test (house fixture pattern)."""
    return _Builders()
