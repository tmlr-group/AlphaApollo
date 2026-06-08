"""Schema round-trip suite — SCHEMA-01 (lossless JSON serialize -> deserialize).

Covers (Success Criterion 1): a populated instance of every top-level §3 contract
survives ``M.model_validate(json.loads(m.model_dump_json())) == m``.

  (a) test_round_trip_component_spec      : §3.1 ComponentSpec
  (b) test_round_trip_tool_spec           : §3.1 derived ToolSpec
  (c) test_round_trip_problem_spec        : §3.2 ProblemSpec
  (d) test_round_trip_problem_session     : §3.2 ProblemSession (nests most contracts)
  (e) test_round_trip_program_graph       : §3.3 ProgramGraph
  (f) test_round_trip_branch_state        : §3.3 BranchState
  (g) test_round_trip_verifier_result     : §3.4 VerifierResult
  (h) test_round_trip_solution_package    : §3.5 SolutionPackage
  (i) test_round_trip_trajectory_event    : §3.6 TrajectoryEvent
  (j) test_round_trip_cost_progress_record: §3.7 CostProgressRecord
  (k) test_round_trip_tool_call_record    : §3.8 ToolCallRecord
  (l) test_round_trip_artifact            : §3.8 Artifact
  (m) test_round_trip_skill               : §3.8 Skill
  (n) test_round_trip_budget              : §3.8 Budget
  (o) test_round_trip_checkpoint          : §3.8 Checkpoint

Builders are supplied by the ``builders`` fixture (tests/schema/conftest.py).
No GPU/network. Run:  pytest tests/schema/test_round_trip.py -q
"""

from __future__ import annotations

import json

from alphaapollo.schema.models import (
    Artifact,
    BranchState,
    Budget,
    Checkpoint,
    ComponentSpec,
    CostProgressRecord,
    ProblemSession,
    ProblemSpec,
    ProgramGraph,
    Skill,
    SolutionPackage,
    ToolCallRecord,
    ToolSpec,
    TrajectoryEvent,
    VerifierResult,
)


def _round_trips(model_cls, instance) -> None:
    """Assert JSON round-trip equality for one populated contract instance."""
    restored = model_cls.model_validate(json.loads(instance.model_dump_json()))
    assert restored == instance


def test_round_trip_component_spec(builders):
    """(a) §3.1 ComponentSpec round-trips losslessly."""
    _round_trips(ComponentSpec, builders.component_spec())


def test_round_trip_tool_spec(builders):
    """(b) §3.1 derived ToolSpec round-trips losslessly."""
    _round_trips(ToolSpec, builders.tool_spec())


def test_round_trip_problem_spec(builders):
    """(c) §3.2 ProblemSpec round-trips losslessly."""
    _round_trips(ProblemSpec, builders.aime_spec())


def test_round_trip_problem_session(builders):
    """(d) §3.2 ProblemSession (nesting most contracts) round-trips losslessly."""
    _round_trips(ProblemSession, builders.problem_session())


def test_round_trip_program_graph(builders):
    """(e) §3.3 ProgramGraph round-trips losslessly."""
    _round_trips(ProgramGraph, builders.program_graph())


def test_round_trip_branch_state(builders):
    """(f) §3.3 BranchState round-trips losslessly."""
    _round_trips(BranchState, builders.branch_state())


def test_round_trip_verifier_result(builders):
    """(g) §3.4 VerifierResult round-trips losslessly."""
    _round_trips(VerifierResult, builders.verifier_result())


def test_round_trip_solution_package(builders):
    """(h) §3.5 SolutionPackage round-trips losslessly."""
    _round_trips(SolutionPackage, builders.solution_package())


def test_round_trip_trajectory_event(builders):
    """(i) §3.6 TrajectoryEvent round-trips losslessly."""
    _round_trips(TrajectoryEvent, builders.trajectory_event())


def test_round_trip_cost_progress_record(builders):
    """(j) §3.7 CostProgressRecord round-trips losslessly."""
    _round_trips(CostProgressRecord, builders.cost_record())


def test_round_trip_tool_call_record(builders):
    """(k) §3.8 ToolCallRecord round-trips losslessly."""
    _round_trips(ToolCallRecord, builders.tool_call_record())


def test_round_trip_artifact(builders):
    """(l) §3.8 Artifact round-trips losslessly."""
    _round_trips(Artifact, builders.artifact())


def test_round_trip_skill(builders):
    """(m) §3.8 Skill round-trips losslessly."""
    _round_trips(Skill, builders.skill())


def test_round_trip_budget(builders):
    """(n) §3.8 Budget round-trips losslessly (per_branch_caps preserved)."""
    _round_trips(Budget, builders.standard_budget())


def test_round_trip_checkpoint(builders):
    """(o) §3.8 Checkpoint round-trips losslessly (AwareDatetime preserved)."""
    _round_trips(Checkpoint, builders.checkpoint())


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
