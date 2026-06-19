"""Shared GPU/Docker/Ray-free fakes + factories for tests/session.

The session layer is pure model-ops + file templating over the frozen
``alphaapollo/schema/`` contracts. None of it touches a GPU, a Docker daemon,
Ray, or the network, so this conftest only needs lightweight in-process
builders for valid frozen-contract inputs plus a fake ToolRegistry exposing
``list_()`` (the D-12 TOOLS.md source) without a real YAML registry / ToolGroup.

No torch/ray/openai/docker imports at module top level (acceptance criterion).
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from alphaapollo.schema.enums import BranchStatus, Domain, Verdict, VerifierLayer
from alphaapollo.schema.models import BranchState, ProblemSpec, VerifierResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frozen-contract input builders
# ---------------------------------------------------------------------------
def make_spec(**overrides: Any) -> ProblemSpec:
    """Build a valid ``ProblemSpec`` with sensible defaults; override any field.

    Defaults are deterministic so workspace-determinism assertions are stable.
    """
    base: dict[str, Any] = {
        "problem_statement": "Find n such that n^2 = 49.",
        "domain": Domain.MATH,
        "constraints": ["n must be a positive integer", "answer in [0, 999]"],
        "assumptions": ["n is real"],
        "allowed_tools": [],
        "success_criteria": ["n is correct", "answer is boxed"],
    }
    base.update(overrides)
    return ProblemSpec(**base)


def make_branch(**overrides: Any) -> BranchState:
    """Build a valid ``BranchState`` (ACTIVE, trust 0) with overridable fields."""
    base: dict[str, Any] = {
        "branch_id": "branch-root",
        "parent_id": None,
        "current_context_ref": "ctx-0",
        "trust_level": 0,
        "status": BranchStatus.ACTIVE,
    }
    base.update(overrides)
    return BranchState(**base)


def make_verifier_result(
    *,
    verdict: Verdict,
    trust_level: int,
    fp_risk: float = 0.0,
    layer: VerifierLayer,
    **overrides: Any,
) -> VerifierResult:
    """Build a valid ``VerifierResult`` for SolutionPackageBuilder tests.

    ``layer`` is the ``VerifierLayer`` (weak/executable/scientific/formal/meta);
    ``trust_level`` is the result's certified trust; ``fp_risk`` maps onto the
    frozen ``false_positive_risk`` field. ``verifier_id`` defaults from the layer
    so the witness/aggregate assertions stay readable.
    """
    base: dict[str, Any] = {
        "verifier_id": f"{layer.value}-verifier",
        "layer": layer,
        "trust_level": trust_level,
        "verdict": verdict,
        "score": 1.0 if verdict is Verdict.PASS else 0.0,
        "false_positive_risk": fp_risk,
    }
    base.update(overrides)
    return VerifierResult(**base)


# ---------------------------------------------------------------------------
# Fake ToolRegistry (D-12 TOOLS.md source) — exposes list_() only
# ---------------------------------------------------------------------------
class _FakeToolSpec:
    """A minimal stand-in carrying just the ``id`` attribute workspace reads."""

    def __init__(self, id: str) -> None:  # noqa: A002 — mirror ToolSpec.id name
        self.id = id


class FakeToolRegistry:
    """In-process registry exposing ``list_()`` like the real ``ToolRegistry``.

    Lets ``test_workspace.py`` drive TOOLS.md generation without a real YAML
    registry / ToolGroup. ``list_()`` returns the configured specs in order.
    """

    def __init__(self, tool_ids: list[str] | None = None) -> None:
        self._specs = [_FakeToolSpec(tid) for tid in (tool_ids or [])]

    def list_(self) -> list[_FakeToolSpec]:
        return list(self._specs)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def spec() -> ProblemSpec:
    return make_spec()


@pytest.fixture
def branch() -> BranchState:
    return make_branch()


@pytest.fixture
def fake_registry() -> FakeToolRegistry:
    return FakeToolRegistry(tool_ids=["python_exec", "lean_check"])


@pytest.fixture
def real_snapshotter(tmp_path):
    """A real ``WorkspaceSnapshotter`` persisting tars under ``tmp_path``.

    Wires the genuine Phase-2 canonical-tar snapshot/restore path so
    ``test_problem_session.py`` exercises the true XCUT-04 round-trip. The
    snapshotter's copy/tar path needs no GPU/Docker/Ray daemon — only the local
    filesystem — so the round-trip stays in the quick suite.
    """
    from alphaapollo.execution.workspace_snapshotter import WorkspaceSnapshotter

    return WorkspaceSnapshotter(store_root=tmp_path / "snap-store")
