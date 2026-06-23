"""Tests for alphaapollo.session.program_graph (SESSION-02).

Covers ``ProgramGraph`` ops (``add_node``/``next_node``/``fork``) and
``BranchState`` status transitions over the frozen §3.3 contracts:

  - fork carries ``parent_id`` + a COPIED (non-aliased) parent state
  - transition to VERIFIED requires ``trust_level >= 2`` (reused _SOLVE_TRUST_BAR)
  - transition to FAILED / PRUNED from ACTIVE is legal
  - an illegal transition out of a terminal status fails loud (ProgramGraphError)

GPU/Docker/Ray-free: pure model-ops over Pydantic contracts.
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.enums import BranchStatus
from alphaapollo.schema.models import (
    ArtifactRef,
    BranchState,
    Edge,
    ProgramGraph,
    ProgramNode,
)
from alphaapollo.session.program_graph import (
    ProgramGraphError,
    add_node,
    fork,
    next_node,
    transition,
)

from tests.session.conftest import make_branch


# ---------------------------------------------------------------------------
# add_node
# ---------------------------------------------------------------------------
def test_add_node_appends_and_sets_entry_when_unset() -> None:
    graph = ProgramGraph()
    node = ProgramNode(id="n0", type="propose")
    out = add_node(graph, node)
    assert [n.id for n in out.nodes] == ["n0"]
    assert out.entry_node_id == "n0"


def test_add_node_does_not_override_existing_entry() -> None:
    graph = ProgramGraph(nodes=[ProgramNode(id="n0", type="propose")], entry_node_id="n0")
    out = add_node(graph, ProgramNode(id="n1", type="verify"))
    assert [n.id for n in out.nodes] == ["n0", "n1"]
    assert out.entry_node_id == "n0"  # unchanged


def test_add_node_is_functional_does_not_mutate_input() -> None:
    graph = ProgramGraph()
    add_node(graph, ProgramNode(id="n0", type="propose"))
    assert graph.nodes == []  # original untouched
    assert graph.entry_node_id is None


# ---------------------------------------------------------------------------
# next_node
# ---------------------------------------------------------------------------
def test_next_node_resolves_expected_next() -> None:
    graph = ProgramGraph(
        nodes=[ProgramNode(id="n0", type="propose"), ProgramNode(id="n1", type="verify")],
        edges=[Edge(source="n0", target="n1")],
        entry_node_id="n0",
    )
    branch = make_branch(expected_next="n1")
    assert next_node(graph, branch).id == "n1"


def test_next_node_returns_none_when_unset() -> None:
    graph = ProgramGraph(nodes=[ProgramNode(id="n0", type="propose")], entry_node_id="n0")
    branch = make_branch(expected_next=None)
    assert next_node(graph, branch) is None


def test_next_node_raises_on_dangling_expected_next() -> None:
    # A non-null expected_next naming no node in the graph is a broken invariant
    # and must fail loud — NOT degrade to a silent None (guards against a
    # regression that turns the raise into `return None`).
    graph = ProgramGraph(nodes=[ProgramNode(id="n0", type="propose")], entry_node_id="n0")
    branch = make_branch(expected_next="does-not-exist")
    with pytest.raises(ProgramGraphError):
        next_node(graph, branch)


# ---------------------------------------------------------------------------
# fork
# ---------------------------------------------------------------------------
def test_fork_carries_parent_id_and_active_status() -> None:
    parent = make_branch(branch_id="p", trust_level=2)
    child = fork(parent, branch_id="c")
    assert child.branch_id == "c"
    assert child.parent_id == "p"
    assert child.status is BranchStatus.ACTIVE
    assert child.current_context_ref == parent.current_context_ref


def test_fork_copies_state_not_aliased() -> None:
    parent = make_branch(
        branch_id="p",
        artifact_deps=[ArtifactRef(id="a0")],
    )
    child = fork(parent, branch_id="c")
    # Mutating the child's copied lists must NOT touch the parent.
    child.artifact_deps.append(ArtifactRef(id="a1"))
    child.cost_so_far.tokens += 100
    assert [r.id for r in parent.artifact_deps] == ["a0"]
    assert parent.cost_so_far.tokens == 0


def test_fork_resets_trust_to_zero() -> None:
    # A fresh fork must earn its OWN trust: it must NOT inherit the parent's
    # trust_level, or a child could shortcut to VERIFIED without re-verification.
    parent = make_branch(branch_id="p", trust_level=2)
    child = fork(parent, branch_id="c")
    assert child.trust_level == 0
    # And therefore the child cannot be marked VERIFIED until it re-earns trust.
    with pytest.raises(ProgramGraphError):
        transition(child, BranchStatus.VERIFIED)


def test_fork_rejects_empty_branch_id() -> None:
    parent = make_branch(branch_id="p")
    with pytest.raises(ProgramGraphError):
        fork(parent, branch_id="")


# ---------------------------------------------------------------------------
# transition — trust gate + legal/illegal moves
# ---------------------------------------------------------------------------
def test_transition_to_verified_requires_trust_bar() -> None:
    low = make_branch(trust_level=1)
    with pytest.raises(ProgramGraphError):
        transition(low, BranchStatus.VERIFIED)


def test_transition_to_verified_succeeds_at_trust_bar() -> None:
    high = make_branch(trust_level=2)
    out = transition(high, BranchStatus.VERIFIED)
    assert out.status is BranchStatus.VERIFIED


def test_transition_active_to_failed_and_pruned() -> None:
    assert transition(make_branch(), BranchStatus.FAILED).status is BranchStatus.FAILED
    assert transition(make_branch(), BranchStatus.PRUNED).status is BranchStatus.PRUNED
    assert (
        transition(make_branch(), BranchStatus.CHECKPOINTED).status
        is BranchStatus.CHECKPOINTED
    )


def test_transition_out_of_terminal_status_fails_loud() -> None:
    # Each move below targets a status the trust gate would NOT block on its own,
    # so the raise can only come from the terminal guard (not masked by the
    # trust_level < bar check — that masking was the original test's blind spot).
    verified = make_branch(trust_level=2, status=BranchStatus.VERIFIED)
    with pytest.raises(ProgramGraphError):
        transition(verified, BranchStatus.ACTIVE)
    # FAILED -> PRUNED: PRUNED is not trust-gated, so only the terminal guard
    # can raise here (FAILED -> VERIFIED would have passed even without the
    # terminal guard, since trust 0 < bar trips the trust gate anyway).
    failed = make_branch(status=BranchStatus.FAILED)
    with pytest.raises(ProgramGraphError):
        transition(failed, BranchStatus.PRUNED)
    # PRUNED is terminal too — no move out of it (incl. to ACTIVE, untrust-gated).
    pruned = make_branch(status=BranchStatus.PRUNED)
    with pytest.raises(ProgramGraphError):
        transition(pruned, BranchStatus.ACTIVE)


def test_transition_active_to_active_is_illegal() -> None:
    # ACTIVE is not a legal target FROM ACTIVE — a no-op self-transition must
    # fail loud rather than silently return an unchanged branch.
    with pytest.raises(ProgramGraphError):
        transition(make_branch(), BranchStatus.ACTIVE)


def test_transition_is_functional_does_not_mutate_input() -> None:
    branch = make_branch(trust_level=2)
    transition(branch, BranchStatus.VERIFIED)
    assert branch.status is BranchStatus.ACTIVE  # original untouched


# ---------------------------------------------------------------------------
# WR-01 — CHECKPOINTED may ONLY resume to ACTIVE (no stale-trust shortcut)
# ---------------------------------------------------------------------------
def test_checkpointed_resumes_to_active() -> None:
    cp = make_branch(status=BranchStatus.CHECKPOINTED)
    assert transition(cp, BranchStatus.ACTIVE).status is BranchStatus.ACTIVE


def test_checkpointed_cannot_shortcut_to_verified() -> None:
    # A CHECKPOINTED branch with stale trust >= bar must NOT shortcut to VERIFIED
    # without re-running the verifier on the resumed candidate (D-04).
    cp = make_branch(trust_level=2, status=BranchStatus.CHECKPOINTED)
    with pytest.raises(ProgramGraphError):
        transition(cp, BranchStatus.VERIFIED)


def test_checkpointed_cannot_shortcut_to_failed_or_pruned() -> None:
    cp = make_branch(status=BranchStatus.CHECKPOINTED)
    with pytest.raises(ProgramGraphError):
        transition(cp, BranchStatus.FAILED)
    cp2 = make_branch(status=BranchStatus.CHECKPOINTED)
    with pytest.raises(ProgramGraphError):
        transition(cp2, BranchStatus.PRUNED)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
