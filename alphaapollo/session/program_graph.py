"""ProgramGraph ops + BranchState status transitions (SESSION-02, §3.3).

This module adds BEHAVIOR over the frozen §3.3 contracts (``ProgramGraph`` /
``ProgramNode`` / ``Edge`` / ``BranchState``) — it adds **ZERO fields** to any
schema model (XCUT-03). Because the frozen models are strict Pydantic
(``extra="forbid"``), every op is FUNCTIONAL: it returns a NEW model instance via
``model_copy(update=...)`` rather than mutating in place.

Behavior:
  - ``add_node(graph, node)`` appends to ``graph.nodes`` and sets
    ``entry_node_id`` to the node id when currently unset.
  - ``next_node(graph, branch)`` resolves the branch's ``expected_next`` to the
    matching ``ProgramNode`` (the node the loop drives next), or ``None``.
  - ``fork(parent, *, branch_id)`` returns a NEW ACTIVE ``BranchState`` with
    ``parent_id == parent.branch_id`` and a deep-copied (non-aliased) slice of the
    parent's state (``current_context_ref`` / ``artifact_deps`` / ``cost_so_far``).
  - ``transition(branch, to)`` enforces the legal status set
    ``ACTIVE -> {VERIFIED, FAILED, PRUNED, CHECKPOINTED}`` (no move out of a
    terminal state); ``-> VERIFIED`` additionally requires
    ``trust_level >= _SOLVE_TRUST_BAR`` (D-04: VERIFIED means a real solve). An
    illegal move raises ``ProgramGraphError`` (fail loud, never silent).

The trust bar is REUSED from ``alphaapollo.verifiers.graph`` — it is not
re-declared here (single source of truth for the solve floor). No verl import.
"""

from __future__ import annotations

import copy
import logging

from alphaapollo.schema.enums import BranchStatus
from alphaapollo.schema.models import BranchState, ProgramGraph, ProgramNode
from alphaapollo.verifiers.graph import SOLVE_TRUST_BAR as _SOLVE_TRUST_BAR

logger = logging.getLogger(__name__)


# The legal target statuses reachable FROM ``BranchStatus.ACTIVE``. Terminal
# states (VERIFIED / FAILED / PRUNED) have no legal outgoing transition;
# CHECKPOINTED may resume to ACTIVE (mid-run rollback, Phase 4) but that resume
# is Phase-4's concern — this phase only forbids moving OUT of a terminal state.
_LEGAL_FROM_ACTIVE: frozenset[BranchStatus] = frozenset(
    {
        BranchStatus.VERIFIED,
        BranchStatus.FAILED,
        BranchStatus.PRUNED,
        BranchStatus.CHECKPOINTED,
    }
)

# Statuses out of which NO transition is permitted (a verified solve / a failed /
# a pruned branch is done — re-activating it would corrupt the trajectory).
_TERMINAL_STATUSES: frozenset[BranchStatus] = frozenset(
    {BranchStatus.VERIFIED, BranchStatus.FAILED, BranchStatus.PRUNED}
)

# The ONLY legal target FROM CHECKPOINTED (WR-01). A checkpointed branch is neither
# terminal nor ACTIVE, so without this guard BOTH the terminal and ACTIVE guards were
# bypassed — letting CHECKPOINTED shortcut straight to VERIFIED/FAILED/PRUNED on stale
# pre-checkpoint trust without re-running the verifier. The intended Phase-4 path is
# CHECKPOINTED -> ACTIVE (resume) -> VERIFIED.
_LEGAL_FROM_CHECKPOINTED: frozenset[BranchStatus] = frozenset({BranchStatus.ACTIVE})


class ProgramGraphError(Exception):
    """Raised on an illegal graph op or branch-status transition (fail loud)."""


def add_node(graph: ProgramGraph, node: ProgramNode) -> ProgramGraph:
    """Return a NEW graph with ``node`` appended; set the entry node when unset.

    The first node added to a graph with no ``entry_node_id`` becomes the entry
    node. Functional: the input ``graph`` is never mutated.
    """
    nodes = [*graph.nodes, node]
    entry = graph.entry_node_id if graph.entry_node_id is not None else node.id
    return graph.model_copy(update={"nodes": nodes, "entry_node_id": entry})


def next_node(graph: ProgramGraph, branch: BranchState) -> ProgramNode | None:
    """Resolve ``branch.expected_next`` to the matching ``ProgramNode``, or ``None``.

    The loop sets ``expected_next`` to drive the branch forward; if it is unset,
    there is no next node. A non-null ``expected_next`` that names no node in the
    graph is a bad invariant and fails loud (``ProgramGraphError``).
    """
    target = branch.expected_next
    if target is None:
        return None
    for node in graph.nodes:
        if node.id == target:
            return node
    raise ProgramGraphError(
        f"branch {branch.branch_id!r} expected_next={target!r} names no node in "
        f"graph (nodes: {[n.id for n in graph.nodes]})"
    )


def fork(parent: BranchState, *, branch_id: str) -> BranchState:
    """Return a NEW ACTIVE child branch carrying a COPIED slice of ``parent`` state.

    The child gets ``parent_id == parent.branch_id`` and a DEEP COPY of the
    parent's ``current_context_ref`` (immutable str, copied trivially),
    ``artifact_deps`` and ``cost_so_far`` so later mutation of the child never
    aliases back into the parent (SESSION-02 "parent_id + copied state"). The
    child starts ACTIVE with the parent's trust level reset to 0 (a fresh attempt
    earns its own trust).
    """
    if not branch_id:
        raise ProgramGraphError("fork requires a non-empty branch_id")
    return BranchState(
        branch_id=branch_id,
        parent_id=parent.branch_id,
        current_context_ref=parent.current_context_ref,
        artifact_deps=copy.deepcopy(parent.artifact_deps),
        cost_so_far=copy.deepcopy(parent.cost_so_far),
        status=BranchStatus.ACTIVE,
    )


def transition(branch: BranchState, to: BranchStatus) -> BranchState:
    """Return a NEW ``BranchState`` moved to status ``to``; fail loud if illegal.

    Legal moves are ``ACTIVE -> {VERIFIED, FAILED, PRUNED, CHECKPOINTED}`` and
    ``CHECKPOINTED -> ACTIVE`` (resume, Phase 4). Moving out of a terminal status
    (VERIFIED / FAILED / PRUNED) raises ``ProgramGraphError``; a CHECKPOINTED branch
    may ONLY resume to ACTIVE (no stale-trust shortcut to VERIFIED/FAILED/PRUNED —
    WR-01). A ``-> VERIFIED`` move additionally requires
    ``branch.trust_level >= _SOLVE_TRUST_BAR`` (D-04: VERIFIED is a real solve);
    otherwise it raises. Functional: the input ``branch`` is never mutated.
    """
    current = branch.status
    if current in _TERMINAL_STATUSES:
        raise ProgramGraphError(
            f"branch {branch.branch_id!r} is in terminal status {current.value!r}; "
            f"no transition to {to.value!r} is permitted"
        )
    if current is BranchStatus.ACTIVE and to not in _LEGAL_FROM_ACTIVE:
        raise ProgramGraphError(
            f"illegal transition {current.value!r} -> {to.value!r} for branch "
            f"{branch.branch_id!r}; legal: {sorted(s.value for s in _LEGAL_FROM_ACTIVE)}"
        )
    if current is BranchStatus.CHECKPOINTED and to not in _LEGAL_FROM_CHECKPOINTED:
        raise ProgramGraphError(
            f"branch {branch.branch_id!r} is CHECKPOINTED; only ACTIVE resume is legal, "
            f"not {to.value!r} (D-04: re-verify on resume, no stale-trust shortcut)"
        )
    if to is BranchStatus.VERIFIED and branch.trust_level < _SOLVE_TRUST_BAR:
        raise ProgramGraphError(
            f"cannot mark branch {branch.branch_id!r} VERIFIED at trust_level="
            f"{branch.trust_level} (< solve bar {_SOLVE_TRUST_BAR}); VERIFIED means a "
            f"real solve (D-04)"
        )
    logger.debug(
        "branch %s transition %s -> %s", branch.branch_id, current.value, to.value
    )
    return branch.model_copy(update={"status": to})
