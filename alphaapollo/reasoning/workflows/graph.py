# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Agent graph (#160 A4): a WRITTEN topology of heterogeneous agents.

Where A3's plan modes let a caller choose a *count* (N branches, N voters, or a
model-proposed task list executed under fixed caps), this module lets a caller
WRITE the topology: named nodes with their own role, model, system prompt, tool
grant and instruction, wired by ``depends_on`` edges. The unit of execution is one
agent turn, so a ``verifier`` is a real node of the DAG -- something that checks
the nodes it depends on -- rather than a step every branch carries internally.

The A3 invariant is unchanged and is what makes an untrusted (YAML- or
model-authored) graph safe to run:

* :func:`validate_graph` is a PURE function. It parses, checks, and returns a
  verdict; it never raises and never runs anything, so a rejected graph has zero
  side effects by construction.
* Branch ids are **code-minted** (``node-<position>`` in topological order). A
  node's proposed ``id`` is recorded as *data* in the audit payload and is never
  used as a ``branch_id``, because ``branch_id`` reaches the trajectory layout.
* The final answer is taken from the ONE node code designates as the answer node
  -- the synthesis node if the graph has one, otherwise the single terminal node
  that can produce an answer. A verifier never becomes the run's answer; its
  verdict is recorded against the node it checked.

Execution is sequential in topological order (no concurrency), each node seeded
with ``_branch_seed(seed, position)``, and each node's runtime is assembled by
``build.build_role_runtime`` -- the same backend / Environment / tool wiring
vanilla uses, with the node's own model / prompt / tool overrides applied.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.runtimes.agent_runtime import AgentResult, AgentTask
from alphaapollo.reasoning.workflows.build import (
    ToolBridgeFactory,
    ToolExecutorFactory,
    build_role_runtime,
)
from alphaapollo.reasoning.workflows.config import (
    AgentSpec,
    RetryPolicy,
    WorkflowConfig,
    config_digest,
)
from alphaapollo.reasoning.workflows.result import WorkflowResult

# Private imports on purpose: a graph node's answer must be extracted by the SAME
# rule vanilla uses (``_final_answer``) and its prompt must open with the SAME
# problem rendering (``_problem_text``), or a node's answer would be scoreable
# under different rules than a vanilla run's. ``VanillaWorkflow._report`` is reused
# so a verifier NODE writes byte-identical verification evidence to a verifier STEP.
from alphaapollo.reasoning.workflows.vanilla import (
    VanillaWorkflow,
    _final_answer,
    _problem_text,
    _Verdict,
    parse_verdict,
)
from alphaapollo.schema import (
    CandidateSubmission,
    ProblemView,
    ProvenanceRef,
    TrajectoryEvent,
    TrajectoryEventType,
    Verdict,
)

__all__ = [
    "AgentNode",
    "GraphOutcome",
    "GraphValidation",
    "run_agent_graph",
    "validate_graph",
]

# The roles a node may take. ``solver`` and ``synthesis`` both run a solver-style
# turn and can produce the run's answer; ``verifier`` runs a verifier-style turn and
# can never produce it.
ROLES = ("solver", "verifier", "synthesis")
_ANSWER_ROLES = frozenset({"solver", "synthesis"})
# A node of these roles consumes other nodes' work, so a graph in which one has no
# dependencies is a mistake, not a topology (it would verify or synthesize nothing).
_CONSUMER_ROLES = frozenset({"verifier", "synthesis"})
# Mirrors ToolConfig: the slice supports exactly one tool.
_KNOWN_TOOLS = frozenset({"python_code"})

_GRAPH_PROVENANCE = ProvenanceRef(id="reasoning.agent_graph", version="1")
BackendFactory = Callable[[int], GenerationBackend]

_SOLVER_NODE_INSTRUCTIONS = (
    "You are ONE agent in a multi-agent graph working on the problem above. Do only "
    "your own part -- other agents cover the rest -- and put your result in \\boxed{...}."
)
_VERIFIER_NODE_INSTRUCTIONS = (
    "You are the verifier agent of a multi-agent graph. Check the work of the agents "
    "you depend on, given below."
)
_VERIFIER_NODE_CLOSING = "Decide whether the final answer is correct and the reasoning is sound."
_SYNTHESIS_NODE_INSTRUCTIONS = (
    "You are the synthesis agent of a multi-agent graph. The results of the agents you "
    "depend on are given below. Reconcile disagreements, reuse whatever partial work is "
    "correct, and produce one final solution with the final answer in \\boxed{...}."
)
_UPSTREAM_HEADER = "Results from the agents you depend on:"
_CANDIDATE_HEADER = "Candidate work to check:"


@dataclass(frozen=True, slots=True)
class AgentNode:
    """One agent of a written topology: what it is, what it may use, what it needs.

    ``id`` is the author's name for the node and is used ONLY for the edges and for
    the audit record; the executed ``branch_id`` is minted by code. ``model``,
    ``system_prompt`` and ``tools`` override the role's config for this node alone;
    ``model``/``system_prompt`` of ``None`` inherit ``config.<role>``, and ``tools``
    is an explicit per-node grant (``()`` grants nothing). ``task`` is the node's
    instruction -- optional for a hand-written node whose role already says enough,
    required for a dynamically proposed one.
    """

    id: str
    role: str
    depends_on: tuple[str, ...] = ()
    model: str | None = None
    system_prompt: str | None = None
    tools: tuple[str, ...] | None = None
    task: str = ""
    # Bounded replay on FAIL. Never a graph edge -- see RetryPolicy in config.py.
    on_fail: RetryPolicy | None = None


def nodes_from_specs(specs: Sequence[AgentSpec]) -> tuple[AgentNode, ...]:
    """Lift the config layer's ``AgentSpec`` list into executable ``AgentNode``s.

    One copy on purpose. Every caller that wants to validate or draw a written
    topology needs this conversion, and a hand-rolled second copy silently drops
    whichever field was added to ``AgentSpec`` after it was written.
    """

    return tuple(
        AgentNode(
            id=spec.id,
            role=spec.role,
            depends_on=tuple(spec.depends_on),
            model=spec.model,
            system_prompt=spec.system_prompt,
            tools=None if spec.tools is None else tuple(spec.tools),
            task=spec.task,
            on_fail=spec.on_fail,
        )
        for spec in specs
    )


@dataclass(frozen=True, slots=True)
class GraphValidation:
    """The verdict on one proposed graph. Data only -- nothing has run yet.

    On acceptance ``nodes`` is the graph in a topological execution order (with ids
    stripped and duplicate edges removed) and ``errors`` is empty; on rejection
    ``nodes`` is empty and ``errors`` is the human-readable list handed back to the
    author (or to a repair attempt) and recorded for audit.
    """

    ok: bool
    nodes: tuple[AgentNode, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanModeOutcome:
    """Common shape consumed by batch reporting for multi-agent workflows."""

    plan_mode: str
    final_answer: str | None
    branch_results: tuple[WorkflowResult, ...]
    synthesis_result: WorkflowResult | None = None
    vote: dict[str, Any] | None = None
    planner_results: tuple[WorkflowResult, ...] = ()
    plan_audit: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class GraphOutcome(PlanModeOutcome):
    """A :class:`PlanModeOutcome` that also carries the executed topology.

    Extends A3's outcome rather than replacing it, so every existing consumer keeps
    working (``isinstance(outcome, PlanModeOutcome)`` holds). ``branch_results`` are
    the per-node results in topological order -- including the verifier nodes, whose
    ``final_answer`` is always ``None`` -- and ``graph`` is the validated node list in
    that same order, so ``graph[i]`` describes ``branch_results[i]``.
    """

    graph: tuple[AgentNode, ...] = ()


@dataclass(frozen=True, slots=True)
class _NodeRun:
    """One executed node: what code minted for it, and what the agent produced."""

    node: AgentNode
    position: int
    branch_id: str
    result: AgentResult
    answer: str | None
    verdict: _Verdict | None


def _branch_seed(seed: int | None, index: int) -> int | None:
    return None if seed is None else seed + index


def _depths(nodes: Sequence[AgentNode]) -> dict[str, int]:
    depths: dict[str, int] = {}
    for node in nodes:
        depths[node.id] = 1 + max((depths[dep] for dep in node.depends_on), default=0)
    return depths


def _topological_order(
    nodes: Sequence[AgentNode],
) -> tuple[list[AgentNode], list[str]]:
    by_id = {node.id: node for node in nodes}
    remaining = {node.id: len(node.depends_on) for node in nodes}
    dependents: dict[str, list[str]] = {node.id: [] for node in nodes}
    for node in nodes:
        for dependency in node.depends_on:
            dependents[dependency].append(node.id)
    ready = [node.id for node in nodes if remaining[node.id] == 0]
    ordered: list[AgentNode] = []
    while ready:
        current = ready.pop(0)
        ordered.append(by_id[current])
        for dependent in dependents[current]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                ready.append(dependent)
    placed = {node.id for node in ordered}
    return ordered, [node.id for node in nodes if node.id not in placed]


def _emit_plan_decision(
    store: TrajectoryStore,
    session_id: str,
    *,
    plan_mode: str,
    payload: dict[str, Any],
) -> None:
    store.append(
        TrajectoryEvent(
            type=TrajectoryEventType.PROBLEM_DECOMPOSED,
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            branch_id="plan",
            timestamp=datetime.now(timezone.utc),
            payload=TrajectoryStore.stamp_payload(
                {"workflow_mode": plan_mode, **payload}, source_flags=[]
            ),
            provenance=_GRAPH_PROVENANCE,
            artifact_refs=[],
        )
    )


def validate_graph(
    nodes: Sequence[AgentNode], *, max_agents: int, max_depth: int
) -> GraphValidation:
    """Validate a written agent graph. Pure: parses and judges, never executes.

    Generalizes A3's ``validate_plan`` from a task list to a heterogeneous graph.
    The checks, in order -- each stage returns as soon as it finds anything, so the
    errors handed back are the *first* coherent reason rather than a cascade:

    1. a non-empty sequence of :class:`AgentNode`;
    2. ``len(nodes) <= max_agents`` -- checked on the raw entries, before a single
       node is interpreted, so the count cap cannot be talked around;
    3. per-node shape: non-empty ``id``, a known ``role``, ``depends_on`` a sequence
       of non-empty id strings, ``tools`` a sequence of known tool names;
    4. unique ids, no self-dependency, every ``depends_on`` a known id;
    5. acyclicity, by Kahn topological sort (the sort's output is also the execution
       order, first-declared first among ready nodes, so it is deterministic);
    6. dependency depth ``<= max_depth``, a node with no dependencies having depth 1;
    7. the answer rule: a ``verifier``/``synthesis`` node must depend on something; a
       ``synthesis`` node must be unique and a sink (nothing depends on it); and the
       graph must have exactly ONE terminal node that can produce an answer.

    That last rule is what makes the run's answer well defined. "Terminal" is judged
    over the answer-producing nodes only, so ``solver -> verifier`` is a valid graph
    whose answer is the solver's (the verifier is a leaf that checks it, not a leaf
    that answers). Two independent solvers and no synthesis node is NOT valid: there
    would be two candidate answers and no code-owned rule to choose between them.

    Never raises and never partially accepts. ``max_agents`` / ``max_depth`` come
    from code (the config), never from the graph being validated.
    """

    try:
        entries = list(nodes)
    except TypeError:
        return GraphValidation(ok=False, errors=("graph must be a sequence of agent nodes",))
    if not entries:
        return GraphValidation(ok=False, errors=("graph must contain at least one agent node",))
    if len(entries) > max_agents:
        return GraphValidation(
            ok=False,
            errors=(f"graph declares {len(entries)} agents but at most {max_agents} are allowed",),
        )

    normalized, shape_errors = _normalized_nodes(entries)
    if shape_errors:
        return GraphValidation(ok=False, errors=tuple(shape_errors))
    reference_errors = _reference_errors(normalized)
    if reference_errors:
        return GraphValidation(ok=False, errors=tuple(reference_errors))

    ordered, unresolved = _topological_order(normalized)
    if unresolved:
        return GraphValidation(
            ok=False,
            errors=(f"graph has a dependency cycle among nodes {sorted(unresolved)}",),
        )
    deepest = max(_depths(ordered).values())
    if deepest > max_depth:
        return GraphValidation(
            ok=False,
            errors=(
                f"graph has a dependency chain of depth {deepest} but at most "
                f"{max_depth} is allowed",
            ),
        )
    answer_errors = _answer_errors(ordered)
    if answer_errors:
        return GraphValidation(ok=False, errors=tuple(answer_errors))
    return GraphValidation(ok=True, nodes=tuple(ordered))


def run_agent_graph(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    nodes: Sequence[AgentNode],
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    max_agents: int | None = None,
    max_depth: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> GraphOutcome:
    """Execute a written agent graph: one agent turn per node, sequential, in order.

    The graph is validated first (against ``max_agents`` / ``max_depth``, defaulting
    to the config's ``dynamic_max_*`` caps) and an invalid graph raises ``ValueError``
    with the validator's reasons -- fail-loud, because a written topology is a config
    error, not a model output to degrade around. Nothing has run at that point.

    Each node then runs as ONE turn of its role under the code-minted branch id
    ``node-<position>`` and the code-minted seed ``_branch_seed(seed, position)``:

    * ``solver`` / ``synthesis`` -- a solver turn; its answer is extracted with the
      same helper vanilla uses. A synthesis node's prompt frames its dependencies as
      results to combine.
    * ``verifier`` -- a verifier turn over its dependencies' work, its text parsed by
      ``parse_verdict``. The verdict is recorded on the node's own branch AND against
      the nodes it checked (``branch_results[i].verdict``), and its ``final_answer``
      is forced to ``None`` so a verifier can never silently become the run's answer.

    A node's prompt shows ONLY its own dependencies' outputs, so the edges are the
    real information flow rather than a diagram. The run's ``final_answer`` is the
    answer node's -- synthesis when present, else the single answer-producing
    terminal, fixed by :func:`validate_graph` before anything ran.

    ``solver_backend_factory`` / ``verifier_backend_factory`` are indexed by node
    *position* (not by a per-role counter), so a test can address every node.
    """

    validation = validate_graph(
        nodes,
        max_agents=config.workflow.max_agents if max_agents is None else max_agents,
        max_depth=config.workflow.max_depth if max_depth is None else max_depth,
    )
    if not validation.ok:
        raise ValueError("invalid agent graph: " + "; ".join(validation.errors))

    ordered = validation.nodes
    depths = _depths(ordered)
    answer_node = _answer_node(ordered)
    assert answer_node is not None  # validate_graph rejects a graph without one
    branch_ids = {node.id: f"node-{position}" for position, node in enumerate(ordered)}

    audit: dict[str, Any] = {
        "topology": "agent_graph",
        "n_nodes": len(ordered),
        "max_agents": config.workflow.max_agents if max_agents is None else max_agents,
        "max_depth": config.workflow.max_depth if max_depth is None else max_depth,
        "answer_node": answer_node.id,
        "answer_branch_id": branch_ids[answer_node.id],
        # Branch ids are code-minted (``node-<position>``), never the author's id
        # string: a graph is untrusted input and branch_id reaches the trajectory
        # layout. The proposed id is recorded here instead, where it is data.
        "nodes": [
            {
                "branch_id": branch_ids[node.id],
                "id": node.id,
                "role": node.role,
                "depends_on": list(node.depends_on),
                "depth": depths[node.id],
                "model": _resolved_model(config, node),
                "tools": None if node.tools is None else list(node.tools),
                "system_prompt_override": node.system_prompt is not None,
            }
            for node in ordered
        ],
        "edges": [[dep, node.id] for node in ordered for dep in node.depends_on],
        "retry_policies": [
            {
                "verifier": node.id,
                "retry": list(node.on_fail.retry),
                "max_iterations": node.on_fail.max_iterations,
            }
            for node in ordered
            if node.on_fail is not None
        ],
        "decided_by": "code",
    }
    # Emitted before the first node runs, so the authorized topology is on record even
    # if a later node crashes: what ran is not how we learn what was allowed to run.
    # The recorded mode is the CONFIG's mode, not a private name for this executor.
    # A reader filtering trajectories by the plan_mode they wrote in the YAML must
    # find them; "graph" would have been a second vocabulary for the same thing.
    _emit_plan_decision(store, session_id, plan_mode=config.workflow.mode, payload=dict(audit))

    positions = {node.id: index for index, node in enumerate(ordered)}

    def run_one(node: AgentNode, runs: dict[str, _NodeRun], attempt: int) -> _NodeRun:
        position = positions[node.id]
        # Attempt 0 keeps the plain ``node-<position>`` id, so a graph that never
        # retries is byte-identical to one written before on_fail existed. A replay
        # gets its own suffixed branch, never an overwrite: the superseded attempt
        # stays in the trajectory, which is the point of recording it at all.
        branch_id = branch_ids[node.id] if attempt == 0 else f"{branch_ids[node.id]}~{attempt}"
        return _run_node(
            config,
            problem,
            node=node,
            position=position,
            branch_id=branch_id,
            # Topological order guarantees every dependency already ran.
            upstream=[runs[dep] for dep in node.depends_on],
            condition=condition,
            session_id=session_id,
            store=store,
            # Distinct per attempt as well as per node: replaying with the identical
            # seed against a sampling backend would re-roll the same transcript and
            # the retry would be theatre.
            seed=_branch_seed(seed, position + attempt * len(ordered)),
            solver_backend_factory=solver_backend_factory,
            verifier_backend_factory=verifier_backend_factory,
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            feedback=_retry_feedback(runs, node, attempt),
        )

    runs: dict[str, _NodeRun] = {}
    retries: list[dict[str, Any]] = []
    for node in ordered:
        runs[node.id] = run_one(node, runs, 0)
        policy = node.on_fail
        if policy is None:
            continue
        # Bounded replay, held by code: the verifier asks, the cap decides. Everything
        # between the retry targets and this verifier re-runs, in topological order,
        # so a re-solved node is never checked against a stale downstream result.
        replay = _replay_set(node, policy, ordered)
        for attempt in range(1, policy.max_iterations + 1):
            verdict = runs[node.id].verdict
            if verdict is None or verdict.verdict is not Verdict.FAIL:
                break
            record = {
                "verifier": node.id,
                "attempt": attempt,
                "max_iterations": policy.max_iterations,
                "replayed": [n.id for n in replay],
                "feedback": list(verdict.feedback),
            }
            retries.append(record)
            # On the record BEFORE the replay runs, like the plan decision itself: a
            # reader must see that a verdict sent work back, not infer it from
            # duplicate branch ids.
            _emit_plan_decision(
                store,
                session_id,
                plan_mode=config.workflow.mode,
                payload={"step": "retry", **record},
            )
            for target in replay:
                runs[target.id] = run_one(target, runs, attempt)

    if retries:
        audit["retries"] = retries
    # A run that spent every retry and never passed still produces an answer -- that is
    # the documented degrade, not a crash. But it must not be indistinguishable from one
    # that passed first time: without this the eval row for four failed attempts reads
    # exactly like a clean solve, and any solve-rate over static graphs is optimistic by
    # however often that happens.
    exhausted = sorted(
        node.id
        for node in ordered
        if node.on_fail is not None
        and (runs[node.id].verdict is not None)
        and runs[node.id].verdict.verdict is Verdict.FAIL
    )
    if exhausted:
        audit["retries_exhausted"] = exhausted
    digest = config_digest(config)
    location = str(store.trajectory_ref().location)
    results = tuple(
        _node_result(runs[node.id], ordered, runs, condition, session_id, digest, location)
        for node in ordered
    )
    answer_run = runs[answer_node.id]
    _emit_graph_summary(
        store,
        session_id,
        plan_mode=config.workflow.mode,
        audit=audit,
        runs=[runs[n.id] for n in ordered],
    )
    return GraphOutcome(
        plan_mode=config.workflow.mode,
        final_answer=answer_run.answer,
        branch_results=results,
        synthesis_result=(
            results[answer_run.position] if answer_node.role == "synthesis" else None
        ),
        plan_audit=audit,
        graph=ordered,
    )


# ------------------------------------------------------------------- validation


def _normalized_nodes(entries: Sequence[Any]) -> tuple[list[AgentNode], list[str]]:
    """Interpret raw entries as nodes, collecting every shape error (not just the first)."""

    nodes: list[AgentNode] = []
    errors: list[str] = []
    for position, entry in enumerate(entries):
        where = f"node {position}"
        if not isinstance(entry, AgentNode):
            errors.append(f"{where}: must be an AgentNode, got {_type_name(entry)}")
            continue
        well_formed = True
        if not _nonempty_str(entry.id):
            errors.append(f"{where}: 'id' must be a non-empty string")
            well_formed = False
        if entry.role not in ROLES:
            errors.append(f"{where}: unknown role {entry.role!r}; expected one of {list(ROLES)}")
            well_formed = False
        depends_on = entry.depends_on
        if not isinstance(depends_on, (list, tuple)) or not all(
            _nonempty_str(dep) for dep in depends_on
        ):
            errors.append(f"{where}: 'depends_on' must be a list of node id strings")
            well_formed = False
        # None is "inherit the role's grant", not a malformed value; only an explicit
        # list is checked against the tool vocabulary.
        tools = entry.tools
        if tools is not None and (
            not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) for t in tools)
        ):
            errors.append(f"{where}: 'tools' must be a list of tool name strings")
            well_formed = False
        elif tools is not None and any(tool not in _KNOWN_TOOLS for tool in tools):
            unknown = sorted({tool for tool in tools if tool not in _KNOWN_TOOLS})
            errors.append(f"{where}: unknown tool(s) {unknown}; supported: {sorted(_KNOWN_TOOLS)}")
            well_formed = False
        if not isinstance(entry.task, str):
            errors.append(f"{where}: 'task' must be a string")
            well_formed = False
        if not well_formed:
            continue
        nodes.append(
            replace(
                entry,
                id=entry.id.strip(),
                # Dedupe: a repeated edge is inert to meaning but would corrupt the
                # in-degree counting the cycle check relies on.
                depends_on=_dedupe(dep.strip() for dep in depends_on),
                tools=None if tools is None else tuple(tools),
            )
        )
    return nodes, errors


def _reference_errors(nodes: Sequence[AgentNode]) -> list[str]:
    errors: list[str] = []
    known: set[str] = set()
    duplicated: list[str] = []
    for node in nodes:
        if node.id in known and node.id not in duplicated:
            duplicated.append(node.id)
        known.add(node.id)
    errors.extend(f"duplicate node id {name!r}; ids must be unique" for name in duplicated)
    for node in nodes:
        for dep in node.depends_on:
            if dep == node.id:
                errors.append(f"node {node.id!r} depends on itself")
            elif dep not in known:
                errors.append(f"node {node.id!r} depends on unknown id {dep!r}")
    return errors


def _answer_errors(nodes: Sequence[AgentNode]) -> list[str]:
    """The rules that make ONE node the run's answer (and a consumer node meaningful)."""

    errors: list[str] = []
    for node in nodes:
        if node.role in _CONSUMER_ROLES and not node.depends_on:
            errors.append(
                f"node {node.id!r} has role {node.role!r} but depends on nothing; "
                "it would have no work to consume"
            )
    synthesis = [node for node in nodes if node.role == "synthesis"]
    if len(synthesis) > 1:
        errors.append(
            f"graph declares {len(synthesis)} synthesis nodes "
            f"{[node.id for node in synthesis]}; at most one is allowed"
        )
    for node in synthesis:
        dependents = sorted(other.id for other in nodes if node.id in other.depends_on)
        if dependents:
            errors.append(
                f"synthesis node {node.id!r} must be a sink, but {dependents} depend on it"
            )
    if errors:
        return errors

    terminals = _answer_terminals(nodes)
    if not terminals:
        errors.append(
            "graph has no terminal node that can produce an answer; "
            "add a solver or synthesis node that nothing else consumes"
        )
    elif not synthesis and len(terminals) > 1:
        errors.append(
            f"graph has {len(terminals)} terminal answer nodes "
            f"{[node.id for node in terminals]}; add one synthesis node depending on them"
        )
    if errors:
        return errors

    # Terminality is not enough once a synthesis node exists: it suspends the
    # one-terminal rule, so a solver whose output reaches nothing would run, bill a
    # full agent turn, and be discarded in silence. Reachability is the real rule.
    #
    # Verifiers are exempt: a verifier's product is its verdict, which the trajectory
    # records whether or not a downstream node reads it, so a check that only wants to
    # be on the record is a legitimate shape rather than wasted work.
    answer = terminals[0] if not synthesis else synthesis[0]
    consumers: dict[str, list[str]] = {node.id: [] for node in nodes}
    for node in nodes:
        for dep in node.depends_on:
            if dep in consumers:
                consumers[dep].append(node.id)
    reaching = {answer.id}
    frontier = [answer.id]
    while frontier:
        frontier.pop()
        for node_id, downstream in consumers.items():
            if node_id not in reaching and any(d in reaching for d in downstream):
                reaching.add(node_id)
                frontier.append(node_id)
    for node in nodes:
        policy = getattr(node, "on_fail", None)
        if policy is None:
            continue
        unknown = sorted(set(policy.retry) - {other.id for other in nodes})
        if unknown:
            errors.append(f"node {node.id!r}: on_fail.retry names unknown node(s) {unknown}")
            continue
        # Replaying a node the verifier does not depend on would re-run work whose
        # result this verdict never saw -- a back-edge to somewhere it was never.
        ancestors = _ancestors(node.id, nodes)
        outside = sorted(set(policy.retry) - ancestors)
        if outside:
            errors.append(
                f"node {node.id!r}: on_fail.retry names {outside}, which this verifier "
                "does not depend on (directly or transitively); it can only replay its "
                "own upstream work"
            )
    orphans = sorted(
        node.id for node in nodes if node.role in _ANSWER_ROLES and node.id not in reaching
    )
    if orphans:
        errors.append(
            f"node(s) {orphans} produce work that reaches the answer node "
            f"{answer.id!r} through no path; they would run and be discarded"
        )
    return errors


def _replay_set(
    verifier: AgentNode, policy: RetryPolicy, ordered: Sequence[AgentNode]
) -> list[AgentNode]:
    """The nodes a FAILing verifier re-runs, in topological order.

    Everything on a path FROM a retry target TO this verifier, and the verifier
    itself. Two boundaries matter and both are easy to get wrong:

    * Re-solving a target while leaving the nodes between it and the verifier stale
      would have the verifier check a fresh answer against results derived from the
      old one.
    * Nodes DOWNSTREAM of the verifier are excluded even when they depend on a
      target. They have not run yet -- the verifier sits earlier in topological
      order -- so the outer loop reaches them once, after the retries settle, and
      they read the final version. Replaying them here would run them repeatedly and
      still leave the outer run to overwrite it.
    """

    targets = set(policy.retry)
    descendants = set(targets)
    for node in ordered:  # topological: a node's deps are already decided
        if any(dep in descendants for dep in node.depends_on):
            descendants.add(node.id)
    reaching_verifier = _ancestors(verifier.id, ordered) | {verifier.id}
    selected = descendants & reaching_verifier
    return [node for node in ordered if node.id in selected]


def _retry_feedback(runs: dict[str, _NodeRun], node: AgentNode, attempt: int) -> tuple[str, ...]:
    """Why this node is running again: the verdict that sent it back.

    Empty on the first attempt, and empty for a node no verifier asked to replay --
    a replayed node that got no reason would just re-roll the same work.
    """

    if attempt == 0:
        return ()
    for run in runs.values():
        policy = run.node.on_fail
        if policy is None or run.verdict is None:
            continue
        if node.id in policy.retry or node.id == run.node.id:
            return tuple(run.verdict.feedback)
    return ()


def _ancestors(node_id: str, nodes: Sequence[AgentNode]) -> set[str]:
    """Every node whose output can reach ``node_id`` along the edges."""

    by_id = {node.id: node for node in nodes}
    seen: set[str] = set()
    frontier = list(by_id[node_id].depends_on) if node_id in by_id else []
    while frontier:
        current = frontier.pop()
        if current in seen or current not in by_id:
            continue
        seen.add(current)
        frontier.extend(by_id[current].depends_on)
    return seen


def _answer_terminals(nodes: Sequence[AgentNode]) -> list[AgentNode]:
    """Answer-producing nodes that no other answer-producing node consumes.

    Verifier nodes are ignored here on purpose: a verifier consumes work without
    replacing it, so ``solver -> verifier`` leaves the solver terminal *as the
    answer* and the verifier terminal as a judgment about it.
    """

    consumed = {dep for node in nodes if node.role in _ANSWER_ROLES for dep in node.depends_on}
    return [node for node in nodes if node.role in _ANSWER_ROLES and node.id not in consumed]


def _answer_node(nodes: Sequence[AgentNode]) -> AgentNode | None:
    """The one node whose answer is the run's answer, or ``None`` if undecidable."""

    for node in nodes:
        if node.role == "synthesis":
            return node
    terminals = _answer_terminals(nodes)
    return terminals[0] if len(terminals) == 1 else None


def _dedupe(values: Any) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return tuple(seen)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _type_name(value: Any) -> str:
    return "null" if value is None else type(value).__name__


# -------------------------------------------------------------------- execution


def _run_node(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    node: AgentNode,
    position: int,
    branch_id: str,
    upstream: Sequence[_NodeRun],
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None,
    solver_backend_factory: BackendFactory | None,
    verifier_backend_factory: BackendFactory | None,
    tool_executor_factory: ToolExecutorFactory | None,
    tool_bridge_factory: ToolBridgeFactory | None,
    feedback: tuple[str, ...] = (),
) -> _NodeRun:
    """Run ONE node: assemble its runtime, prompt it, record it.

    ``feedback`` is the verdict that sent this node back, on a replay. Empty on a
    first attempt, so the prompt of a graph that never retries is unchanged.
    """

    role = "verifier" if node.role == "verifier" else "solver"
    factory = verifier_backend_factory if role == "verifier" else solver_backend_factory
    assembled = build_role_runtime(
        config,
        role=role,
        condition=condition,
        session_id=session_id,
        store=store,
        branch_id=branch_id,
        seed=seed,
        backend=None if factory is None else factory(position),
        model=node.model,
        system_prompt=node.system_prompt,
        tools=node.tools,
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
    )
    prompt = _node_prompt(problem, node, upstream)
    if feedback:
        reasons = "\n".join(f"- {item}" for item in feedback)
        prompt += (
            "\n\nA verifier REJECTED the previous attempt at this step for the "
            f"following reasons:\n{reasons}\n"
            "Address them specifically. If a reason is mistaken, say why rather than "
            "silently repeating the earlier work."
        )
    # Recorded BEFORE the call, so a node that crashes still leaves the exact prompt
    # and the exact resolved per-node config it was given.
    _emit(
        store,
        session_id,
        branch_id,
        TrajectoryEventType.PROBLEM_UNDERSTOOD,
        {
            "statement": prompt,
            "constraints": list(problem.constraints),
            "domain": problem.domain.value,
            "condition": condition,
            "config_digest": config_digest(config),
            "agent": {
                "node_id": node.id,
                "role": node.role,
                "depends_on": list(node.depends_on),
                "model": _resolved_model(config, node),
                "system_prompt": assembled.system_prompt,
                "tools": None if node.tools is None else list(node.tools),
                "has_tools": assembled.has_tools,
                "seed": seed,
            },
        },
    )
    result = assembled.runtime.run(
        AgentTask(
            system=assembled.system_prompt,
            prompt=prompt,
            metadata={
                "role": role,
                "session_id": session_id,
                "round": 0,
                "node_id": node.id,
                "branch_id": branch_id,
            },
        )
    )

    verdict: _Verdict | None = None
    answer: str | None = None
    if node.role == "verifier":
        verdict = parse_verdict(result.final_text)
    else:
        answer = _final_answer(result.final_text, result.termination_reason)

    _emit_model_turns(store, session_id, branch_id, role, result)
    if not assembled.env_records_tools:
        _emit_tool_events(store, session_id, branch_id, role, result)
    if verdict is not None:
        _emit_verdict(store, session_id, branch_id, node, verdict, result, upstream)
    else:
        _emit_candidate(store, session_id, branch_id, node, problem, result, answer)
    return _NodeRun(
        node=node,
        position=position,
        branch_id=branch_id,
        result=result,
        answer=answer,
        verdict=verdict,
    )


def _node_prompt(problem: ProblemView, node: AgentNode, upstream: Sequence[_NodeRun]) -> str:
    """Assemble a node's prompt: the problem, its role framing, its task, its inputs.

    A node sees exactly its own dependencies -- nothing from a sibling it does not
    depend on -- so the declared edges ARE the information flow.
    """

    if node.role == "verifier":
        header, closing = _VERIFIER_NODE_INSTRUCTIONS, _VERIFIER_NODE_CLOSING
    elif node.role == "synthesis":
        header, closing = _SYNTHESIS_NODE_INSTRUCTIONS, ""
    else:
        header, closing = _SOLVER_NODE_INSTRUCTIONS, ""

    parts = [_problem_text(problem), "", header]
    if node.task.strip():
        parts += ["", f"Your task: {node.task.strip()}"]
    if upstream:
        parts += ["", _CANDIDATE_HEADER if node.role == "verifier" else _UPSTREAM_HEADER]
        for run in upstream:
            answer = run.answer if run.answer else "(no extractable answer)"
            parts.append(
                f"--- Agent {run.node.id} ({run.node.role}; final answer: {answer}) ---\n"
                f"{run.result.final_text.strip() or '(empty)'}"
            )
    if closing:
        parts += ["", closing]
    return "\n".join(parts)


def _node_result(
    run: _NodeRun,
    nodes: Sequence[AgentNode],
    runs: dict[str, _NodeRun],
    condition: str,
    session_id: str,
    digest: str,
    location: str,
) -> WorkflowResult:
    """Project one executed node into the stable ``WorkflowResult`` shape.

    ``verdict`` is the node's *own* judgment record: a verifier node reports its own
    verdict, an answer-producing node reports the combined verdict of the verifier
    nodes that directly depend on it, and ``"none"`` means nothing checked it. That
    is what makes a verifier a real DAG node -- its FAIL lands on the node it
    checked instead of terminating a branch from the inside.
    """

    is_verifier = run.node.role == "verifier"
    if is_verifier:
        assert run.verdict is not None
        verdict = run.verdict.verdict.value
    else:
        verdicts = [
            runs[node.id].verdict
            for node in nodes
            if node.role == "verifier" and run.node.id in node.depends_on
        ]
        if not verdicts:
            verdict = "none"
        elif all(item is not None and item.verdict is Verdict.PASS for item in verdicts):
            verdict = Verdict.PASS.value
        else:
            verdict = Verdict.FAIL.value
    return WorkflowResult(
        session_id=session_id,
        condition=condition,
        # A verifier's own text is never an answer, even when it happens to contain a
        # boxed number: only answer-producing nodes can be scored.
        final_answer=run.answer,
        final_solution=run.result.final_text,
        verdict=verdict,
        verifier_passed=verdict == Verdict.PASS.value,
        rounds=1,  # one agent turn per node: the graph, not the node, is the loop
        termination_reason=run.result.termination_reason,
        usage=run.result.usage,
        solver_tool_calls=0 if is_verifier else run.result.tool_calls,
        verifier_tool_calls=run.result.tool_calls if is_verifier else 0,
        solver_tool_failures=0 if is_verifier else run.result.tool_failures,
        verifier_tool_failures=run.result.tool_failures if is_verifier else 0,
        solver_python_tool_failures=0 if is_verifier else run.result.python_tool_failures,
        verifier_python_tool_failures=run.result.python_tool_failures if is_verifier else 0,
        solver_python_tool_repairs=0 if is_verifier else run.result.python_tool_repairs,
        verifier_python_tool_repairs=run.result.python_tool_repairs if is_verifier else 0,
        trajectory_location=location,
        config_digest=digest,
    )


def _resolved_model(config: WorkflowConfig, node: AgentNode) -> str:
    role_config = config.verifier if node.role == "verifier" else config.solver
    return node.model or role_config.model


# ------------------------------------------------------------------------ audit


def _emit(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    event_type: TrajectoryEventType,
    payload: dict[str, Any],
    *,
    artifacts: list | None = None,
) -> None:
    store.append(
        TrajectoryEvent(
            type=event_type,
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            branch_id=branch_id,
            timestamp=datetime.now(timezone.utc),
            payload=TrajectoryStore.stamp_payload(payload, source_flags=[]),
            provenance=_GRAPH_PROVENANCE,
            artifact_refs=artifacts or [],
        )
    )


def _emit_candidate(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    node: AgentNode,
    problem: ProblemView,
    result: AgentResult,
    answer: str | None,
) -> None:
    candidate = CandidateSubmission(
        candidate_id=f"{session_id}-{branch_id}-r0",
        session_id=session_id,
        branch_id=branch_id,
        round=0,
        answer_text=result.final_text.strip() or "(empty)",
        declared_format="boxed" if answer is not None else None,
        parent_candidate_id=None,
        problem_view=problem,
    )
    ref = store.put_blob(
        candidate.model_dump_json().encode("utf-8"),
        type_="application/vnd.alphaapollo.candidate+json",
        created_by="reasoning.agent_graph",
        provenance=_GRAPH_PROVENANCE,
    )
    _emit(
        store,
        session_id,
        branch_id,
        TrajectoryEventType.HYPOTHESIS_CREATED,
        {
            "candidate_id": candidate.candidate_id,
            "parent_candidate_id": None,
            "round": 0,
            "candidate_ref": ref.model_dump(mode="json"),
            "termination_reason": result.termination_reason,
            "tool_calls": result.tool_calls,
            "node_id": node.id,
            "role": node.role,
            "final_answer": answer,
        },
        artifacts=[ref],
    )


def _emit_verdict(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    node: AgentNode,
    verdict: _Verdict,
    result: AgentResult,
    upstream: Sequence[_NodeRun],
) -> None:
    # Reuse vanilla's report builder so a verifier NODE's evidence is byte-identical
    # to a verifier STEP's: same non-certifying WEAK-layer report, same failure codes.
    report = VanillaWorkflow._report(verdict)
    ref = store.put_blob(
        report.model_dump_json().encode("utf-8"),
        type_="application/vnd.alphaapollo.verification-report+json",
        created_by="reasoning.agent_graph",
        provenance=_GRAPH_PROVENANCE,
    )
    _emit(
        store,
        session_id,
        branch_id,
        (
            TrajectoryEventType.VERIFIER_PASSED
            if verdict.verdict is Verdict.PASS
            else TrajectoryEventType.VERIFIER_FAILED
        ),
        {
            "round": 0,
            "verdict": verdict.verdict.value,
            "feedback": list(verdict.feedback),
            "report_ref": ref.model_dump(mode="json"),
            "tool_calls": result.tool_calls,
            "node_id": node.id,
            # Which nodes this verdict is ABOUT -- a verifier is a node here, so the
            # thing it judged has to be named rather than implied by the branch.
            "checked": [run.node.id for run in upstream],
            "checked_branches": [run.branch_id for run in upstream],
        },
        artifacts=[ref],
    )


def _emit_model_turns(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    role: str,
    result: AgentResult,
) -> None:
    """Persist every model turn as an EVIDENCE_ADDED event (vanilla's capture shape)."""

    for turn in result.turns:
        interaction = {
            "role": role,
            "round": 0,
            "turn": turn.index,
            "model_input": [dict(message) for message in turn.model_input],
            "model_output": turn.model_output,
            "finish_reason": turn.finish_reason,
            "usage": {
                "prompt_tokens": turn.usage.prompt_tokens,
                "completion_tokens": turn.usage.completion_tokens,
            },
            "tool": (
                None
                if turn.tool is None
                else {
                    "request": dict(turn.tool.request),
                    "response": dict(turn.tool.response) if turn.tool.response else None,
                    "ok": turn.tool.ok,
                    "error": turn.tool.error,
                }
            ),
        }
        blob = store.put_blob(
            json.dumps(interaction, ensure_ascii=False).encode("utf-8"),
            type_="application/vnd.alphaapollo.model-interaction+json",
            created_by="reasoning.agent_graph",
            provenance=_GRAPH_PROVENANCE,
        )
        _emit(
            store,
            session_id,
            branch_id,
            TrajectoryEventType.EVIDENCE_ADDED,
            {
                "role": role,
                "round": 0,
                "turn": turn.index,
                "capture_kind": "model_interaction",
                "finish_reason": turn.finish_reason,
                "prompt_tokens": turn.usage.prompt_tokens,
                "completion_tokens": turn.usage.completion_tokens,
                "has_tool_call": turn.tool is not None,
                "interaction_ref": blob.model_dump(mode="json"),
            },
            artifacts=[blob],
        )


def _emit_tool_events(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    role: str,
    result: AgentResult,
) -> None:
    for turn in result.turns:
        if turn.tool is None:
            continue
        _emit(
            store,
            session_id,
            branch_id,
            (TrajectoryEventType.TOOL_CALLED if turn.tool.ok else TrajectoryEventType.TOOL_FAILED),
            {
                "role": role,
                "round": 0,
                "turn": turn.index,
                "request": dict(turn.tool.request),
                "response": dict(turn.tool.response) if turn.tool.response else None,
                "error": turn.tool.error,
            },
        )


def _emit_graph_summary(
    store: TrajectoryStore,
    session_id: str,
    *,
    plan_mode: str,
    audit: dict[str, Any],
    runs: Sequence[_NodeRun],
) -> None:
    """Close the ``plan`` branch with what each node produced.

    Typed SOLUTION_PACKAGED (not a second PROBLEM_DECOMPOSED: the topology was
    decided exactly once) so a reader can compare the authorized graph with the
    executed one on the same branch.
    """

    _emit(
        store,
        session_id,
        "plan",
        TrajectoryEventType.SOLUTION_PACKAGED,
        {
            # The config's own mode, matching the decision event. A summary tagged
            # with a private executor name would be invisible to a reader filtering
            # trajectories by the plan_mode they wrote in their YAML.
            "plan_mode": plan_mode,
            "answer_node": audit["answer_node"],
            "answer_branch_id": audit["answer_branch_id"],
            "final_answer": next(
                (run.answer for run in runs if run.branch_id == audit["answer_branch_id"]), None
            ),
            "nodes": [
                {
                    "branch_id": run.branch_id,
                    "id": run.node.id,
                    "role": run.node.role,
                    "final_answer": run.answer,
                    "verdict": None if run.verdict is None else run.verdict.verdict.value,
                    "termination_reason": run.result.termination_reason,
                }
                for run in runs
            ],
            "note": "non-certifying: LLM verifier nodes, no FP=0 certification",
        },
    )
