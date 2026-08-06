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

"""Plan modes (#160): code-owned multi-branch topologies over VanillaWorkflow.

Design invariant: **the model proposes content, code owns structure.** Nothing a
model emits can change how many branches run, whether synthesis runs, or how the
final answer is combined.

* ``template``: a fixed N-branch topology (N = ``len(config.template_angles)``).
  Each branch is one ordinary VanillaWorkflow run whose *problem text* is
  specialized with the branch's angle (the system prompt and its condition-matched
  tool suffix are deliberately left untouched, so tool semantics per condition are
  identical to vanilla). Then exactly ONE synthesis step -- a final solver-style
  VanillaWorkflow run with ``max_rounds=1`` whose problem text carries the branch
  results -- produces the combined answer.
* ``consensus``: N (= ``config.consensus_n``) fully independent VanillaWorkflow
  runs -- no shared reasoning state, each under its own ``branch_id`` -- combined
  by the deterministic :func:`majority_vote`. No LLM judge. Ties break to the
  lowest branch index; abstentions (``None``/empty answers) never vote; if every
  branch abstains there is no answer.
* ``dynamic``: the model **proposes** a plan as data (JSON tasks with ids and
  ``depends_on`` edges) and **code validates and executes it**. :func:`validate_plan`
  is a pure function -- it parses, checks the caps, the references, and acyclicity,
  and returns a verdict; it never runs anything. A rejected plan therefore has zero
  side effects by construction: the model gets its errors back for exactly ONE repair
  attempt, and if the repair is also rejected the run degrades to a single plain
  vanilla run. The model can propose "spawn 50 agents" all it likes; what runs is
  what ``config.dynamic_max_agents`` / ``dynamic_max_depth`` allow, or nothing.

All runners reuse ``build_vanilla_workflow`` (the composition root) per branch,
so backends, environments, prompts, and trajectory capture are byte-for-byte the
vanilla machinery; only the code-owned topology around it differs.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.answers import answers_equivalent, normalize_final_answer
from alphaapollo.reasoning.workflows.build import (
    ToolBridgeFactory,
    ToolExecutorFactory,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import WorkflowConfig
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.schema import (
    ProblemView,
    ProvenanceRef,
    TrajectoryEvent,
    TrajectoryEventType,
)

__all__ = [
    "BackendFactory",
    "PlanModeOutcome",
    "PlanTask",
    "PlanValidation",
    "majority_vote",
    "run_consensus_workflow",
    "run_dynamic_workflow",
    "run_template_workflow",
    "validate_plan",
]

# Per-branch backend injection for tests and pre-built real backends: called with
# the branch index (0..N-1; the template synthesis step uses index N). ``None``
# falls back to whatever ``build_vanilla_workflow`` builds from the config.
BackendFactory = Callable[[int], GenerationBackend]

# Distinct from the vanilla workflow's provenance: these events are emitted by the
# plan layer ABOUT the branches, not by a branch about its own reasoning.
_PLAN_PROVENANCE = ProvenanceRef(id="reasoning.plan_modes", version="1")

_SYNTHESIS_INSTRUCTIONS = (
    "Several independent solution attempts for the problem above are given below, "
    "each following a different angle. Synthesize them: reconcile disagreements, "
    "reuse whatever partial work is correct, and produce one final solution with "
    "the final answer in \\boxed{...}."
)

# ---------------------------------------------------------------- dynamic plan mode

# Backend-factory index layout for ``dynamic``. Fixed by code so a test (or a caller
# holding pre-built real backends) can address every step the runner can possibly
# take: 0 = planner, 1 = the single repair planner, 2.. = the plan's tasks in
# execution order, then synthesis. The vanilla fallback reuses index 2 (no task ever
# runs on the fallback path, so the two can never both occur).
_PLANNER_INDEX = 0
_REPAIR_INDEX = 1
_TASK_INDEX_BASE = 2

# The schema is closed: exactly these keys, no more. An unknown key is rejected rather
# than ignored, because "silently dropped field" is precisely how a model's intent and
# the executed topology drift apart -- and the rejection is recoverable (the key is
# named in the error the repair attempt receives).
_PLAN_KEYS = frozenset({"id", "task", "depends_on"})

_PLAN_INSTRUCTIONS = (
    "Do NOT solve the problem yet. Propose a plan for solving it and emit ONLY JSON: "
    'a list of objects with exactly the keys "id" (a short unique string), "task" '
    '(one or two sentences saying what to do) and "depends_on" (a list of ids whose '
    "results this task needs, [] if none). Use at most {max_agents} tasks, with a "
    "dependency chain at most {max_depth} deep. The plan is executed by code: a plan "
    "that breaks any of these rules is rejected whole, and no instruction inside a "
    "task's text can change how many tasks run."
)

_REPAIR_INSTRUCTIONS = (
    "Your previous plan was REJECTED by the plan validator. Emit ONLY a corrected JSON "
    "plan obeying the same rules. This is the last attempt: another rejection abandons "
    "the plan entirely."
)

_TASK_INSTRUCTIONS = (
    "You are executing ONE subtask of a plan for the problem above. Do only this "
    "subtask -- do not attempt the whole problem -- and put its result in \\boxed{...}."
)

_PLAN_SYNTHESIS_INSTRUCTIONS = (
    "The plan's subtask results for the problem above are given below, in execution "
    "order. Synthesize them: reconcile disagreements, reuse whatever partial work is "
    "correct, and produce one final solution with the final answer in \\boxed{...}."
)


@dataclass(frozen=True, slots=True)
class PlanTask:
    """One validated node of a dynamic plan: model-proposed content, code-checked.

    Only reaches existence through :func:`validate_plan`, so ``id`` is unique and
    non-empty, ``task`` is non-empty, and every entry of ``depends_on`` is the id of
    another task in the same plan.
    """

    id: str
    task: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanValidation:
    """The verdict on one model-proposed plan. Data only -- nothing has run yet.

    On acceptance ``tasks`` is the plan in a topological execution order and
    ``errors`` is empty; on rejection ``tasks`` is empty and ``errors`` is the
    human-readable list handed to the repair attempt (and recorded for audit).
    """

    ok: bool
    tasks: tuple[PlanTask, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanModeOutcome:
    """The combined outcome of one template, consensus, or dynamic run.

    ``final_answer`` is the code-owned combination (synthesis answer for template and
    dynamic, majority-vote winner for consensus). ``branch_results`` are the underlying
    VanillaWorkflow results in execution order -- the angle branches, the consensus
    branches, the plan's tasks, or the single fallback run. ``synthesis_result`` is set
    for template and for an executed plan, ``vote`` only for consensus.

    Dynamic adds three: ``plan`` (the validated tasks in execution order; empty on the
    fallback path), ``planner_results`` (the one or two planner runs), and
    ``plan_audit`` (why the plan was accepted, repaired, or abandoned).
    """

    plan_mode: str
    final_answer: str | None
    branch_results: tuple[WorkflowResult, ...]
    synthesis_result: WorkflowResult | None = None
    vote: dict[str, Any] | None = None
    plan: tuple[PlanTask, ...] = ()
    planner_results: tuple[WorkflowResult, ...] = ()
    plan_audit: dict[str, Any] | None = None


def _class_representative(forms: Sequence[str]) -> str:
    """Pick one surface form to speak for an equivalence class.

    All members mean the same thing, but only some are scoreable downstream, so
    the choice is not cosmetic: a unanimous bloc reported as ``\\frac{408}{2}``
    is recorded as unscoreable while the same bloc reported as ``204`` scores.
    Order: most frequent form, then a form that is already canonical (equal to
    its own normalization), then the earliest -- all three keys are functions of
    the class alone, so the result does not depend on branch completion order.
    """

    counts = Counter(forms)
    best = min(
        range(len(forms)),
        key=lambda i: (
            -counts[forms[i]],
            normalize_final_answer(forms[i]) != forms[i],
            i,
        ),
    )
    return forms[best]


def majority_vote(answers: Sequence[str | None]) -> tuple[str | None, dict[str, Any]]:
    """Deterministic majority vote over final answers; no LLM involved.

    Answers are grouped into equivalence classes with ``answers_equivalent`` (so
    ``'204'``, ``'204.0'`` and ``'\\frac{408}{2}'`` form one bloc). The class with
    the most votes wins; a tie breaks to the class whose earliest voter has the
    lowest branch index.

    An answer abstains when it carries no content -- ``None``, blank, or anything
    ``normalize_final_answer`` reduces to ``None`` (``'.'``, ``'**'``, ``'$'``).
    That is deliberately the *same* predicate ``answers_equivalent`` abstains on:
    using the weaker ``answer.strip()`` test would admit voters that are not even
    equivalent to themselves, so two identical junk answers would form two
    singleton classes and could out-poll a real answer on the tie-break. If every
    branch abstains the result is ``(None, details)``.

    Each class is represented by its most frequent surface form, preferring a form
    that is already canonical (equal to its own normalization) and then the lowest
    branch index -- so a bloc that agrees on ``204`` reports ``'204'`` rather than
    whichever member happened to be seen first. ``details`` is an audit dict with
    the vote groups, counts, member branch indices, and abstentions.
    """

    groups: list[dict[str, Any]] = []
    abstained: list[int] = []
    for index, answer in enumerate(answers):
        normalized = normalize_final_answer(answer)
        if normalized is None:
            abstained.append(index)
            continue
        for group in groups:
            if answers_equivalent(group["answer"], answer):
                group["count"] += 1
                group["branches"].append(index)
                group["forms"].append(answer)
                break
        else:
            groups.append(
                {
                    "answer": answer,
                    "normalized": normalized,
                    "count": 1,
                    "branches": [index],
                    "forms": [answer],
                }
            )

    for group in groups:
        # ``forms`` is bookkeeping for representative selection, not audit output.
        group["answer"] = _class_representative(group.pop("forms"))

    winner: str | None = None
    if groups:
        # max() is stable-leftmost on ties and groups are in first-seen order, so a
        # tied vote resolves to the class whose earliest member has the lowest index.
        winner = max(groups, key=lambda group: group["count"])["answer"]
    details = {
        "groups": groups,
        "abstained": abstained,
        "total": len(answers),
        "winner": winner,
    }
    return winner, details


def validate_plan(raw: str, *, max_agents: int, max_depth: int) -> PlanValidation:
    """Validate a model-proposed plan. Pure: parses and judges, never executes.

    ``raw`` is whatever the planner emitted. Accepted shape: a JSON list of objects
    with exactly the keys ``id`` / ``task`` / ``depends_on``. The checks, in order --
    each stage returns as soon as it finds anything, so the errors handed back are the
    *first* coherent reason rather than a cascade:

    1. well-formed JSON, a non-empty list;
    2. ``len(tasks) <= max_agents`` -- checked on the raw entries, before a single
       task object is even interpreted, so the count cap cannot be talked around;
    3. per-entry shape: exactly the three keys, ``id``/``task`` non-empty strings,
       ``depends_on`` a list of non-empty strings;
    4. unique ids, no self-dependency, every ``depends_on`` a known id;
    5. acyclicity, by Kahn topological sort (the sort's output is also the execution
       order, first-declared first among ready tasks, so it is deterministic);
    6. dependency depth ``<= max_depth``, where a task with no dependencies has
       depth 1 and any other is one deeper than its deepest dependency.

    Never raises and never partially accepts: the plan is taken whole or not at all.
    ``max_agents`` / ``max_depth`` come from the config, i.e. from code, never from
    the model's own output.
    """

    payload, parse_error = _plan_payload(raw)
    if parse_error is not None:
        return PlanValidation(ok=False, errors=(parse_error,))
    if not isinstance(payload, list):
        return PlanValidation(
            ok=False,
            errors=(f"plan must be a JSON list of tasks, got {_type_name(payload)}",),
        )
    if not payload:
        return PlanValidation(ok=False, errors=("plan must contain at least one task",))
    if len(payload) > max_agents:
        return PlanValidation(
            ok=False,
            errors=(f"plan declares {len(payload)} tasks but at most {max_agents} are allowed",),
        )

    tasks, shape_errors = _plan_tasks(payload)
    if shape_errors:
        return PlanValidation(ok=False, errors=tuple(shape_errors))
    reference_errors = _reference_errors(tasks)
    if reference_errors:
        return PlanValidation(ok=False, errors=tuple(reference_errors))

    ordered, unresolved = _topological_order(tasks)
    if unresolved:
        return PlanValidation(
            ok=False,
            errors=(f"plan has a dependency cycle among tasks {sorted(unresolved)}",),
        )
    depths = _depths(ordered)
    deepest = max(depths.values())
    if deepest > max_depth:
        return PlanValidation(
            ok=False,
            errors=(
                f"plan has a dependency chain of depth {deepest} but at most "
                f"{max_depth} is allowed",
            ),
        )
    return PlanValidation(ok=True, tasks=tuple(ordered))


def _emit_plan_decision(
    store: TrajectoryStore,
    session_id: str,
    *,
    plan_mode: str,
    payload: dict[str, Any],
) -> None:
    """Record one code-owned structural decision in the trajectory.

    The plan-mode layer's whole claim is that *code*, not the model, decided the
    topology and how the answers were combined. That claim needs evidence: without
    these events a consensus run's final answer has no recorded derivation, and a
    template branch is indistinguishable from a plain vanilla run except by a
    ``branch_id`` string convention.

    Emitted on the ``plan`` branch so the records sit beside -- never inside -- the
    branches they govern, and typed ``ProblemDecomposed`` because that is exactly
    what a plan mode does to the problem.
    """

    store.append(
        TrajectoryEvent(
            type=TrajectoryEventType.PROBLEM_DECOMPOSED,
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            branch_id="plan",
            timestamp=datetime.now(timezone.utc),
            payload=TrajectoryStore.stamp_payload(
                {"plan_mode": plan_mode, **payload}, source_flags=[]
            ),
            provenance=_PLAN_PROVENANCE,
            artifact_refs=[],
        )
    )


def run_template_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Run the fixed template topology: N angle branches, then ONE synthesis step.

    The branch count is ``len(config.template_angles)`` and is decided here, by
    code, before any model output exists; nothing a branch emits can add, drop, or
    reorder steps. The synthesis step is a final solver-style call realized as a
    ``max_rounds=1`` VanillaWorkflow run over the branch results.
    """

    angles = config.template_angles
    _emit_plan_decision(
        store,
        session_id,
        plan_mode="template",
        payload={
            "topology": "n_branches_then_synthesis",
            "n_branches": len(angles),
            "angles": list(angles),
            "decided_by": "code",
        },
    )
    branch_results: list[WorkflowResult] = []
    for index, angle in enumerate(angles):
        workflow = build_vanilla_workflow(
            config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=_branch_seed(seed, index),
            solver_backend=_backend(solver_backend_factory, index),
            verifier_backend=_backend(verifier_backend_factory, index),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=f"branch-{index}",
        )
        branch_results.append(workflow.run(_angled_problem(problem, angle)))

    synthesis_index = len(angles)
    synthesis_workflow = build_vanilla_workflow(
        # One synthesis step by construction: a single solver round, no revision.
        replace(config, max_rounds=1),
        condition=condition,
        session_id=session_id,
        store=store,
        seed=_branch_seed(seed, synthesis_index),
        solver_backend=_backend(solver_backend_factory, synthesis_index),
        verifier_backend=_backend(verifier_backend_factory, synthesis_index),
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
        branch_id="synthesis",
    )
    synthesis_result = synthesis_workflow.run(_synthesis_problem(problem, angles, branch_results))
    return PlanModeOutcome(
        plan_mode="template",
        final_answer=synthesis_result.final_answer,
        branch_results=tuple(branch_results),
        synthesis_result=synthesis_result,
    )


def run_consensus_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Run N independent vanilla runs and combine them by deterministic vote.

    Each branch is an unmodified VanillaWorkflow run of the *original* problem
    with its own runtimes and ``branch_id`` -- no shared reasoning state between
    branches -- and the combination is :func:`majority_vote`, never a model call.
    """

    _emit_plan_decision(
        store,
        session_id,
        plan_mode="consensus",
        payload={
            "topology": "n_independent_runs_then_vote",
            "n_branches": config.consensus_n,
            "combiner": "majority_vote",
            "decided_by": "code",
        },
    )
    branch_results: list[WorkflowResult] = []
    for index in range(config.consensus_n):
        workflow = build_vanilla_workflow(
            config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=_branch_seed(seed, index),
            solver_backend=_backend(solver_backend_factory, index),
            verifier_backend=_backend(verifier_backend_factory, index),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=f"branch-{index}",
        )
        branch_results.append(workflow.run(problem))

    winner, details = majority_vote([result.final_answer for result in branch_results])
    # The vote IS the answer for consensus, so it must be reconstructible from the
    # trajectory alone: without this the run's final answer has no recorded
    # derivation, only N branch answers and a number that appeared from nowhere.
    _emit_plan_decision(
        store,
        session_id,
        plan_mode="consensus",
        payload={
            "step": "combine",
            "winner": winner,
            "vote": details,
            "decided_by": "code",
        },
    )
    return PlanModeOutcome(
        plan_mode="consensus",
        final_answer=winner,
        branch_results=tuple(branch_results),
        vote=details,
    )


def run_dynamic_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Ask the model for a plan, validate it in code, then execute what survives.

    Three paths, and exactly one of them happens:

    * **valid** -- the first plan passes :func:`validate_plan`: each task runs as one
      ordinary VanillaWorkflow (sequentially, in topological order, each seeing its
      dependencies' results), then ONE synthesis step combines them, exactly as
      ``template`` does.
    * **repaired** -- the first plan is rejected; its errors go back to the model in a
      single repair call; the repaired plan passes and is executed as above. At most
      one repair, ever -- there is no retry loop for a model to keep failing into.
    * **fallback** -- the repair is rejected too: nothing from either plan runs, and
      the problem is answered by ONE plain VanillaWorkflow run under the run's own
      config. Never raises, never executes part of a rejected plan.

    Rejection happens before any task is built, so "zero side effects" is structural
    rather than a promise: the caps live in the config and are enforced by a pure
    function that has no way to start a run.
    """

    def run_step(
        step_config: WorkflowConfig,
        step_problem: ProblemView,
        *,
        branch_id: str,
        index: int,
    ) -> WorkflowResult:
        workflow = build_vanilla_workflow(
            step_config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=_branch_seed(seed, index),
            solver_backend=_backend(solver_backend_factory, index),
            verifier_backend=_backend(verifier_backend_factory, index),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=branch_id,
        )
        return workflow.run(step_problem)

    # One planner call = one solver round; ``max_rounds=1`` makes that structural.
    # The plan is read from the solver's own text and validated by code, so the
    # verifier's verdict on it is irrelevant to whether the plan is accepted.
    planner_config = replace(config, max_rounds=1)
    planner_results: list[WorkflowResult] = []
    attempts: list[dict[str, Any]] = []
    validation = PlanValidation(ok=False)
    proposed = ""
    for attempt, (index, branch_id) in enumerate(
        ((_PLANNER_INDEX, "planner"), (_REPAIR_INDEX, "planner-repair"))
    ):
        planner_problem = (
            _plan_problem(problem, config)
            if attempt == 0
            else _repair_problem(problem, config, proposed, validation.errors)
        )
        planner_result = run_step(planner_config, planner_problem, branch_id=branch_id, index=index)
        planner_results.append(planner_result)
        proposed = planner_result.final_solution
        validation = validate_plan(
            proposed,
            max_agents=config.dynamic_max_agents,
            max_depth=config.dynamic_max_depth,
        )
        attempts.append(
            {
                "attempt": attempt,
                "kind": "initial" if attempt == 0 else "repair",
                "accepted": validation.ok,
                "errors": list(validation.errors),
            }
        )
        if validation.ok:
            break

    audit: dict[str, Any] = {
        "max_agents": config.dynamic_max_agents,
        "max_depth": config.dynamic_max_depth,
        "attempts": attempts,
    }

    if not validation.ok:
        # Both attempts rejected: no task from either plan has been built, let alone
        # run. Degrade to one plain vanilla run of the run's own config.
        audit["outcome"] = "fallback"
        audit["tasks"] = []
        # Record the rejection BEFORE the fallback runs: a reader must be able to see
        # that a plan was proposed and refused, not just that a lone vanilla run
        # happened. The per-attempt errors are the evidence that code, not the model,
        # made that call.
        _emit_plan_decision(store, session_id, plan_mode="dynamic", payload=dict(audit))
        fallback = run_step(config, problem, branch_id="fallback", index=_TASK_INDEX_BASE)
        return PlanModeOutcome(
            plan_mode="dynamic",
            final_answer=fallback.final_answer,
            branch_results=(fallback,),
            planner_results=tuple(planner_results),
            plan_audit=audit,
        )

    tasks = validation.tasks
    depths = _depths(tasks)
    audit["outcome"] = "repaired" if len(planner_results) > 1 else "valid"
    # Branch ids are code-minted (``task-<position>``), never the model's own id
    # string: a plan is untrusted input and branch_id reaches the trajectory layout.
    # The proposed id is recorded here instead, where it is data, not a path.
    audit["tasks"] = [
        {
            "branch_id": f"task-{position}",
            "id": task.id,
            "depends_on": list(task.depends_on),
            "depth": depths[task.id],
        }
        for position, task in enumerate(tasks)
    ]
    # Emitted before the first task runs, so the accepted topology is on record even
    # if a later step crashes: the plan that was authorized is not inferred from what
    # happened to execute.
    _emit_plan_decision(store, session_id, plan_mode="dynamic", payload=dict(audit))

    results: dict[str, WorkflowResult] = {}
    branch_results: list[WorkflowResult] = []
    for position, task in enumerate(tasks):
        # Topological order guarantees every dependency already has a result.
        upstream = [(dep, results[dep]) for dep in task.depends_on]
        task_result = run_step(
            config,
            _task_problem(problem, task, upstream),
            branch_id=f"task-{position}",
            index=_TASK_INDEX_BASE + position,
        )
        results[task.id] = task_result
        branch_results.append(task_result)

    synthesis_result = run_step(
        # One synthesis step by construction: a single solver round, no revision.
        replace(config, max_rounds=1),
        _plan_synthesis_problem(problem, tasks, branch_results),
        branch_id="synthesis",
        index=_TASK_INDEX_BASE + len(tasks),
    )
    return PlanModeOutcome(
        plan_mode="dynamic",
        final_answer=synthesis_result.final_answer,
        branch_results=tuple(branch_results),
        synthesis_result=synthesis_result,
        plan=tasks,
        planner_results=tuple(planner_results),
        plan_audit=audit,
    )


def _backend(factory: BackendFactory | None, index: int) -> GenerationBackend | None:
    return None if factory is None else factory(index)


def _branch_seed(seed: int | None, index: int) -> int | None:
    # Distinct per-branch seeds: with one seed, N "independent" real samples would
    # be N identical transcripts and the vote would be a sham.
    return None if seed is None else seed + index


def _angled_problem(problem: ProblemView, angle: str) -> ProblemView:
    # Specialize the branch through the problem text, not the system prompt: the
    # condition-matched system prompt (and its tool-availability suffix) must stay
    # identical to vanilla so tool access is never confounded with the angle.
    statement = (
        f"{problem.statement}\n\nFor this attempt, approach the problem primarily via: {angle}."
    )
    return problem.model_copy(update={"statement": statement})


def _synthesis_problem(
    problem: ProblemView,
    angles: Sequence[str],
    branch_results: Sequence[WorkflowResult],
) -> ProblemView:
    sections = []
    for index, (angle, result) in enumerate(zip(angles, branch_results, strict=True)):
        answer = result.final_answer if result.final_answer else "(no extractable answer)"
        sections.append(
            f"--- Attempt {index + 1} (angle: {angle}; final answer: {answer}) ---\n"
            f"{result.final_solution.strip() or '(empty)'}"
        )
    statement = f"{problem.statement}\n\n{_SYNTHESIS_INSTRUCTIONS}\n\n" + "\n\n".join(sections)
    return problem.model_copy(update={"statement": statement})


# ------------------------------------------------------- dynamic plan: validation


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _plan_payload(raw: str) -> tuple[Any, str | None]:
    """Decode the planner's text into JSON, or say why it could not be decoded.

    Leniency here is *surface* only -- a markdown fence, or prose wrapped around the
    list -- because that is a formatting habit of real models, not a structural claim.
    Nothing below relaxes a single rule: whatever comes out is validated identically.
    """

    text = (raw or "").strip()
    candidates = [text]
    fenced = _FENCE.search(text)
    if fenced is not None:
        candidates.insert(0, fenced.group(1).strip())
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate), None
        # JSONDecodeError is a ValueError, but deeply nested input (``[[[[...``) blows
        # the C parser's stack and raises RecursionError, which is a RuntimeError. A
        # planner emitting that must be REJECTED like any other malformed plan -- if it
        # escaped, ``validate_plan``'s "never raises" contract would break and a hostile
        # or merely broken planner could turn every cell of a batch into an error row
        # instead of taking the documented vanilla fallback.
        except (ValueError, RecursionError):
            continue
    return None, "plan is not well-formed JSON; emit a JSON list of tasks and nothing else"


def _plan_tasks(payload: Sequence[Any]) -> tuple[list[PlanTask], list[str]]:
    """Interpret raw entries as tasks, collecting every shape error (not just the first)."""

    tasks: list[PlanTask] = []
    errors: list[str] = []
    for position, entry in enumerate(payload):
        where = f"task {position}"
        if not isinstance(entry, Mapping):
            errors.append(f"{where}: must be a JSON object, got {_type_name(entry)}")
            continue
        missing = sorted(_PLAN_KEYS - set(entry))
        unknown = sorted(set(entry) - _PLAN_KEYS)
        if missing:
            errors.append(f"{where}: missing required key(s) {missing}")
        if unknown:
            errors.append(f"{where}: unknown key(s) {unknown}; allowed: {sorted(_PLAN_KEYS)}")
        if missing or unknown:
            continue
        identifier, text, depends_on = entry["id"], entry["task"], entry["depends_on"]
        well_formed = True
        if not _nonempty_str(identifier):
            errors.append(f"{where}: 'id' must be a non-empty string")
            well_formed = False
        if not _nonempty_str(text):
            errors.append(f"{where}: 'task' must be a non-empty string")
            well_formed = False
        if not isinstance(depends_on, list) or not all(_nonempty_str(d) for d in depends_on):
            errors.append(f"{where}: 'depends_on' must be a list of task id strings")
            well_formed = False
        if not well_formed:
            continue
        tasks.append(
            PlanTask(
                id=identifier.strip(),
                task=text.strip(),
                # Dedupe: a repeated edge is inert to meaning but would corrupt the
                # in-degree counting the cycle check relies on.
                depends_on=_dedupe(dep.strip() for dep in depends_on),
            )
        )
    return tasks, errors


def _reference_errors(tasks: Sequence[PlanTask]) -> list[str]:
    errors: list[str] = []
    known: set[str] = set()
    duplicated: list[str] = []
    for task in tasks:
        if task.id in known and task.id not in duplicated:
            duplicated.append(task.id)
        known.add(task.id)
    errors.extend(f"duplicate task id {name!r}; ids must be unique" for name in duplicated)
    for task in tasks:
        for dep in task.depends_on:
            if dep == task.id:
                errors.append(f"task {task.id!r} depends on itself")
            elif dep not in known:
                errors.append(f"task {task.id!r} depends on unknown id {dep!r}")
    return errors


def _topological_order(tasks: Sequence[PlanTask]) -> tuple[list[PlanTask], list[str]]:
    """Kahn topological sort; ``unresolved`` is non-empty exactly when there is a cycle.

    Ready tasks are taken in declaration order (FIFO), so the execution order a given
    plan produces is a function of the plan alone -- no set iteration, no hash order.
    Requires ids to be unique and edges to resolve, which the caller has checked.
    """

    by_id = {task.id: task for task in tasks}
    remaining = {task.id: len(task.depends_on) for task in tasks}
    dependents: dict[str, list[str]] = {task.id: [] for task in tasks}
    for task in tasks:
        for dep in task.depends_on:
            dependents[dep].append(task.id)

    ready = [task.id for task in tasks if remaining[task.id] == 0]
    ordered: list[PlanTask] = []
    while ready:
        current = ready.pop(0)
        ordered.append(by_id[current])
        for dependent in dependents[current]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                ready.append(dependent)
    placed = {task.id for task in ordered}
    return ordered, [task.id for task in tasks if task.id not in placed]


def _depths(tasks: Sequence[PlanTask]) -> dict[str, int]:
    """Longest dependency chain ending at each task; 1 for a task with no dependencies.

    ``tasks`` must be in topological order, so every dependency is already resolved.
    """

    depths: dict[str, int] = {}
    for task in tasks:
        depths[task.id] = 1 + max((depths[dep] for dep in task.depends_on), default=0)
    return depths


def _dedupe(values: Any) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return tuple(seen)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _type_name(value: Any) -> str:
    return "null" if value is None else type(value).__name__


# --------------------------------------------------------- dynamic plan: prompting


def _plan_problem(problem: ProblemView, config: WorkflowConfig) -> ProblemView:
    instructions = _PLAN_INSTRUCTIONS.format(
        max_agents=config.dynamic_max_agents, max_depth=config.dynamic_max_depth
    )
    return problem.model_copy(update={"statement": f"{problem.statement}\n\n{instructions}"})


def _repair_problem(
    problem: ProblemView,
    config: WorkflowConfig,
    proposed: str,
    errors: Sequence[str],
) -> ProblemView:
    reasons = "\n".join(f"- {error}" for error in errors)
    statement = (
        f"{_plan_problem(problem, config).statement}\n\n{_REPAIR_INSTRUCTIONS}\n\n"
        f"Your rejected plan:\n{proposed.strip() or '(empty)'}\n\n"
        f"Validator errors:\n{reasons}"
    )
    return problem.model_copy(update={"statement": statement})


def _task_problem(
    problem: ProblemView,
    task: PlanTask,
    upstream: Sequence[tuple[str, WorkflowResult]],
) -> ProblemView:
    parts = [problem.statement, "", _TASK_INSTRUCTIONS, "", f"Your subtask: {task.task}"]
    if upstream:
        parts.append("")
        parts.append("Results of the subtasks yours depends on:")
        for dep, result in upstream:
            answer = result.final_answer if result.final_answer else "(no extractable answer)"
            parts.append(
                f"--- Subtask {dep} (result: {answer}) ---\n"
                f"{result.final_solution.strip() or '(empty)'}"
            )
    return problem.model_copy(update={"statement": "\n".join(parts)})


def _plan_synthesis_problem(
    problem: ProblemView,
    tasks: Sequence[PlanTask],
    task_results: Sequence[WorkflowResult],
) -> ProblemView:
    sections = []
    for task, result in zip(tasks, task_results, strict=True):
        answer = result.final_answer if result.final_answer else "(no extractable answer)"
        sections.append(
            f"--- Subtask {task.id} ({task.task}; result: {answer}) ---\n"
            f"{result.final_solution.strip() or '(empty)'}"
        )
    statement = f"{problem.statement}\n\n{_PLAN_SYNTHESIS_INSTRUCTIONS}\n\n" + "\n\n".join(sections)
    return problem.model_copy(update={"statement": statement})
