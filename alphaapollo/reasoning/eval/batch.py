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

"""Resumable AIME batch runner for VanillaWorkflow condition matrices.

The matrix is ``problems x conditions x k`` independent VanillaWorkflow runs.
For example, the legacy two-condition AIME slice is 30 x 2 x 32 = 1,920 runs.

* builds a GT-free ``ProblemView`` (gold never enters the workflow);
* runs VanillaWorkflow to a final answer;
* scores that answer against gold **out of band** with ``check_aime_answer``;
* persists a per-run ``result.json`` next to its trajectory.

Resume is per-run: a run whose ``result.json`` already exists and parses is
skipped, so an interrupted 1,920-run experiment never restarts completed work.
``k=32`` is a *sampling* parameter (32 independent runs of the same vanilla
workflow), not a Best-of-32 workflow. Correctness is scored here, never inside the
workflow.

Data boundary: ``traj.jsonl`` is the Learning/Evolving-facing trajectory and is
GT-free. ``result.json`` is the eval ledger (sibling file) and may carry the gold
answer and score; downstream consumers read ``traj.jsonl``, not ``result.json``.

Workflow modes (#160): a cell is one *run* under ``config.workflow``, not
necessarily one VanillaWorkflow call. The ``single`` preset is the unchanged
single call; the ``ensemble`` preset delegates the cell to the code-owned
topologies in ``workflows.ensemble`` (N branches into one combined answer), and
``custom``/``auto`` to the graph executor, writing into the same run dir under
the same run id. The matrix, the run ids, the per-run layout, and resume are
identical in every mode -- only what happens inside a cell differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.reasoning.eval.aime import (
    DATASETS,
    AimeProblem,
    check_aime_answer,
    load_dataset,
)
from alphaapollo.reasoning.eval.trajectory_metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    TrajectoryEvidenceError,
    materialize_trajectory_metrics,
    reduce_trajectory,
    refresh_trajectory_metrics,
)
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows.auto import run_auto_workflow
from alphaapollo.reasoning.workflows.build import (
    ToolExecutorFactory,
    backend_for_role,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import (
    MAX_CUSTOM_DEPTH,
    MAX_CUSTOM_NODES,
    WorkflowConfig,
    config_digest,
)
from alphaapollo.reasoning.workflows.ensemble import WorkflowOutcome, run_ensemble_workflow
from alphaapollo.reasoning.workflows.graph import (
    PlanModeOutcome,
    nodes_from_specs,
    run_agent_graph,
)
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.schema import Domain, ProblemView

__all__ = [
    "METRICS_EVIDENCE_COMPLETE",
    "METRICS_EVIDENCE_PARTIAL",
    "METRICS_EVIDENCE_UNAVAILABLE",
    "RESULT_SCHEMA_VERSION",
    "RunRecord",
    "run_batch",
    "supported_plan_modes",
]

ProgressFn = Callable[["RunRecord"], None]

_SUPPORTED_DATASETS = frozenset(DATASETS)

# ``result.json`` did not carry Python-specific repair counters before #170.
# A missing/different version is intentionally rerun: treating unavailable
# counters as zero would silently bias the feedback ablation.
# Public so authoritative report consumers can enforce the same cache boundary as
# the resumable batch loader instead of silently interpreting an older row as zero.
RESULT_SCHEMA_VERSION = 1
# Re-exported from the reducer, which owns them: what a row may claim about its own
# cost evidence is decided by what its trajectory can support, not by the batch runner.


# The single seam for wiring a plan mode into the batch matrix: one entry here makes
# a mode runnable through run_batch AND through alphaapollo.reasoning.eval.main (the
# CLI derives its accepted set from supported_plan_modes(), so it needs no list of
# its own). A mode that parses in the config but has no entry here is refused loudly
# rather than silently degrading to a vanilla experiment under a non-vanilla label.
def _run_custom(config: WorkflowConfig, problem: ProblemView, **kwargs: Any) -> PlanModeOutcome:
    """Run the user-authored topology from ``workflow.agents``.

    Runs the graph executor (``validate_graph`` / ``run_agent_graph``), which shares
    its DAG machinery -- topological order, depth computation, plan-decision events --
    with ``dynamic`` but is a separate validator and executor over a richer node type:
    an ``AgentNode`` carries a role and per-node model/prompt/tools, a ``PlanTask``
    does not, and the two mint different branch ids (``node-N`` vs ``task-N``).
    Consolidating them is a live option -- a solver-only graph plus a synthesis sink
    is exactly dynamic's plan shape -- but it has not happened, so do not read the
    safety properties of one as automatically holding for the other.
    """

    nodes = nodes_from_specs(config.workflow.agents)
    # NOT the dynamic caps. Those bound an untrusted *proposal* -- how much a model
    # may ask for. An author-written graph is trusted input: it still has to be
    # well-formed (acyclic, resolvable, known roles, one sink), but throttling it to
    # the proposal budget would reject a perfectly sensible four-stage pipeline
    # because a model is not allowed to invent one. The ceilings here are the config
    # layer's own, which also bound how much sequential work one cell can request.
    return run_agent_graph(
        config,
        problem,
        nodes=nodes,
        max_agents=MAX_CUSTOM_NODES,
        max_depth=MAX_CUSTOM_DEPTH,
        **kwargs,
    )


_PLAN_MODE_RUNNERS: dict[str, Callable[..., PlanModeOutcome | WorkflowOutcome]] = {
    "ensemble": run_ensemble_workflow,
    "custom": _run_custom,
    "auto": run_auto_workflow,
}


def supported_plan_modes() -> frozenset[str]:
    """Workflow selections this batch runner can execute."""

    return frozenset({"single", *_PLAN_MODE_RUNNERS})


def _workflow_selection(config: WorkflowConfig) -> str:
    return config.workflow.preset if config.workflow.mode == "preset" else config.workflow.mode


def _problem_fingerprint(problem: AimeProblem) -> str:
    """Content hash of the problem statement + gold, so resume rejects a stale cache
    after a problem is corrected under the same id/index (config_digest carries only
    the dataset *name*, not its content)."""

    payload = json.dumps(
        {"statement": problem.problem, "gold": problem.gold_answer}, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One completed (or resumed) run's eval-side row."""

    problem_id: str
    problem_index: int
    condition: str
    seed: int
    final_answer: str | None
    correct: bool | None
    verdict: str
    rounds: int
    termination_reason: str
    solver_tool_calls: int
    verifier_tool_calls: int
    solver_tool_failures: int
    verifier_tool_failures: int
    # Keyword-only defaults preserve compatibility with main's graph/custom rows.
    # Feedback-aware runs pass the Python-only counters explicitly.
    solver_python_tool_failures: int = field(default=0, kw_only=True)
    verifier_python_tool_failures: int = field(default=0, kw_only=True)
    solver_python_tool_repairs: int = field(default=0, kw_only=True)
    verifier_python_tool_repairs: int = field(default=0, kw_only=True)
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    trajectory_location: str
    resumed: bool
    # Plan-mode columns (#160), unset for vanilla. ``plan_mode`` is the mode this run
    # executed under, ``n_branches`` the code-owned branch count, ``vote`` the audit
    # dict from majority_vote (consensus only: winner, groups, counts, abstentions).
    plan_mode: str | None = None
    n_branches: int | None = None
    vote: dict[str, Any] | None = None
    # Verifier nodes that spent every retry and still FAILed. The run answered anyway
    # -- that is the documented degrade -- but a row where this is set is NOT a clean
    # solve, and a solve-rate that cannot tell the two apart is optimistic by however
    # often it happens. A separate column rather than a doctored verdict: the answer
    # node's own verdict stays what it was.
    retries_exhausted: tuple[str, ...] | None = None

    def to_json(self) -> dict:
        data = {k: getattr(self, k) for k in self.__slots__ if k != "resumed"}
        # Unset plan-mode columns are OMITTED, not written as null, so the public
        # vanilla metric shape does not acquire graph-only fields.
        for key in _PLAN_MODE_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        return data


_PLAN_MODE_FIELDS = ("plan_mode", "n_branches", "vote", "retries_exhausted")


def run_batch(
    config: WorkflowConfig,
    *,
    workdir: str | Path,
    problems: list[AimeProblem] | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    resume: bool = True,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[RunRecord]:
    """Run the full ``problems x conditions x k`` matrix, resumably.

    Returns one :class:`RunRecord` per cell (including resumed cells). Aggregate
    the records with :func:`alphaapollo.reasoning.eval.report.build_report`.

    ``shard=(i, n)`` runs only cells with ``index % n == i`` and ``reverse``
    walks cells tail-first. Both are *scheduling only*: they select and order
    cells from the same matrix and never enter ``config_digest``, so several
    cooperating instances write one resumable, mergeable run. Because every cell
    is skip-if-done, overlapping shards are safe -- a duplicated cell just resumes.
    """

    # Fail loud on an unknown dataset instead of silently loading AIME regardless
    # of config (the module's fail-loud principle; #158 wires evaluation.dataset).
    if config.evaluation.dataset not in _SUPPORTED_DATASETS:
        raise ValueError(
            f"unknown evaluation.dataset {config.evaluation.dataset!r}; "
            f"supported: {sorted(_SUPPORTED_DATASETS)}"
        )
    # Same fail-loud rule for plan modes: a mode the config accepts but this runner
    # cannot execute must stop the batch before any cell runs, never quietly run
    # vanilla cells that a report would then label with the requested mode.
    selection = _workflow_selection(config)
    if selection not in supported_plan_modes():
        raise ValueError(
            f"workflow selection {selection!r} is not wired into the batch runner; "
            f"supported: {sorted(supported_plan_modes())}"
        )
    tasks = problems if problems is not None else load_dataset(config.evaluation.dataset)
    if config.evaluation.limit is not None:
        tasks = tasks[: config.evaluation.limit]

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)

    # Build each real backend ONCE and share it across all cells: a fresh
    # OpenAICompatibleBackend per cell would open thousands of httpx clients over the
    # 1,920-run matrix. Fake backends stay per-cell (cheap, and ScriptedBackend is
    # stateful so it must not be shared across threads).
    shared_solver: GenerationBackend | None = None
    shared_verifier: GenerationBackend | None = None
    if config.solver.backend != "fake":
        shared_solver = backend_for_role(config.solver)
    if config.verifier.kind == "llm_as_judge" and config.verifier.backend != "fake":
        shared_verifier = backend_for_role(config.verifier)

    cells = [
        _Cell(
            problem=task,
            problem_index=index,
            condition=condition,
            seed=config.evaluation.seed_base + sample,
        )
        for index, task in enumerate(tasks)
        for condition in config.evaluation.conditions
        for sample in range(config.evaluation.k)
    ]
    # Scheduling only (never affects config_digest): reverse walks tail-first for a
    # cooperating helper; shard keeps cells whose position is i mod n.
    if reverse:
        cells = list(reversed(cells))
    if shard is not None:
        shard_i, shard_n = shard
        if not 0 <= shard_i < shard_n:
            raise ValueError(f"invalid shard {shard!r}: need 0 <= i < n")
        cells = [cell for pos, cell in enumerate(cells) if pos % shard_n == shard_i]

    expected_digest = config_digest(config)

    def execute(cell: _Cell) -> RunRecord:
        record = _run_cell(
            config,
            cell,
            root=root,
            tool_executor_factory=tool_executor_factory,
            resume=resume,
            expected_digest=expected_digest,
            solver_backend=shared_solver,
            verifier_backend=shared_verifier,
        )
        if progress is not None:
            progress(record)
        return record

    workers = min(config.evaluation.concurrency, len(cells)) or 1
    if workers == 1:
        return [execute(cell) for cell in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, cells))


@dataclass(frozen=True, slots=True)
class _Cell:
    problem: AimeProblem
    problem_index: int
    condition: str
    seed: int


def _run_cell(
    config: WorkflowConfig,
    cell: _Cell,
    *,
    root: Path,
    tool_executor_factory: ToolExecutorFactory | None,
    resume: bool,
    expected_digest: str,
    solver_backend: GenerationBackend | None = None,
    verifier_backend: GenerationBackend | None = None,
) -> RunRecord:
    # Run id / addressing is plan-mode independent: the same (condition, problem,
    # seed) cell lives at the same path with the same session_id in every mode, so
    # resume, sharding and downstream addressing are unchanged by #160.
    run_dir = root / cell.condition / f"p{cell.problem_index:04d}" / f"sample-{cell.seed:03d}"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    fingerprint = _problem_fingerprint(cell.problem)
    # None for vanilla, so a pre-#160 result.json (which has no plan_mode key) still
    # resumes byte-for-byte; non-vanilla runs must match the mode they were made under.
    selection = _workflow_selection(config)
    expected_plan_mode = None if selection == "single" else selection

    if resume and result_path.exists():
        cached = _load_record(
            result_path,
            cell,
            expected_digest,
            fingerprint,
            traj_path,
            expected_plan_mode,
        )
        if cached is not None:
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    # A rerun (no valid cached result, or resume disabled) must start from a clean
    # trajectory: TrajectoryStore appends, so a crashed prior attempt would otherwise
    # leave a dead episode in the same file under the same session_id.
    if traj_path.exists():
        traj_path.write_text("", encoding="utf-8")
    # Session/store identity is derived from the run index, never the external
    # problem id, so a hostile or duplicate id cannot escape workdir or collide.
    session_id = f"p{cell.problem_index:04d}-{cell.condition}-s{cell.seed:03d}"
    store = build_store(traj_path, run_dir / "artifacts")
    # Build OUTSIDE the typed-failure try: a build error (e.g. a python_code run with no
    # tool executor) is a deterministic setup mistake and must crash loudly, not turn
    # into 1,920 plausible-looking "error" records overnight. Only workflow.run -- where
    # transient backend errors actually live -- gets the typed-failure treatment.
    plan_runner = _PLAN_MODE_RUNNERS.get(selection)
    try:
        # Built here even under a plan mode, where the runner builds its own workflow
        # per branch: this probe keeps a deterministic setup mistake (unknown
        # condition, unbuildable backend) loud and immediate instead of letting it
        # become N plausible-looking "error" records per cell across the whole matrix.
        workflow = build_vanilla_workflow(
            config,
            condition=cell.condition,
            session_id=session_id,
            store=store,
            seed=cell.seed,
            tool_executor_factory=tool_executor_factory,
            solver_backend=solver_backend,
            verifier_backend=verifier_backend,
        )
        # GT isolation: build the view from the statement only; gold stays here,
        # out of the workflow, and is applied to the answer after the run.
        view = ProblemView(statement=cell.problem.problem, domain=Domain.MATH)
    except BaseException:
        store.close()
        raise

    start = time.perf_counter()
    try:
        if plan_runner is None:
            outcome: WorkflowResult | PlanModeOutcome | WorkflowOutcome = workflow.run(view)
        else:
            # One cell = one plan-mode run: N branches (+ synthesis) into ONE combined
            # answer, all appended to this cell's store under its own branch_id. The
            # shared per-role backend is handed to every branch through a factory, so
            # a real run still opens one client per role, not one per branch.
            outcome = plan_runner(
                config,
                view,
                condition=cell.condition,
                session_id=session_id,
                store=store,
                seed=cell.seed,
                solver_backend_factory=_shared_backend_factory(solver_backend),
                verifier_backend_factory=_shared_backend_factory(verifier_backend),
                tool_executor_factory=tool_executor_factory,
            )
    except Exception as exc:  # noqa: BLE001 - one flaky run must not sink the batch
        # Persist a typed-failure record instead of crashing: over 1,920 live runs a
        # transient backend error is near-certain, and #154 §4.7 requires 32 completed
        # or explicitly-typed-failure runs per cell, plus resume must not lose progress.
        wall = time.perf_counter() - start
        error_msg = f"{type(exc).__name__}: {exc}"
        record = _failure_record(cell, wall, traj_path, expected_plan_mode)
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=error_msg,
            metrics_evidence_status=METRICS_EVIDENCE_PARTIAL,
        )
        return record
    finally:
        store.close()
    wall = time.perf_counter() - start

    metrics = _metrics(outcome)
    try:
        # ``_metrics`` remains the in-memory outcome contract (and covers callers
        # outside batch), while persisted cost columns come from the append-only
        # execution ledger. This makes every replay attempt authoritative even if a
        # graph's final node projection later changes.
        metrics = replace(metrics, **asdict(reduce_trajectory(traj_path)))
    except TrajectoryEvidenceError as exc:
        record = _failure_record(cell, wall, traj_path, expected_plan_mode)
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"trajectory metrics: {exc}",
            metrics_evidence_status=METRICS_EVIDENCE_UNAVAILABLE,
        )
        return record
    # Scoring runs OUTSIDE workflow.run's try, so guard it too: an evaluator error
    # (e.g. a pathological boxed answer) must produce a typed-failure record for this
    # cell, never propagate and abort the whole threaded batch.
    try:
        correct = check_aime_answer(metrics.final_answer, cell.problem.gold_answer)
    except Exception as exc:  # noqa: BLE001 - keep evaluator errors cell-local
        record = _failure_record(cell, wall, traj_path, expected_plan_mode)
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"scoring: {type(exc).__name__}: {exc}",
            metrics_evidence_status=METRICS_EVIDENCE_COMPLETE,
        )
        return record
    record = RunRecord(
        problem_id=cell.problem.id,
        problem_index=cell.problem_index,
        condition=cell.condition,
        seed=cell.seed,
        final_answer=metrics.final_answer,
        correct=correct,
        verdict=metrics.verdict,
        rounds=metrics.rounds,
        termination_reason=metrics.termination_reason,
        solver_tool_calls=metrics.solver_tool_calls,
        verifier_tool_calls=metrics.verifier_tool_calls,
        solver_tool_failures=metrics.solver_tool_failures,
        verifier_tool_failures=metrics.verifier_tool_failures,
        solver_python_tool_failures=metrics.solver_python_tool_failures,
        verifier_python_tool_failures=metrics.verifier_python_tool_failures,
        solver_python_tool_repairs=metrics.solver_python_tool_repairs,
        verifier_python_tool_repairs=metrics.verifier_python_tool_repairs,
        prompt_tokens=metrics.prompt_tokens,
        completion_tokens=metrics.completion_tokens,
        wall_seconds=wall,
        # Normalized to the same absolute jsonl path a failure record carries, so a
        # downstream ledger resolves one consistent form for every row.
        trajectory_location=str(traj_path),
        resumed=False,
        plan_mode=metrics.plan_mode,
        n_branches=metrics.n_branches,
        vote=metrics.vote,
        retries_exhausted=metrics.retries_exhausted,
    )
    _write_result(
        result_path,
        record,
        cell,
        expected_digest,
        fingerprint,
        error=None,
        metrics_evidence_status=METRICS_EVIDENCE_COMPLETE,
    )
    return record


def _shared_backend_factory(backend: GenerationBackend | None):
    """Hand one already-built backend to every branch (``None`` keeps the config path).

    The batch builds each *real* backend once per process; plan-mode runners take a
    per-branch factory, so wrap the shared instance. ``None`` (the offline ``fake``
    path) must stay ``None`` so each branch builds its own stateful ScriptedBackend.
    """

    return None if backend is None else (lambda _index: backend)


@dataclass(frozen=True, slots=True)
class _Metrics:
    """The eval-side numbers of one cell, however many workflow runs produced them."""

    final_answer: str | None
    verdict: str
    rounds: int
    termination_reason: str
    solver_tool_calls: int
    verifier_tool_calls: int
    solver_tool_failures: int
    verifier_tool_failures: int
    solver_python_tool_failures: int
    verifier_python_tool_failures: int
    solver_python_tool_repairs: int
    verifier_python_tool_repairs: int
    prompt_tokens: int
    completion_tokens: int
    plan_mode: str | None = None
    n_branches: int | None = None
    vote: dict[str, Any] | None = None
    retries_exhausted: tuple[str, ...] | None = None


def _metrics(outcome: WorkflowResult | PlanModeOutcome | WorkflowOutcome) -> _Metrics:
    if isinstance(outcome, WorkflowResult):
        return _Metrics(
            final_answer=outcome.final_answer,
            verdict=outcome.verdict,
            rounds=outcome.rounds,
            termination_reason=outcome.termination_reason,
            solver_tool_calls=outcome.solver_tool_calls,
            verifier_tool_calls=outcome.verifier_tool_calls,
            solver_tool_failures=outcome.solver_tool_failures,
            verifier_tool_failures=outcome.verifier_tool_failures,
            solver_python_tool_failures=outcome.solver_python_tool_failures,
            verifier_python_tool_failures=outcome.verifier_python_tool_failures,
            solver_python_tool_repairs=outcome.solver_python_tool_repairs,
            verifier_python_tool_repairs=outcome.verifier_python_tool_repairs,
            prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens,
        )

    # Planner/repair calls and superseded graph attempts are real model calls, so they
    # belong in the cost columns even though they produce no retained branch or final
    # answer. Leaving them out makes retrying modes look cheaper and can erase the very
    # Python failures whose repair opportunities this report measures.
    steps = [
        *getattr(outcome, "planner_results", ()),
        *getattr(outcome, "superseded_results", ()),
        *outcome.branch_results,
    ]
    # For template/dynamic the synthesis step is a separate run; for a graph it is one
    # of the nodes, so ``synthesis_result`` ALIASES an entry of ``branch_results``.
    # Appending it unconditionally would bill that node twice -- silently, and in the
    # exact token column the paired comparison reads.
    if outcome.synthesis_result is not None and not any(
        step is outcome.synthesis_result for step in steps
    ):
        steps.append(outcome.synthesis_result)
    # Cost-shaped columns (tool calls, failures, tokens) SUM over every step: the cell
    # really did spend all of it. Shape-shaped columns (verdict, rounds, termination)
    # come from the one step that produced the final answer -- summing rounds would
    # report every multi-branch run as "revised", which is not what happened.
    # ``n_branches`` deliberately stays len(branch_results): planners and superseded
    # attempts are overhead, not branches, and conflating them misreports topology.
    lead = _lead_step(outcome)
    return _Metrics(
        final_answer=outcome.final_answer,
        verdict=lead.verdict if lead is not None else "error",
        rounds=lead.rounds if lead is not None else 0,
        termination_reason=lead.termination_reason if lead is not None else "error",
        solver_tool_calls=sum(s.solver_tool_calls for s in steps),
        verifier_tool_calls=sum(s.verifier_tool_calls for s in steps),
        solver_tool_failures=sum(s.solver_tool_failures for s in steps),
        verifier_tool_failures=sum(s.verifier_tool_failures for s in steps),
        solver_python_tool_failures=sum(s.solver_python_tool_failures for s in steps),
        verifier_python_tool_failures=sum(s.verifier_python_tool_failures for s in steps),
        solver_python_tool_repairs=sum(s.solver_python_tool_repairs for s in steps),
        verifier_python_tool_repairs=sum(s.verifier_python_tool_repairs for s in steps),
        prompt_tokens=sum(s.usage.prompt_tokens for s in steps),
        completion_tokens=sum(s.usage.completion_tokens for s in steps),
        plan_mode=(outcome.mode if isinstance(outcome, WorkflowOutcome) else outcome.plan_mode),
        n_branches=len(outcome.branch_results),
        vote=outcome.vote,
        retries_exhausted=(
            tuple((getattr(outcome, "plan_audit", None) or {}).get("retries_exhausted") or ())
            or None
        ),
    )


def _lead_step(outcome: PlanModeOutcome | WorkflowOutcome) -> WorkflowResult | None:
    """The step whose verdict/rounds describe this run's final answer.

    Template: the synthesis step (it *is* the final answer). Consensus: the lowest
    branch in the winning vote class -- the same deterministic tie-break the vote
    itself uses, so the reported verdict never depends on completion order. Graph:
    the answer node, which the plan audit names.

    The graph case has to be explicit. A graph whose sink is a plain solver has no
    ``synthesis_result`` and no vote, and falling through to ``branch_results[0]``
    would report the FIRST node in topological order -- so a verifier node that
    FAILed the answer-producing node vanishes from the eval table, and rounds and
    termination are attributed to an unrelated node.
    """

    answer_index = _graph_answer_index(outcome)
    if answer_index is not None:
        return outcome.branch_results[answer_index]
    if outcome.synthesis_result is not None:
        return outcome.synthesis_result
    for group in (outcome.vote or {}).get("groups", []):
        if group.get("answer") == outcome.final_answer and group.get("branches"):
            return outcome.branch_results[group["branches"][0]]
    return outcome.branch_results[0] if outcome.branch_results else None


def _graph_answer_index(outcome: PlanModeOutcome | WorkflowOutcome) -> int | None:
    """Position of the answer node, for an agent-graph outcome; ``None`` otherwise.

    Read from the plan audit rather than by re-deriving the sink: the audit is what
    was recorded, so the eval table and the trajectory cannot disagree about which
    node answered.
    """

    audit = getattr(outcome, "plan_audit", None) or {}
    branch_id = audit.get("answer_branch_id")
    if not branch_id:
        return None
    for node in audit.get("nodes") or []:
        if node.get("branch_id") == branch_id:
            index = int(node.get("position", -1)) if "position" in node else None
            break
    else:
        return None
    if index is None:
        # branch ids are minted as node-<position>, so the position is recoverable.
        index = int(str(branch_id).rsplit("-", 1)[-1])
    return index if 0 <= index < len(outcome.branch_results) else None


def _failure_record(
    cell: _Cell, wall: float, traj_path: Path, plan_mode: str | None = None
) -> RunRecord:
    record = RunRecord(
        problem_id=cell.problem.id,
        problem_index=cell.problem_index,
        condition=cell.condition,
        seed=cell.seed,
        final_answer=None,
        correct=None,
        verdict="error",
        rounds=0,
        termination_reason="error",
        solver_tool_calls=0,
        verifier_tool_calls=0,
        solver_tool_failures=0,
        verifier_tool_failures=0,
        solver_python_tool_failures=0,
        verifier_python_tool_failures=0,
        solver_python_tool_repairs=0,
        verifier_python_tool_repairs=0,
        prompt_tokens=0,
        completion_tokens=0,
        wall_seconds=wall,
        # Same location string a success record would carry (the store's jsonl path),
        # so consumers see one consistent form.
        trajectory_location=str(traj_path),
        resumed=False,
        # A failed run still says which mode it failed under (unset for vanilla, so a
        # vanilla failure ledger is unchanged); it is retried on resume either way.
        plan_mode=plan_mode,
    )
    try:
        # A typed error may happen after completed model/tool turns. Preserve every
        # cost that the durable ledger can prove instead of replacing it with zeros.
        return replace(record, **asdict(reduce_trajectory(traj_path)))
    except TrajectoryEvidenceError:
        return record


def _write_result(
    path: Path,
    record: RunRecord,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    *,
    error: str | None,
    metrics_evidence_status: str,
) -> None:
    payload = {
        **record.to_json(),
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "gold_answer": cell.problem.gold_answer,  # eval-side bookkeeping, out of loop
        "config_digest": expected_digest,
        "problem_fingerprint": fingerprint,  # content hash: statement + gold
    }
    if metrics_evidence_status not in {
        METRICS_EVIDENCE_COMPLETE,
        METRICS_EVIDENCE_PARTIAL,
        METRICS_EVIDENCE_UNAVAILABLE,
    }:
        raise ValueError(f"invalid metrics evidence status {metrics_evidence_status!r}")
    if error is not None:
        payload["error"] = error
    trajectory = Path(record.trajectory_location)
    if metrics_evidence_status == METRICS_EVIDENCE_UNAVAILABLE:
        payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
    else:
        try:
            # The reducer resolves the final status: a run can finish cleanly and still
            # only support a lower bound, because the Environment is allowed to lose a
            # trajectory write rather than kill a live run over one.
            payload = materialize_trajectory_metrics(
                payload, trajectory, status=metrics_evidence_status
            )
        except TrajectoryEvidenceError as exc:
            if error is None:
                raise
            # Keep the original typed execution error, but never stamp zeros as a
            # current authoritative view when its evidence cannot be reduced.
            payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
            payload["metrics_evidence_error"] = str(exc)
    _write_json(path, payload)


def _write_json(path: Path, payload: dict) -> None:
    """Publish a result row atomically.

    A cell's result.json is written by the batch runner and rewritten in place by the
    evidence refresh (here and in the final report). A plain write truncates first, so
    an ill-timed crash or a second writer would leave a half-file that the next resume
    reads as a corrupt row and reruns. Rename is atomic within the run directory.
    """

    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_record(
    path: Path,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    traj_path: Path,
    expected_plan_mode: str | None = None,
) -> RunRecord | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # Cell identity is directory position; a cached result is only valid if it was
    # produced for THIS problem under THIS config. Otherwise (new model, reordered
    # dataset) rerun rather than silently reporting stale results as the new run.
    if data.get("problem_id") != cell.problem.id:
        return None
    if data.get("problem_index") != cell.problem_index:
        return None
    if data.get("config_digest") != expected_digest:
        return None
    # config_digest carries only the dataset NAME, so also validate a content
    # fingerprint (statement + gold): if a problem is corrected under the same id and
    # index, the old score must not be silently reused. A legacy record without a
    # fingerprint is rerun rather than trusted.
    if data.get("problem_fingerprint") != fingerprint:
        return None
    # Belt and braces on top of config_digest (which already carries plan_mode for a
    # non-vanilla run): a cached row is only "done" for the mode it was produced under,
    # so a template result can never be resumed into a consensus run or vice versa.
    if data.get("plan_mode") != expected_plan_mode:
        return None
    # A typed-failure record means "not completed yet", not "done". Reruns (e.g. after
    # a transient server outage) must retry it, otherwise a single hiccup becomes a
    # permanent error that only --no-resume can clear (throwing away every good run).
    if data.get("termination_reason") == "error":
        return None
    # Pre-#170 records have no Python-only repair counters. This explicit schema
    # boundary prevents their absence from being silently interpreted as zero.
    if data.get("result_schema_version") != RESULT_SCHEMA_VERSION:
        return None
    evidence_status = data.get("metrics_evidence_status")
    if evidence_status not in {None, METRICS_EVIDENCE_COMPLETE}:
        return None
    try:
        data, refreshed = refresh_trajectory_metrics(data, traj_path)
    except TrajectoryEvidenceError:
        # Missing/old evidence cannot be repaired by inventing zeros. Re-run the model
        # only in this case; a reducer-only version change is refreshed in place below.
        return None
    if evidence_status is None:
        # Migrate successful rows written before this status became explicit. Their
        # digest-bound trajectory was just fully validated above, so no model rerun
        # is required.
        data["metrics_evidence_status"] = METRICS_EVIDENCE_COMPLETE
        refreshed = True
    # The refresh re-derives the claim from the ledger, so a row that asserted
    # ``complete`` over a trajectory whose producer reported a lost event has just been
    # weakened. Such a cell is not done -- rerun it rather than resuming a lower bound.
    if data.get("metrics_evidence_status") != METRICS_EVIDENCE_COMPLETE:
        return None
    if refreshed:
        _write_json(path, data)
    try:
        return RunRecord(
            problem_id=data["problem_id"],
            problem_index=data["problem_index"],
            condition=data["condition"],
            seed=data["seed"],
            final_answer=data["final_answer"],
            correct=data["correct"],
            verdict=data["verdict"],
            rounds=data["rounds"],
            termination_reason=data["termination_reason"],
            solver_tool_calls=data["solver_tool_calls"],
            verifier_tool_calls=data["verifier_tool_calls"],
            solver_tool_failures=data["solver_tool_failures"],
            verifier_tool_failures=data["verifier_tool_failures"],
            solver_python_tool_failures=data["solver_python_tool_failures"],
            verifier_python_tool_failures=data["verifier_python_tool_failures"],
            solver_python_tool_repairs=data["solver_python_tool_repairs"],
            verifier_python_tool_repairs=data["verifier_python_tool_repairs"],
            prompt_tokens=data["prompt_tokens"],
            completion_tokens=data["completion_tokens"],
            wall_seconds=data["wall_seconds"],
            trajectory_location=data["trajectory_location"],
            resumed=True,
            # Optional by construction: absent in a vanilla ledger (and in any
            # pre-#160 one), so read them leniently rather than failing the resume.
            plan_mode=data.get("plan_mode"),
            n_branches=data.get("n_branches"),
            vote=data.get("vote"),
            retries_exhausted=(
                tuple(data["retries_exhausted"]) if data.get("retries_exhausted") else None
            ),
        )
    except KeyError:
        return None
