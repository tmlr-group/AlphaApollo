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
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.reasoning.eval.aime import (
    DATASETS,
    AimeProblem,
    check_aime_answer,
    load_dataset,
)
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows.build import (
    ToolExecutorFactory,
    backend_for_role,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import WorkflowConfig, config_digest
from alphaapollo.schema import Domain, ProblemView

__all__ = ["RunRecord", "run_batch"]

ProgressFn = Callable[["RunRecord"], None]

_SUPPORTED_DATASETS = frozenset(DATASETS)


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
    solver_tool_repairs: int
    verifier_tool_repairs: int
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    trajectory_location: str
    resumed: bool

    def to_json(self) -> dict:
        data = {k: getattr(self, k) for k in self.__slots__ if k != "resumed"}
        return data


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
    run_dir = root / cell.condition / f"p{cell.problem_index:04d}" / f"sample-{cell.seed:03d}"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    fingerprint = _problem_fingerprint(cell.problem)

    if resume and result_path.exists():
        cached = _load_record(result_path, cell, expected_digest, fingerprint, traj_path)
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
    try:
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
        result = workflow.run(view)
    except Exception as exc:  # noqa: BLE001 - one flaky run must not sink the batch
        # Persist a typed-failure record instead of crashing: over 1,920 live runs a
        # transient backend error is near-certain, and #154 §4.7 requires 32 completed
        # or explicitly-typed-failure runs per cell, plus resume must not lose progress.
        wall = time.perf_counter() - start
        error_msg = f"{type(exc).__name__}: {exc}"
        record = _failure_record(cell, wall, traj_path)
        _write_result(result_path, record, cell, expected_digest, fingerprint, error=error_msg)
        return record
    finally:
        store.close()
    wall = time.perf_counter() - start

    # Scoring runs OUTSIDE workflow.run's try, so guard it too: an evaluator error
    # (e.g. a pathological boxed answer) must produce a typed-failure record for this
    # cell, never propagate and abort the whole threaded batch.
    try:
        correct = check_aime_answer(result.final_answer, cell.problem.gold_answer)
    except Exception as exc:  # noqa: BLE001 - keep evaluator errors cell-local
        record = _failure_record(cell, wall, traj_path)
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"scoring: {type(exc).__name__}: {exc}",
        )
        return record
    record = RunRecord(
        problem_id=cell.problem.id,
        problem_index=cell.problem_index,
        condition=cell.condition,
        seed=cell.seed,
        final_answer=result.final_answer,
        correct=correct,
        verdict=result.verdict,
        rounds=result.rounds,
        termination_reason=result.termination_reason,
        solver_tool_calls=result.solver_tool_calls,
        verifier_tool_calls=result.verifier_tool_calls,
        solver_tool_failures=result.solver_tool_failures,
        verifier_tool_failures=result.verifier_tool_failures,
        solver_tool_repairs=result.solver_tool_repairs,
        verifier_tool_repairs=result.verifier_tool_repairs,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        wall_seconds=wall,
        # Normalized to the same absolute jsonl path a failure record carries, so a
        # downstream ledger resolves one consistent form for every row.
        trajectory_location=str(traj_path),
        resumed=False,
    )
    _write_result(result_path, record, cell, expected_digest, fingerprint, error=None)
    return record


def _failure_record(cell: _Cell, wall: float, traj_path: Path) -> RunRecord:
    return RunRecord(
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
        solver_tool_repairs=0,
        verifier_tool_repairs=0,
        prompt_tokens=0,
        completion_tokens=0,
        wall_seconds=wall,
        # Same location string a success record would carry (the store's jsonl path),
        # so consumers see one consistent form.
        trajectory_location=str(traj_path),
        resumed=False,
    )


def _write_result(
    path: Path,
    record: RunRecord,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    *,
    error: str | None,
) -> None:
    payload = {
        **record.to_json(),
        "gold_answer": cell.problem.gold_answer,  # eval-side bookkeeping, out of loop
        "config_digest": expected_digest,
        "problem_fingerprint": fingerprint,  # content hash: statement + gold
    }
    if error is not None:
        payload["error"] = error
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_record(
    path: Path,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    traj_path: Path,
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
    # A cached score is only complete if its trajectory evidence still exists and is
    # non-empty: after a deleted/emptied traj.jsonl the cell must be recreated, not
    # reported as resumed with missing evidence.
    if not (traj_path.exists() and traj_path.stat().st_size > 0):
        return None
    # A typed-failure record means "not completed yet", not "done". Reruns (e.g. after
    # a transient server outage) must retry it, otherwise a single hiccup becomes a
    # permanent error that only --no-resume can clear (throwing away every good run).
    if data.get("termination_reason") == "error":
        return None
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
            solver_tool_repairs=data["solver_tool_repairs"],
            verifier_tool_repairs=data["verifier_tool_repairs"],
            prompt_tokens=data["prompt_tokens"],
            completion_tokens=data["completion_tokens"],
            wall_seconds=data["wall_seconds"],
            trajectory_location=data["trajectory_location"],
            resumed=True,
        )
    except KeyError:
        return None
