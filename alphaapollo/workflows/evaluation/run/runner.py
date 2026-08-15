# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Schedule the evaluation matrix and hand each cell to the executor.

This module owns only orchestration: validate the whole experiment before a
single cell is created, plan the cells, then run them concurrently and resumably.
Deciding *what* to run lives in ``plan``, running one cell lives in ``cell``, and
the stored row lives in ``record``.

The upfront validation is deliberate. A mixed matrix must never complete its
no_tool rows and only then discover that a labelled tool arm was silently
executed without tools.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from alphaapollo.workflows.evaluation.aime import AimeProblem
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    coerce_config,
    config_digest,
    run_config_for_cell,
)
from alphaapollo.workflows.evaluation.plan import (
    Cell,
    align_public_inputs_with_private_gold,
    expand_cells,
)
from alphaapollo.workflows.evaluation.run.cell import run_cell, supported_plan_modes
from alphaapollo.workflows.evaluation.run.record import RESULT_SCHEMA_VERSION, RunRecord
from alphaapollo.workflows.evaluation.trajectory_metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
)
from alphaapollo.workflows.main import load_prepared_inputs
from alphaapollo.workflows.workflow import WorkflowInput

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


def run_batch(
    config: object,
    *,
    workdir: str | Path,
    problems: list[AimeProblem] | None = None,
    tool_executor_factory: object | None = None,
    resume: bool = True,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[RunRecord]:
    """Run ``problems x conditions x k`` through canonical Workflows, resumably."""

    normalized = coerce_config(config)
    evaluation = normalized.evaluation
    if tool_executor_factory is not None:
        raise EvaluationConfigError(
            "tool_executor_factory is a legacy execution injection; canonical tool "
            "composition is owned by #186"
        )
    # Validate the whole experiment before creating any cell.  A mixed matrix must
    # never complete no_tool rows and then discover that a labelled tool arm was
    # silently executed without tools.
    for condition in evaluation.conditions:
        run_config_for_cell(
            normalized,
            run_dir=Path(workdir) / ".preflight",
            condition=condition,
            seed=evaluation.seed_base,
        )

    task_rows: list[tuple[AimeProblem, WorkflowInput | None]]
    if problems is not None:
        task_rows = [(problem, None) for problem in problems]
    else:
        task_rows = align_public_inputs_with_private_gold(
            normalized,
            load_prepared_inputs(normalized.run),
        )
    if evaluation.limit is not None:
        task_rows = task_rows[: evaluation.limit]

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    cells = expand_cells(
        task_rows,
        conditions=evaluation.conditions,
        k=evaluation.k,
        seed_base=evaluation.seed_base,
        shard=shard,
        reverse=reverse,
    )

    expected_digest = config_digest(normalized)

    def execute(cell: Cell) -> RunRecord:
        record = run_cell(
            normalized,
            cell,
            root=root,
            tool_executor_factory=None,
            resume=resume,
            expected_digest=expected_digest,
        )
        if progress is not None:
            progress(record)
        return record

    workers = min(evaluation.concurrency, len(cells)) or 1
    if workers == 1:
        return [execute(cell) for cell in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, cells))
