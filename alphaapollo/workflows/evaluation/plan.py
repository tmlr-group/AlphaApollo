# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Decide *what* the matrix will run, before anything runs.

Two pure steps, kept away from execution so both stay cheap to test and cannot
half-apply: bind each public row to its private gold, then expand the bound rows
into cells across conditions and samples.

The binding is the leak boundary. The public dataset is authoritative for the
statement and its order; the private projection of the same prepared build
supplies the gold, joined strictly on ``task_uid``. Statements are compared so a
public file that no longer matches its build can never be scored against an
unrelated answer key.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from alphaapollo.common.grader import get_grader
from alphaapollo.data_preprocess import read_prepared
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    EvaluationRunConfig,
)
from alphaapollo.workflows.evaluation.task import AimeProblem
from alphaapollo.workflows.workflow import WorkflowInput

__all__ = ["Cell", "align_public_inputs_with_private_gold", "expand_cells"]


@dataclass(frozen=True, slots=True)
class Cell:
    problem: AimeProblem
    problem_index: int
    condition: str
    seed: int
    public_input: WorkflowInput | None = None


def align_public_inputs_with_private_gold(
    config: EvaluationRunConfig,
    inputs: Sequence[WorkflowInput],
) -> list[tuple[AimeProblem, WorkflowInput]]:
    """Bind prepared public rows to their private gold without leaking it.

    The public ``RunConfig.dataset`` is authoritative for statement, order, and
    selected split. The private projection of the same prepared build supplies
    the gold, joined strictly on the stable ``task_uid``. Statement equality is
    checked so a changed public file can never be scored against an unrelated
    answer key.
    """

    prepared = config.run.evaluation
    if prepared is None:
        raise EvaluationConfigError(
            "evaluation requires a prepared dataset; set evaluation.dataset_root, "
            "evaluation.source_id, and evaluation.version, and build it with "
            "`python -m alphaapollo.data_preprocess.prepare_aime`"
        )
    try:
        tasks = read_prepared(
            prepared.source_id,
            prepared.version,
            prepared.dataset_root,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise EvaluationConfigError(
            f"could not load prepared dataset {prepared.source_id!r}: {exc}"
        ) from exc
    # Fail before any cell runs if the dataset asks for a grader this build has
    # no implementation for; discovering it per-cell would waste a whole matrix.
    for grader_id in sorted({task.grader_id for task in tasks}):
        try:
            get_grader(grader_id)
        except ValueError as exc:
            raise EvaluationConfigError(str(exc)) from exc
    private_rows = [
        AimeProblem(
            id=task.task_uid,
            problem=task.statement,
            gold_answer=task.answer,
            year=str(task.extra.get("year", "")),
            url=task.source_uri,
            grader_id=task.grader_id,
        )
        for task in tasks
    ]
    by_task_uid = {row.id: row for row in private_rows}
    input_ids = [item.input_id for item in inputs]
    if len(set(input_ids)) != len(input_ids):
        raise EvaluationConfigError("prepared public dataset contains duplicate task_uids")
    if set(input_ids) != set(by_task_uid):
        missing_private = sorted(set(input_ids) - set(by_task_uid))
        orphaned_private = sorted(set(by_task_uid) - set(input_ids))
        raise EvaluationConfigError(
            "public/private task_uid mismatch: "
            f"missing private={missing_private}, orphaned private={orphaned_private}"
        )
    aligned: list[tuple[AimeProblem, WorkflowInput]] = []
    for item in inputs:
        private = by_task_uid[item.input_id]
        if item.problem.strip() != private.problem.strip():
            raise EvaluationConfigError(
                f"prepared dataset input {item.input_id!r} does not match private "
                f"evaluation statement {private.id!r}"
            )
        aligned.append(
            (
                AimeProblem(
                    id=private.id,
                    problem=item.problem,
                    gold_answer=private.gold_answer,
                    year=private.year,
                    url="",
                    grader_id=private.grader_id,
                ),
                item,
            )
        )
    return aligned


def expand_cells(
    task_rows: Sequence[tuple[AimeProblem, WorkflowInput | None]],
    *,
    conditions: Sequence[str],
    k: int,
    seed_base: int,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[Cell]:
    """Expand bound rows into the full ``problems x conditions x k`` cell list.

    ``reverse`` is applied before sharding so a helper instance walking the
    matrix tail-first still covers a disjoint set from the primary instance
    rather than re-running the same shard backwards.
    """

    cells = [
        Cell(
            problem=task,
            problem_index=index,
            condition=condition,
            seed=seed_base + sample,
            public_input=public_input,
        )
        for index, (task, public_input) in enumerate(task_rows)
        for condition in conditions
        for sample in range(k)
    ]
    if reverse:
        cells = list(reversed(cells))
    if shard is not None:
        shard_index, shard_count = shard
        if (
            isinstance(shard_index, bool)
            or isinstance(shard_count, bool)
            or not isinstance(shard_index, int)
            or not isinstance(shard_count, int)
            or shard_count < 1
            or not 0 <= shard_index < shard_count
        ):
            raise ValueError(f"invalid shard {shard!r}: need 0 <= i < n")
        cells = [
            cell for position, cell in enumerate(cells) if position % shard_count == shard_index
        ]
    return cells
