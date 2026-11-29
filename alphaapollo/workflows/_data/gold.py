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

"""Public/private gold isolation, prepared task alignment, and cell expansion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.records.workflow.summary import ScoredTask
from alphaapollo.workflows.config import ConfigError, RunConfig


@dataclass(frozen=True, slots=True)
class Cell:
    """One public/scored task bound to one runtime seed.

    ``public_input`` is the prepared public row this cell was expanded from. It
    is absent only on the programmatic ``run.run_batch(problems=...)`` path; see
    :attr:`injected` for what that absence is allowed to mean.
    """

    problem: ScoredTask
    problem_index: int
    condition: str
    seed: int
    public_input: WorkflowInput | None = None

    @property
    def injected(self) -> bool:
        """True when a caller supplied this cell's task programmatically.

        Two unrelated decisions read this one fact, so it is named rather than
        spelled ``public_input is None`` at each site:

        * ``scoring.run_cell`` has to synthesize the model's ``WorkflowInput``
          from the gold-bearing ``ScoredTask``'s public projection, because
          there is no prepared public row to send instead.
        * ``scoring.run_cell`` scores the cell even without a ``scoring:``
          block, because an injected task's ``gold_answer`` came from the
          caller rather than from a prepared private dataset that a
          ``scoring:`` block would have had to name.
        """

        return self.public_input is None


# ``PreparedExample.extra`` is a PRIVATE column (see
# ``data_preprocess.core.PRIVATE_FIELDS``) and an unbounded one: ``prepare_aime``
# fills it with every raw column it did not map, so a source row carrying a
# ``solution`` field puts the worked solution -- answer included -- in there, and
# ``prepare_custom_data`` fills it with whatever ``metadata_keys`` an operator
# named. Copying it wholesale into ``ScoredTask.metadata`` would therefore hand
# the model strictly more than the old ``year`` field did, and would do it
# silently the first time someone prepares a dataset with a richer source row.
# So the crossing is an allowlist: a key is model-visible only once it is named
# here, and naming one is the moment to check that it cannot imply the answer.
_PUBLIC_TASK_METADATA_KEYS = frozenset({"year"})


def _public_task_metadata(extra: Mapping[str, object]) -> dict[str, str]:
    """Project a private prepared row's ``extra`` onto its model-visible keys."""

    return {
        key: str(extra[key])
        for key in sorted(_PUBLIC_TASK_METADATA_KEYS)
        if extra.get(key) not in (None, "")
    }


def align_public_inputs_with_private_gold(
    config: RunConfig,
    inputs: Sequence[WorkflowInput],
) -> list[tuple[ScoredTask, WorkflowInput]]:
    """Bind prepared public rows to their private gold without leaking it.

    The public ``RunConfig.dataset`` is authoritative for statement, order, and
    selected split. The private projection of the same prepared build supplies
    the gold, joined strictly on the stable ``task_uid``. Statement equality is
    checked so a changed public file can never be scored against an unrelated
    answer key.
    """

    from alphadiana.data_preprocess.io import read_prepared
    from alphadiana.scorer.formal.registry import require_offline_grader

    prepared = config.scoring
    if prepared is None:
        raise ConfigError(
            "scoring requires a private prepared dataset; set scoring.dataset_root, "
            "scoring.source_id, and scoring.version"
        )
    try:
        tasks = read_prepared(
            prepared.source_id,
            prepared.version,
            prepared.dataset_root,
            split=config.dataset.split,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise ConfigError(f"could not load prepared dataset {prepared.source_id!r}: {exc}") from exc
    # Fail before any cell runs if the dataset asks for a grader this build has
    # no implementation for, or for one whose verdict the offline scorer cannot
    # produce at all; discovering either per-cell would waste the run.
    for grader_id in sorted({task.grader_id for task in tasks}):
        try:
            require_offline_grader(grader_id)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    private_rows = [
        ScoredTask(
            id=task.task_uid,
            problem=task.statement,
            gold_answer=task.answer,
            metadata=_public_task_metadata(task.extra),
            grader_id=task.grader_id,
        )
        for task in tasks
    ]
    by_task_uid = {row.id: row for row in private_rows}
    input_ids = [item.input_id for item in inputs]
    if len(set(input_ids)) != len(input_ids):
        raise ConfigError("prepared public dataset contains duplicate task_uids")
    if set(input_ids) != set(by_task_uid):
        missing_private = sorted(set(input_ids) - set(by_task_uid))
        orphaned_private = sorted(set(by_task_uid) - set(input_ids))
        raise ConfigError(
            "public/private task_uid mismatch: "
            f"missing private={missing_private}, orphaned private={orphaned_private}"
        )
    aligned: list[tuple[ScoredTask, WorkflowInput]] = []
    for item in inputs:
        private = by_task_uid[item.input_id]
        if item.problem.strip() != private.problem.strip():
            raise ConfigError(
                f"prepared dataset input {item.input_id!r} does not match private "
                f"scoring statement {private.id!r}"
            )
        # Rebuilt on purpose, and this is load-bearing rather than redundant.
        # ``scoring.run_cell`` falls back to building a ``WorkflowInput`` out of
        # this task when no public input was injected, so whatever sits in these
        # fields can reach the model's process. Carrying the public ``problem``
        # (already checked equal above) means that path can only ever surface
        # public text; ``metadata`` was already narrowed to the allowlist above.
        # Collapsing this into ``private`` would look like a simplification and
        # would open a leak.
        aligned.append(
            (
                ScoredTask(
                    id=private.id,
                    problem=item.problem,
                    gold_answer=private.gold_answer,
                    metadata=private.metadata,
                    grader_id=private.grader_id,
                ),
                item,
            )
        )
    return aligned


def expand_cells(
    task_rows: Sequence[tuple[ScoredTask, WorkflowInput | None]],
    *,
    conditions: Sequence[str],
    k: int,
    seed_base: int,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[Cell]:
    """Expand bound rows into the full ``problems x conditions x k`` cell list.

    Shards select cells in canonical order. ``reverse`` changes only the
    execution order within the selected shard.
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
    if reverse:
        cells.reverse()
    return cells
