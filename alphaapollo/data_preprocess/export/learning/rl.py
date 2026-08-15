"""Export prepared records into the RL row shape verl's reader consumes.

The seven columns match what AlphaApollo v2's ``prepare_rl_training_data.py`` emitted,
which is what the training side already consumes.

One deliberate difference: v2 hard-coded its system prompt and user prefix as module
constants, so changing a prompt meant regenerating the dataset. A prompt is an
experiment variable, not a property of a problem, so it is a parameter here and the
prepared records stay prompt-free.

This module emits plain dicts and imports nothing from Learning, which is what keeps
the preprocessing package free of a dependency on its own consumer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from alphaapollo.data_preprocess.export.base import (
    render_prompt_messages,
    write_parquet,
)
from alphaapollo.data_preprocess.identity import canonical_json
from alphaapollo.data_preprocess.records import PreparedTask

__all__ = [
    "VERL_COLUMNS",
    "VerlTarget",
    "to_verl_row",
    "to_verl_rows",
    "write_verl_parquet",
]

VERL_COLUMNS = (
    "data_source",
    "prompt",
    "ability",
    "reward_model",
    "extra_info",
    "metadata",
    "env_kwargs",
)


def to_verl_row(
    task: PreparedTask,
    *,
    system_prompt: str | None = None,
    user_template: str = "{statement}",
    prompt_ref: str | None = None,
    ability: str | None = None,
    reward_style: str = "rule",
) -> dict[str, Any]:
    """Map one prepared task onto verl's row schema.

    The user message is the source's own prompt when it ships one, and the rendered
    template otherwise. ``system_prompt`` is omitted entirely when unset rather than
    filled with a house default, so nothing invents an instruction the data never had.

    ``ability`` defaults to the task's declared domain, so a math source needs no
    per-source constant the way v2 did.
    """

    statement = task.public.statement
    ground_truth = task.private.answer
    data_source = task.identity.source_id
    messages, prompt_provenance = render_prompt_messages(
        task,
        system_prompt=system_prompt,
        user_template=user_template,
        prompt_ref=prompt_ref,
    )
    return {
        "data_source": data_source,
        "prompt": messages,
        "ability": ability or task.public.domain,
        "reward_model": {"style": reward_style, "ground_truth": ground_truth},
        "extra_info": {
            "split": task.identity.split,
            "index": task.identity.source_order,
            "task_uid": task.identity.task_uid,
            "question": statement,
            "ground_truth": ground_truth,
            "gt_traj": task.private.reference_solution,
            "data_source": data_source,
            # The prompt is not dataset content, so the row records which one built it.
            **prompt_provenance,
        },
        # v2 carried arbitrary per-record metadata as a JSON string; `extra` is ours.
        "metadata": canonical_json(dict(task.private.extra)) if task.private.extra else None,
        "env_kwargs": {
            "question": statement,
            "ground_truth": ground_truth,
            "gt_traj": task.private.reference_solution,
            "data_source": data_source,
            **dict(task.private.env_payload),
        },
    }


def to_verl_rows(
    tasks: Iterable[PreparedTask],
    *,
    system_prompt: str | None = None,
    user_template: str = "{statement}",
    prompt_ref: str | None = None,
    ability: str | None = None,
    reward_style: str = "rule",
) -> list[dict[str, Any]]:
    return [
        to_verl_row(
            task,
            system_prompt=system_prompt,
            user_template=user_template,
            prompt_ref=prompt_ref,
            ability=ability,
            reward_style=reward_style,
        )
        for task in tasks
    ]


def write_verl_parquet(rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
    """Write rows as Parquet, the format ``create_rl_dataset`` expects."""

    return write_parquet(rows, destination)


@dataclass(frozen=True, slots=True)
class VerlTarget:
    """verl RL training rows.

    ``system_prompt`` is optional and has no house default. v2 hard-coded one, which
    made the instruction a property of the dataset rather than of the experiment.
    """

    target_id: ClassVar[str] = "verl"
    file_suffix: ClassVar[str] = ".parquet"
    # Ground truth rides in `reward_model` / `env_kwargs`, never in `prompt`.
    emits_private: ClassVar[bool] = True

    system_prompt: str | None = None
    user_template: str = "{statement}"
    ability: str | None = None
    reward_style: str = "rule"
    prompt_ref: str | None = None

    def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
        return to_verl_rows(
            tasks,
            system_prompt=self.system_prompt,
            user_template=self.user_template,
            prompt_ref=self.prompt_ref,
            ability=self.ability,
            reward_style=self.reward_style,
        )

    def write(self, rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
        return write_parquet(rows, destination)
