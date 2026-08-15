"""Export prepared records as supervised fine-tuning conversations.

A second target, and the reason the export side is an abstraction rather than one
function: SFT needs the reference derivation, writes JSONL rather than Parquet, and
must skip tasks that have no solution. None of that fits verl's row shape.

Tasks without a ``solution`` are dropped rather than filled with the bare answer,
because training on "the answer is 42" with no derivation teaches the model to guess.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from alphaapollo.data_preprocess.export.base import (
    render_prompt_messages,
    write_jsonl,
)
from alphaapollo.data_preprocess.records import PreparedTask

__all__ = ["SftTarget", "to_sft_rows"]


def to_sft_rows(
    tasks: Iterable[PreparedTask],
    *,
    system_prompt: str | None = None,
    user_template: str = "{statement}",
    prompt_ref: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if not task.private.reference_solution.strip():
            continue
        messages, provenance = render_prompt_messages(
            task,
            system_prompt=system_prompt,
            user_template=user_template,
            prompt_ref=prompt_ref,
        )
        messages.append({"role": "assistant", "content": task.private.reference_solution})
        rows.append(
            {
                "data_source": task.identity.source_id,
                "task_uid": task.identity.task_uid,
                **provenance,
                "messages": messages,
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class SftTarget:
    """Chat-formatted supervised examples, one JSON object per line."""

    target_id: ClassVar[str] = "sft"
    file_suffix: ClassVar[str] = ".jsonl"
    # The assistant turn is the reference solution.
    emits_private: ClassVar[bool] = True

    system_prompt: str | None = None
    user_template: str = "{statement}"
    prompt_ref: str | None = None

    def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
        return to_sft_rows(
            tasks,
            system_prompt=self.system_prompt,
            user_template=self.user_template,
            prompt_ref=self.prompt_ref,
        )

    def write(self, rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
        return write_jsonl(rows, destination)
