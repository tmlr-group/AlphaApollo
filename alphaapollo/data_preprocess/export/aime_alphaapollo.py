"""Export prepared records in the flat shape AlphaApollo's AIME eval loader reads.

A preset, not a construction kit. The tag names one fixed schema —
``{id, problem, answer, url, year}`` — so a caller picks a consumer, never assembles
one field at a time. Configurable field names would push the schema decision to every
call site, which is the coupling this package exists to remove.

The output recombines the public and private faces by design, because that is what the
pre-existing loader expects. A file written this way is a consumer's input, never a
source of truth: it carries the answer and a provenance URL that both resolve to the
answer, so it must not be fed to a prompt-building path.

Keys are emitted in the upstream order rather than sorted, since the point is to
reproduce an existing schema byte for byte. The order is fixed, so output stays
deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from alphaapollo.data_preprocess.records import PreparedTask

__all__ = ["AIME_ALPHAAPOLLO_COLUMNS", "AimeAlphaApolloTarget", "to_aime_alphaapollo_rows"]

AIME_ALPHAAPOLLO_COLUMNS = ("id", "problem", "answer", "url", "year")


def to_aime_alphaapollo_rows(tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
    return [
        {
            "id": task.identity.source_record_id,
            "problem": task.public.statement,
            "answer": task.private.answer,
            "url": task.lineage.source_uri,
            "year": str(task.private.extra.get("year", "")),
        }
        for task in tasks
    ]


@dataclass(frozen=True, slots=True)
class AimeAlphaApolloTarget:
    """The record shape ``alphaapollo.reasoning.eval.aime`` loads."""

    target_id: ClassVar[str] = "aime_alphaapollo"
    file_suffix: ClassVar[str] = ".jsonl"
    emits_private: ClassVar[bool] = True

    def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
        return to_aime_alphaapollo_rows(tasks)

    def write(self, rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "".join(f"{json.dumps(dict(row), ensure_ascii=False)}\n" for row in rows),
            encoding="utf-8",
        )
        return destination
