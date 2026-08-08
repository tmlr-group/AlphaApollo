# Copyright 2026 TMLR Group

"""TEMPORARY COMPATIBILITY memories for legacy Learning environment managers.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step(). This module is deliberately not a public API.
"""

from __future__ import annotations

from typing import Any


class SimpleMemory:
    def __init__(self) -> None:
        self._data: list[list[dict[str, Any]]] = []
        self._keys: list[str] | None = None

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        return self._data[index]

    def reset(self, batch_size: int) -> None:
        self._data = [[] for _ in range(batch_size)]
        self._keys = None

    def store(self, record: dict[str, list[Any]]) -> None:
        keys = list(record)
        if self._keys is None:
            self._keys = keys
        if keys != self._keys:
            raise ValueError(f"memory keys changed from {self._keys!r} to {keys!r}")
        for index in range(len(self._data)):
            self._data[index].append({key: record[key][index] for key in keys})

    def fetch(
        self,
        history_length: int,
        *,
        obs_key: str = "text_obs",
        action_key: str = "action",
    ) -> tuple[list[str], list[int]]:
        contexts: list[str] = []
        lengths: list[int] = []
        for records in self._data:
            recent = records[-history_length:] if history_length else []
            start = len(records) - len(recent)
            lines = [
                f"[Action {start + offset + 1}: '{item[action_key]}', "
                f"Observation {start + offset + 1}: '{item[obs_key]}']"
                for offset, item in enumerate(recent)
            ]
            contexts.append("\n".join(lines))
            lengths.append(len(recent))
        return contexts, lengths


class SearchMemory(SimpleMemory):
    def fetch(
        self,
        history_length: int,
        *,
        obs_key: str,
        action_key: str,
    ) -> tuple[list[str], list[int]]:
        contexts: list[str] = []
        lengths: list[int] = []
        for records in self._data:
            recent = records[-history_length:] if history_length else []
            start = len(records) - len(recent)
            lines = [
                f"Step {start + offset + 1}:{item[action_key]} {item[obs_key]}"
                for offset, item in enumerate(recent)
            ]
            contexts.append("\n".join(lines))
            lengths.append(len(recent))
        return contexts, lengths


__all__ = ["SearchMemory", "SimpleMemory"]
