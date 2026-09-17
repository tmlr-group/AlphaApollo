# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Validate external shard assignments and collect canonical episode evidence.

The parent builds EpisodeSpec values once through the existing planner. A
launcher supplies assignments (including assignments made by an upstream
scheduler); this module never samples tasks, changes seeds, starts processes,
writes files, or redefines metric and validity semantics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.reasoning.robotics.controller import EpisodeSpec
from alphaapollo.reasoning.robotics.manifests import (
    EpisodeProjection,
    project_episode_evidence,
    robot_episode_fingerprint,
)


@dataclass(frozen=True, slots=True)
class EpisodePlan:
    """One immutable, ordered schedule with the established episode identities.

    The digest covers order and every EpisodeSpec field through its existing
    fingerprint. Worker counts and assignments deliberately do not enter it.
    The caller retains the RunManifest referenced by each episode; this plan
    does not define a competing experiment identity or upgrade formal scope.
    """

    episodes: tuple[EpisodeSpec, ...]

    def __post_init__(self) -> None:
        _sequence(self.episodes, "episodes")
        episodes = tuple(self.episodes)
        if not episodes:
            raise ValueError("episode plan must not be empty")
        seen: set[str] = set()
        identity: tuple[object, ...] | None = None
        for index, spec in enumerate(episodes):
            if not isinstance(spec, EpisodeSpec):
                raise TypeError(f"episodes[{index}] must be an EpisodeSpec")
            if spec.episode_id in seen:
                raise ValueError(f"duplicate episode ID in plan: {spec.episode_id!r}")
            seen.add(spec.episode_id)
            current = (
                spec.profile_id,
                spec.profile_digest,
                spec.run_manifest_digest,
                spec.driver_identity,
                spec.requested_scope,
                spec.simulator_seed_scope,
            )
            if identity is not None and current != identity:
                raise ValueError(f"episode {spec.episode_id!r} has a different experiment identity")
            identity = current
            _fingerprint(spec)
        object.__setattr__(self, "episodes", episodes)

    @property
    def digest(self) -> str:
        digest = robot_episode_fingerprint(
            {
                "episode_plan_schema_version": 1,
                "episodes": [_fingerprint(spec) for spec in self.episodes],
            }
        )
        assert digest is not None
        return digest


def split(
    plan: EpisodePlan,
    assignments: Sequence[Sequence[str]],
) -> tuple[tuple[EpisodeSpec, ...], ...]:
    """Validate a complete external partition and preserve parent order per shard.

    Empty workers are allowed. Task-environment RNG continuity requires every
    episode of a task to stay on one worker, in its original schedule order.
    An episode-level upstream partition must therefore assign whole tasks when
    this seed scope is used. Unsafe partitions fail before any worker starts.
    """

    if not isinstance(plan, EpisodePlan):
        raise TypeError("plan must be an EpisodePlan")
    _sequence(assignments, "assignments")
    if not assignments:
        raise ValueError("assignments must contain at least one worker")
    expected = {spec.episode_id: spec for spec in plan.episodes}
    owners: dict[str, int] = {}
    tasks: dict[tuple[str, str], int] = {}
    for worker, identifiers in enumerate(assignments):
        _sequence(identifiers, f"assignments[{worker}]")
        for identifier in identifiers:
            if not isinstance(identifier, str):
                raise TypeError("assigned episode IDs must be strings")
            if identifier not in expected:
                raise ValueError(f"unexpected assigned episode ID: {identifier!r}")
            if identifier in owners:
                raise ValueError(f"duplicate assigned episode ID: {identifier!r}")
            owners[identifier] = worker
            spec = expected[identifier]
            if spec.simulator_seed_scope == "task_environment":
                task = (spec.suite, spec.task_uid)
                if task in tasks and tasks[task] != worker:
                    raise ValueError(f"task_environment episodes for {task!r} cannot span workers")
                tasks[task] = worker
    missing = [identifier for identifier in expected if identifier not in owners]
    if missing:
        raise ValueError(f"missing assigned episode IDs: {missing!r}")
    groups: list[list[EpisodeSpec]] = [[] for _ in assignments]
    for spec in plan.episodes:
        groups[owners[spec.episode_id]].append(spec)
    return tuple(tuple(group) for group in groups)


def merge(
    plan: EpisodePlan,
    evidence: Sequence[Mapping[str, Any]],
    *,
    parent_digest: str,
    evaluator_identity: str,
) -> tuple[EpisodeProjection, ...]:
    """Return validated projections in parent order, requiring exact coverage.

    Evidence remains owned by the caller and is never rewritten. A missing
    episode, including one lost to a worker crash, is an incomplete run and
    raises; it is never converted into a synthetic policy failure. Genuine
    invalid episode evidence remains invalid through the existing projection.
    """

    if not isinstance(plan, EpisodePlan):
        raise TypeError("plan must be an EpisodePlan")
    if parent_digest != plan.digest:
        raise ValueError("parent plan digest does not match the frozen episode plan")
    if not isinstance(evaluator_identity, str) or not evaluator_identity.strip():
        raise ValueError("evaluator_identity must be a non-empty string")
    _sequence(evidence, "evidence")
    expected = {spec.episode_id: spec for spec in plan.episodes}
    collected: dict[str, EpisodeProjection] = {}
    for index, payload in enumerate(evidence):
        if not isinstance(payload, Mapping):
            raise TypeError(f"evidence[{index}] must be a mapping")
        episode = payload.get("episode")
        if not isinstance(episode, Mapping):
            raise ValueError(f"evidence[{index}] has no episode identity")
        identifier = episode.get("episode_id")
        if not isinstance(identifier, str) or identifier not in expected:
            raise ValueError(f"unexpected result episode ID: {identifier!r}")
        if identifier in collected:
            raise ValueError(f"duplicate result episode ID: {identifier!r}")
        projection = project_episode_evidence(
            payload,
            expected_fingerprint=_fingerprint(expected[identifier]),
            evaluator_identity=evaluator_identity,
        )
        if projection is None:
            raise ValueError(f"episode {identifier!r} has mismatched identity or invalid evidence")
        collected[identifier] = projection
    missing = [identifier for identifier in expected if identifier not in collected]
    if missing:
        raise ValueError(f"missing result episode IDs (incomplete run): {missing!r}")
    return tuple(collected[spec.episode_id] for spec in plan.episodes)


def _sequence(value: object, name: str) -> None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence")


def _fingerprint(spec: EpisodeSpec) -> str:
    fingerprint = robot_episode_fingerprint(spec.to_dict())
    if fingerprint is None:
        raise ValueError(f"episode {spec.episode_id!r} has no stable JSON fingerprint")
    return fingerprint
