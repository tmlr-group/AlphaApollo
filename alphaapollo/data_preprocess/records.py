"""Prepared task records and their public/private persisted projections.

A task is split by *reader*, not by data type. ``PublicInput`` is the only face a
prompt may contain; everything else is private, including provenance URLs, which for
AIME point at pages that publish the answer.

These records deliberately import nothing from consumers (no ``Domain``, no
``ProblemView``): the store has to stay consumer-neutral, or it is just a second
place the same coupling lives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GradingSpec",
    "Lineage",
    "PreparedTask",
    "PrivateGroundTruth",
    "PrivateTask",
    "PublicInput",
    "PublicTask",
    "TaskIdentity",
    "PUBLIC_FIELDS",
    "PRIVATE_FIELDS",
    "join_task",
    "public_row",
    "public_task",
    "public_task_from_row",
    "private_row",
    "private_task",
    "private_task_from_row",
    "task_from_rows",
]


@dataclass(frozen=True, slots=True)
class TaskIdentity:
    """Which task this is. Carries no problem content."""

    task_uid: str
    source_id: str
    source_record_id: str
    source_order: int
    split: str
    group_id: str | None = None


@dataclass(frozen=True, slots=True)
class PublicInput:
    """Model-visible face. The only one allowed into a prompt.

    ``prompt`` is the rendered instruction where a source ships one. Preprocessing
    neither invents it nor requires it: a source that has one is recorded verbatim,
    and a source that has none leaves it empty for a consumer to render.
    """

    statement: str
    constraints: tuple[str, ...] = ()
    domain: str = "math"
    prompt: str = ""


@dataclass(frozen=True, slots=True)
class PrivateGroundTruth:
    """Environment- and scorer-only face.

    ``solution`` is the reference derivation where a source ships one. It is separate
    from ``answer`` because a scorer compares answers while a distillation target needs
    the whole trajectory, and because a solution leaks far more if it ever reaches a
    prompt.

    ``extra`` holds every raw field the adapter did not map, so the persisted pair
    round-trips the source record losslessly. Unmapped fields default to private
    because a field nobody classified is not a field anybody cleared for a prompt.
    """

    answer: str
    answer_type: str
    solution: str = ""
    env_payload: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GradingSpec:
    """Evaluator configuration. ``grader_id`` names an implementation living elsewhere."""

    grader_id: str
    answer_space: Mapping[str, Any] = field(default_factory=dict)
    grader_params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Lineage:
    """Where the record came from and what built it.

    ``raw_digest`` answers "did upstream change", ``builder_version`` answers "did our
    conversion change". Neither alone can tell the two apart.
    """

    source_uri: str
    source_revision: str
    license: str
    raw_digest: str
    builder_version: str


@dataclass(frozen=True, slots=True)
class PreparedTask:
    """What a source adapter yields. Never persisted as a single file."""

    identity: TaskIdentity
    public: PublicInput
    private: PrivateGroundTruth
    grading: GradingSpec
    lineage: Lineage


@dataclass(frozen=True, slots=True)
class PublicTask:
    """What a prompt-building path is allowed to hold.

    Its attribute names are a prefix of :class:`PreparedTask`, so code written against
    ``task.identity`` and ``task.public`` reads either without a branch.
    """

    identity: TaskIdentity
    public: PublicInput


@dataclass(frozen=True, slots=True)
class PrivateTask:
    """The half a scorer needs, joined back to the public half by ``task_uid``."""

    task_uid: str
    private: PrivateGroundTruth
    grading: GradingSpec
    lineage: Lineage


# Closed allowlists. `validate` rejects any persisted row carrying a key outside these,
# which is what makes "no gold in the public file" checkable rather than reviewable.
PUBLIC_FIELDS = frozenset(
    {
        "task_uid",
        "source_id",
        "source_record_id",
        "source_order",
        "split",
        "group_id",
        "domain",
        "statement",
        "constraints",
        "prompt",
    }
)

PRIVATE_FIELDS = frozenset(
    {
        "task_uid",
        "answer",
        "answer_type",
        "solution",
        "env_payload",
        "extra",
        "grader_id",
        "answer_space",
        "grader_params",
        "source_uri",
        "source_revision",
        "license",
        "raw_digest",
        "builder_version",
    }
)


def public_row(task: PreparedTask) -> dict[str, Any]:
    return {
        "task_uid": task.identity.task_uid,
        "source_id": task.identity.source_id,
        "source_record_id": task.identity.source_record_id,
        "source_order": task.identity.source_order,
        "split": task.identity.split,
        "group_id": task.identity.group_id,
        "domain": task.public.domain,
        "statement": task.public.statement,
        "constraints": list(task.public.constraints),
        "prompt": task.public.prompt,
    }


def private_row(task: PreparedTask) -> dict[str, Any]:
    return {
        "task_uid": task.identity.task_uid,
        "answer": task.private.answer,
        "answer_type": task.private.answer_type,
        "solution": task.private.solution,
        "env_payload": dict(task.private.env_payload),
        "extra": dict(task.private.extra),
        "grader_id": task.grading.grader_id,
        "answer_space": dict(task.grading.answer_space),
        "grader_params": dict(task.grading.grader_params),
        "source_uri": task.lineage.source_uri,
        "source_revision": task.lineage.source_revision,
        "license": task.lineage.license,
        "raw_digest": task.lineage.raw_digest,
        "builder_version": task.lineage.builder_version,
    }


def task_from_rows(public: Mapping[str, Any], private: Mapping[str, Any]) -> PreparedTask:
    return join_task(public_task_from_row(public), private_task_from_row(private))


def public_task(task: PreparedTask) -> PublicTask:
    return PublicTask(identity=task.identity, public=task.public)


def private_task(task: PreparedTask) -> PrivateTask:
    return PrivateTask(
        task_uid=task.identity.task_uid,
        private=task.private,
        grading=task.grading,
        lineage=task.lineage,
    )


def join_task(public: PublicTask, private: PrivateTask) -> PreparedTask:
    if public.identity.task_uid != private.task_uid:
        raise ValueError(f"cannot join task {public.identity.task_uid!r} with {private.task_uid!r}")
    return PreparedTask(
        identity=public.identity,
        public=public.public,
        private=private.private,
        grading=private.grading,
        lineage=private.lineage,
    )


def public_task_from_row(row: Mapping[str, Any]) -> PublicTask:
    return PublicTask(
        identity=TaskIdentity(
            task_uid=row["task_uid"],
            source_id=row["source_id"],
            source_record_id=row["source_record_id"],
            source_order=row["source_order"],
            split=row["split"],
            group_id=row["group_id"],
        ),
        public=PublicInput(
            statement=row["statement"],
            constraints=tuple(row["constraints"]),
            domain=row["domain"],
            prompt=row.get("prompt", ""),
        ),
    )


def private_task_from_row(row: Mapping[str, Any]) -> PrivateTask:
    return PrivateTask(
        task_uid=row["task_uid"],
        private=PrivateGroundTruth(
            answer=row["answer"],
            answer_type=row["answer_type"],
            solution=row.get("solution", ""),
            env_payload=dict(row["env_payload"]),
            extra=dict(row["extra"]),
        ),
        grading=GradingSpec(
            grader_id=row["grader_id"],
            answer_space=dict(row["answer_space"]),
            grader_params=dict(row["grader_params"]),
        ),
        lineage=Lineage(
            source_uri=row["source_uri"],
            source_revision=row["source_revision"],
            license=row["license"],
            raw_digest=row["raw_digest"],
            builder_version=row["builder_version"],
        ),
    )
