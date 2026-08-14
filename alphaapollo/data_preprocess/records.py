"""Prepared task records and their public/private persisted projections.

A task is split by *reader*, not by data type. ``PublicInput`` is the only face a
prompt may contain; everything else is private, including provenance URLs, which for
AIME point at pages that publish the answer.

These are Pydantic models with ``extra="forbid"``: this is a long-lived on-disk and
cross-module contract, so an unknown field is a schema drift to reject rather than a
value to carry silently.

They deliberately import nothing from consumers (no ``Domain``, no ``ProblemView``):
the store has to stay consumer-neutral, or it is just a second place the same coupling
lives.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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

_STRICT = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)


class TaskIdentity(BaseModel):
    """Which task this is. Carries no problem content.

    ``group_id`` is a *source-level* grouping key for related records or problem
    variants. It is not a runtime rollout group: training derives those from
    ``task_uid`` at rollout time, where the group size is a training parameter.
    """

    model_config = _STRICT

    task_uid: str
    source_id: str
    source_record_id: str
    source_order: int = Field(ge=0)
    split: str
    group_id: str | None = None


class PublicInput(BaseModel):
    """Model-visible face. The only one allowed into a prompt.

    ``prompt`` is the rendered instruction where a source ships one. Preprocessing
    neither invents it nor requires it: a source that has one is recorded verbatim,
    and a source that has none leaves it empty for a consumer to render.
    """

    model_config = _STRICT

    statement: str
    constraints: tuple[str, ...] = ()
    domain: str = "math"
    prompt: str = ""


class PrivateGroundTruth(BaseModel):
    """Environment- and scorer-only face.

    ``reference_solution`` is a solution trace the *source* shipped. It is distinct
    from a rollout trajectory generated at run time, and separate from ``answer``
    because a scorer compares answers while a distillation target needs the whole
    derivation.

    ``extra`` holds every raw field the adapter did not map, so the persisted pair
    round-trips the source record losslessly. Unmapped fields default to private
    because a field nobody classified is not a field anybody cleared for a prompt.
    """

    model_config = _STRICT

    answer: str
    answer_type: str
    reference_solution: str = ""
    env_payload: Mapping[str, Any] = Field(default_factory=dict)
    extra: Mapping[str, Any] = Field(default_factory=dict)


class GradingSpec(BaseModel):
    """Evaluator configuration. ``grader_id`` names an implementation living elsewhere.

    ``answer_type`` on the private face describes how the *reference answer* is
    represented; ``answer_space`` here describes the domain a *candidate* answer must
    fall in, and the constraints a grader applies. They stay separate because a source
    can ship one representation while accepting several equivalent forms.
    """

    model_config = _STRICT

    grader_id: str
    answer_space: Mapping[str, Any] = Field(default_factory=dict)
    grader_params: Mapping[str, Any] = Field(default_factory=dict)


class Lineage(BaseModel):
    """Where the record came from and what built it.

    ``raw_digest`` answers "did upstream change", ``builder_version`` answers "did our
    conversion change". Neither alone can tell the two apart.

    Licensing is three fields because the dataset and the material it packages are not
    the same asset: MathArena publishes AIME problems under its own dataset terms while
    the problems themselves belong to the MAA. Recording what is verifiable beats
    marking the whole source unknown.
    """

    model_config = _STRICT

    source_uri: str
    source_revision: str
    dataset_license: str
    original_content_owner: str = "unverified"
    original_content_license: str = "unverified"
    raw_digest: str
    builder_version: str


class PreparedTask(BaseModel):
    """What a source adapter yields. Never persisted as a single file."""

    model_config = _STRICT

    identity: TaskIdentity
    public: PublicInput
    private: PrivateGroundTruth
    grading: GradingSpec
    lineage: Lineage


class PublicTask(BaseModel):
    """What a prompt-building path is allowed to hold.

    Its attribute names are a prefix of :class:`PreparedTask`, so code written against
    ``task.identity`` and ``task.public`` reads either without a branch.
    """

    model_config = _STRICT

    identity: TaskIdentity
    public: PublicInput


class PrivateTask(BaseModel):
    """The half a scorer needs, joined back to the public half by ``task_uid``."""

    model_config = _STRICT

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
        "reference_solution",
        "env_payload",
        "extra",
        "grader_id",
        "answer_space",
        "grader_params",
        "source_uri",
        "source_revision",
        "dataset_license",
        "original_content_owner",
        "original_content_license",
        "raw_digest",
        "builder_version",
    }
)


# Written by every projection, so a row lacking one is truncated rather than older.
_OPTIONAL_ROW_FIELDS: frozenset[str] = frozenset()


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
        "reference_solution": task.private.reference_solution,
        "env_payload": dict(task.private.env_payload),
        "extra": dict(task.private.extra),
        "grader_id": task.grading.grader_id,
        "answer_space": dict(task.grading.answer_space),
        "grader_params": dict(task.grading.grader_params),
        "source_uri": task.lineage.source_uri,
        "source_revision": task.lineage.source_revision,
        "dataset_license": task.lineage.dataset_license,
        "original_content_owner": task.lineage.original_content_owner,
        "original_content_license": task.lineage.original_content_license,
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


def _reject_unknown_keys(row: Mapping[str, Any], allowed: frozenset[str], face: str) -> None:
    """A persisted row is the contract, so an unexpected key is drift, not payload.

    Dropping it silently would let a writer add a field the reader never sees, which
    is exactly what ``extra="forbid"`` on the models is meant to prevent.
    """

    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{face} row has unknown fields {unknown}")
    missing = sorted(allowed - set(row) - _OPTIONAL_ROW_FIELDS)
    if missing:
        raise ValueError(f"{face} row is missing fields {missing}")


def public_task_from_row(row: Mapping[str, Any]) -> PublicTask:
    _reject_unknown_keys(row, PUBLIC_FIELDS, "public")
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
    _reject_unknown_keys(row, PRIVATE_FIELDS, "private")
    return PrivateTask(
        task_uid=row["task_uid"],
        private=PrivateGroundTruth(
            answer=row["answer"],
            answer_type=row["answer_type"],
            reference_solution=row.get("reference_solution", ""),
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
            dataset_license=row["dataset_license"],
            original_content_owner=row.get("original_content_owner", "unverified"),
            original_content_license=row.get("original_content_license", "unverified"),
            raw_digest=row["raw_digest"],
            builder_version=row["builder_version"],
        ),
    )
