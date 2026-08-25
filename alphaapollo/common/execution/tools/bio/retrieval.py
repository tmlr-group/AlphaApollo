"""Deterministic retrieval of cited public evidence from one bound offline snapshot.

Pure domain logic over an already-parsed snapshot.  Fetching public sources, staging the
snapshot, and enforcing the no-network policy belong to the preparation step and the
shared sandbox boundary; this module never reaches a network, a path, or a provider.

A snapshot that is missing, unreadable, or malformed raises: a retrieval that could not
run is a backend failure, and reporting it as `no_match` would claim the public record
was searched and found empty.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

EVIDENCE_KINDS = ("literature", "gene", "drug", "pathway")
EvidenceKind = Literal["literature", "gene", "drug", "pathway"]

_MAX_TITLE = 300
_MAX_SUMMARY = 2000


class SnapshotUnavailableError(RuntimeError):
    """The bound snapshot could not be read, so no retrieval was performed."""


# --- model-visible request ----------------------------------------------------------


class BioRetrieveInput(BaseModel):
    """The query, provider, snapshot, and ranking revision are all task-bound."""

    model_config = _STRICT

    candidate_ids: list[str] = Field(min_length=1)
    evidence_kinds: list[EvidenceKind] = Field(min_length=1, max_length=len(EVIDENCE_KINDS))
    max_records_per_candidate: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def unique_and_named(self) -> BioRetrieveInput:
        if any(not value.strip() for value in self.candidate_ids):
            raise ValueError("candidate_ids must be non-empty strings")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("candidate_ids must be unique")
        if len(set(self.evidence_kinds)) != len(self.evidence_kinds):
            raise ValueError("evidence_kinds must be unique")
        return self


# --- bounded result -----------------------------------------------------------------


class RetrievalRecord(BaseModel):
    """One cited public record. Every field here is publishable evidence."""

    model_config = _STRICT

    record_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    evidence_kind: EvidenceKind
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    summary: str = Field(min_length=1, max_length=_MAX_SUMMARY)
    source_id: str = Field(min_length=1)
    source_url: str | None = None
    published_at: str | None = None
    retrieval_score: float


class RetrievalDisposition(BaseModel):
    """One outcome per requested candidate and kind, so absence is never silent."""

    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    evidence_kind: EvidenceKind
    status: Literal["matched", "no_match"]
    record_count: int = Field(ge=0)

    @model_validator(mode="after")
    def status_follows_count(self) -> RetrievalDisposition:
        if (self.record_count > 0) != (self.status == "matched"):
            raise ValueError("status must follow whether any record was returned")
        return self


class BioRetrieveResult(BaseModel):
    model_config = _STRICT

    rows: tuple[RetrievalRecord, ...]
    candidate_dispositions: tuple[RetrievalDisposition, ...] = Field(min_length=1)
    provider: str = Field(min_length=1)
    snapshot_revision: str = Field(min_length=1)
    snapshot_digest: str = Field(min_length=1)
    query_digest: str = Field(min_length=1)
    ranking_revision: str = Field(min_length=1)
    record_count: int = Field(ge=0)
    max_records_per_candidate: int = Field(ge=1, le=20)

    @model_validator(mode="after")
    def rows_agree_with_dispositions(self) -> BioRetrieveResult:
        pairs = [(row.candidate_id, row.evidence_kind) for row in self.candidate_dispositions]
        if len(set(pairs)) != len(pairs):
            raise ValueError("each candidate and evidence kind needs exactly one disposition")
        counted: dict[tuple[str, str], int] = {}
        for row in self.rows:
            counted[(row.candidate_id, row.evidence_kind)] = (
                counted.get((row.candidate_id, row.evidence_kind), 0) + 1
            )
        if set(counted).difference(pairs):
            raise ValueError("a returned record has no candidate and kind disposition")
        for disposition in self.candidate_dispositions:
            key = (disposition.candidate_id, disposition.evidence_kind)
            if counted.get(key, 0) != disposition.record_count:
                raise ValueError("a disposition disagrees with the records it covers")
            if disposition.record_count > self.max_records_per_candidate:
                raise ValueError("a disposition exceeds the requested record bound")
        if len({(row.candidate_id, row.evidence_kind, row.record_id) for row in self.rows}) != len(
            self.rows
        ):
            raise ValueError("a record is repeated for one candidate and evidence kind")
        if self.record_count != len(self.rows):
            raise ValueError("record_count must match the returned rows")
        return self


# --- the bound snapshot -------------------------------------------------------------


class EvidenceSnapshot:
    """One content-addressed, already-fetched corpus of public records.

    Built from JSONL so the preparation step can append records without rewriting the
    file, and so a corrupt line is detectable rather than silently skipped.
    """

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        provider: str,
        revision: str,
        digest: str,
        query_digest: str,
    ) -> None:
        for name, value in (
            ("provider", provider),
            ("revision", revision),
            ("digest", digest),
            ("query_digest", query_digest),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"snapshot {name} must be a non-empty string")

        parsed: list[RetrievalRecord] = []
        seen: set[tuple[str, str, str]] = set()
        for index, raw in enumerate(records):
            record = _record_from_snapshot(raw, line=index + 1)
            # One public record can be evidence for several candidates, so identity is
            # the record within a candidate and kind rather than the record alone.
            key = (record.candidate_id, record.evidence_kind, record.record_id)
            if key in seen:
                raise SnapshotUnavailableError(
                    f"snapshot line {index + 1} repeats record_id {record.record_id!r} "
                    f"for {record.candidate_id!r}"
                )
            seen.add(key)
            parsed.append(record)

        self._records = tuple(parsed)
        self.provider = provider
        self.revision = revision
        self.digest = digest
        self.query_digest = query_digest

    @classmethod
    def from_jsonl(
        cls,
        payload: bytes,
        *,
        provider: str,
        revision: str,
        digest: str,
        query_digest: str,
    ) -> EvidenceSnapshot:
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SnapshotUnavailableError("snapshot is not valid UTF-8") from exc

        records: list[Mapping[str, Any]] = []
        for index, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SnapshotUnavailableError(f"snapshot line {index + 1} is not JSON") from exc
            if not isinstance(record, Mapping):
                raise SnapshotUnavailableError(f"snapshot line {index + 1} is not an object")
            records.append(record)
        if not records:
            raise SnapshotUnavailableError("snapshot contains no records")
        return cls(
            records,
            provider=provider,
            revision=revision,
            digest=digest,
            query_digest=query_digest,
        )

    def records_for(self, candidate_id: str, evidence_kind: str) -> tuple[RetrievalRecord, ...]:
        return tuple(
            record
            for record in self._records
            if record.candidate_id == candidate_id and record.evidence_kind == evidence_kind
        )

    def __len__(self) -> int:
        return len(self._records)


_SNAPSHOT_FIELDS = {
    "record_id",
    "candidate_id",
    "evidence_kind",
    "title",
    "summary",
    "source_id",
    "source_url",
    "published_at",
    "retrieval_score",
}
_REQUIRED_SNAPSHOT_FIELDS = _SNAPSHOT_FIELDS - {"source_url", "published_at"}


def _record_from_snapshot(raw: Mapping[str, Any], *, line: int) -> RetrievalRecord:
    """Project one snapshot line onto the published contract, or refuse the snapshot."""

    unknown = set(raw).difference(_SNAPSHOT_FIELDS)
    if unknown:
        raise SnapshotUnavailableError(f"snapshot line {line} has unknown fields {sorted(unknown)}")
    missing = _REQUIRED_SNAPSHOT_FIELDS.difference(raw)
    if missing:
        raise SnapshotUnavailableError(f"snapshot line {line} is missing {sorted(missing)}")
    score = raw["retrieval_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise SnapshotUnavailableError(f"snapshot line {line} has a non-finite retrieval_score")
    try:
        return RetrievalRecord(
            record_id=str(raw["record_id"]),
            candidate_id=str(raw["candidate_id"]),
            evidence_kind=raw["evidence_kind"],
            title=str(raw["title"]),
            summary=str(raw["summary"]),
            source_id=str(raw["source_id"]),
            source_url=_optional_text(raw.get("source_url")),
            published_at=_optional_text(raw.get("published_at")),
            retrieval_score=float(score),
        )
    except ValueError as exc:
        raise SnapshotUnavailableError(f"snapshot line {line} is not a valid record") from exc


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


# --- the bound retriever ------------------------------------------------------------


class EvidenceRetriever:
    """Rank a bound snapshot for the candidates and kinds a model asked about."""

    ranking_revision = "apollo-bio-retrieval-v1"

    def __init__(self, snapshot: EvidenceSnapshot) -> None:
        if not isinstance(snapshot, EvidenceSnapshot):
            raise TypeError("snapshot must be an EvidenceSnapshot")
        self._snapshot = snapshot

    def retrieve(
        self,
        *,
        candidate_ids: Sequence[str],
        evidence_kinds: Sequence[str],
        max_records_per_candidate: int,
    ) -> Mapping[str, Any]:
        if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_ids must be unique and non-empty")
        if not evidence_kinds or len(set(evidence_kinds)) != len(evidence_kinds):
            raise ValueError("evidence_kinds must be unique and non-empty")
        unknown = set(evidence_kinds).difference(EVIDENCE_KINDS)
        if unknown:
            raise ValueError(f"unknown evidence kinds: {sorted(unknown)!r}")
        if not 1 <= max_records_per_candidate <= 20:
            raise ValueError("max_records_per_candidate must be between 1 and 20")

        # Candidates follow the request so a model can read its own question back.
        # Kinds follow the catalog instead, so two requests that differ only in how the
        # kinds were listed produce comparable evidence rather than reshuffled rows.
        kind_order = [kind for kind in EVIDENCE_KINDS if kind in set(evidence_kinds)]
        rows: list[RetrievalRecord] = []
        dispositions: list[RetrievalDisposition] = []
        for candidate_id in candidate_ids:
            for kind in kind_order:
                found = sorted(
                    self._snapshot.records_for(candidate_id, kind),
                    key=lambda record: (-record.retrieval_score, record.record_id),
                )[:max_records_per_candidate]
                rows.extend(found)
                dispositions.append(
                    RetrievalDisposition(
                        candidate_id=candidate_id,
                        evidence_kind=kind,
                        status="matched" if found else "no_match",
                        record_count=len(found),
                    )
                )

        return BioRetrieveResult(
            rows=tuple(rows),
            candidate_dispositions=tuple(dispositions),
            provider=self._snapshot.provider,
            snapshot_revision=self._snapshot.revision,
            snapshot_digest=self._snapshot.digest,
            query_digest=self._snapshot.query_digest,
            ranking_revision=self.ranking_revision,
            record_count=len(rows),
            max_records_per_candidate=max_records_per_candidate,
        ).model_dump(mode="json")


__all__ = [
    "EVIDENCE_KINDS",
    "BioRetrieveInput",
    "BioRetrieveResult",
    "EvidenceKind",
    "EvidenceRetriever",
    "EvidenceSnapshot",
    "RetrievalDisposition",
    "RetrievalRecord",
    "SnapshotUnavailableError",
]
