"""Benchmark adaptation: rows to ``PreparedTask``.

The third stage of ``acquire → decode → benchmark adaptation → validate → persist``.
This layer owns benchmark semantics — which column means what, which fields are public,
what the answer space is — and delegates location to ``acquire`` and serialization to
``decode``. Onboarding a flat benchmark is one registry entry, not another loader.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphaapollo.data_preprocess.acquire import FileLocation, PackagedLocation, RawLocation
from alphaapollo.data_preprocess.decode import decoder_for
from alphaapollo.data_preprocess.identity import builder_version, raw_digest, task_uid
from alphaapollo.data_preprocess.records import (
    GradingSpec,
    Lineage,
    PreparedTask,
    PrivateGroundTruth,
    PublicInput,
    TaskIdentity,
)

__all__ = ["BenchmarkAdapter", "TabularBenchmark"]


class BenchmarkAdapter(Protocol):
    """What the pipeline needs from any benchmark."""

    source_id: str

    def iter_tasks(self) -> Iterator[PreparedTask]: ...


@dataclass(frozen=True, slots=True)
class TabularBenchmark:
    """A flat, row-oriented benchmark described by its column names.

    Any raw field not named by one of the ``*_field`` settings lands in
    ``PrivateGroundTruth.extra``, so the conversion is lossless and an unclassified
    field is never silently promoted into the public face.
    """

    source_id: str
    source_uri: str
    source_revision: str
    dataset_license: str
    answer_space: Mapping[str, Any]
    snapshot_format: str = "jsonl"
    original_content_owner: str = "unverified"
    original_content_license: str = "unverified"
    raw_package: str | None = None
    raw_filename: str | None = None
    raw_path: str | None = None
    statement_field: str = "problem"
    answer_field: str = "answer"
    record_id_field: str = "id"
    prompt_field: str | None = None
    reference_solution_field: str | None = None
    source_uri_field: str | None = None
    group_field: str | None = None
    split: str = "test"
    domain: str = "math"
    answer_type: str = "integer"
    grader_id: str = "integer_answer"
    constraints: tuple[str, ...] = ()
    grader_params: Mapping[str, Any] = field(default_factory=dict)
    # Metadata the upstream schema omits but the dataset has, e.g. an exam year.
    constant_extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        packaged = bool(self.raw_package and self.raw_filename)
        if packaged == bool(self.raw_path):
            raise ValueError(
                f"benchmark {self.source_id!r} needs exactly one of "
                "(raw_package + raw_filename) or raw_path"
            )

    @property
    def location(self) -> RawLocation:
        if self.raw_path:
            return FileLocation(self.raw_path)
        return PackagedLocation(str(self.raw_package), str(self.raw_filename))

    @property
    def raw_name(self) -> str:
        return self.location.name

    def spec_payload(self) -> dict[str, Any]:
        """The configuration that determines the output, for ``builder_version``."""

        return {
            "source_id": self.source_id,
            "format": self.snapshot_format,
            "raw_name": self.raw_name,
            "source_uri": self.source_uri,
            "source_revision": self.source_revision,
            "dataset_license": self.dataset_license,
            "original_content_owner": self.original_content_owner,
            "original_content_license": self.original_content_license,
            "answer_space": dict(self.answer_space),
            "statement_field": self.statement_field,
            "answer_field": self.answer_field,
            "record_id_field": self.record_id_field,
            "prompt_field": self.prompt_field,
            "reference_solution_field": self.reference_solution_field,
            "source_uri_field": self.source_uri_field,
            "group_field": self.group_field,
            "split": self.split,
            "domain": self.domain,
            "answer_type": self.answer_type,
            "grader_id": self.grader_id,
            "constraints": list(self.constraints),
            "grader_params": dict(self.grader_params),
            "constant_extra": dict(self.constant_extra),
        }

    def iter_raw(self) -> Iterator[dict[str, Any]]:
        return decoder_for(self.snapshot_format).decode(self.location.read_bytes())

    def _mapped_fields(self) -> set[str]:
        named = {self.record_id_field, self.statement_field, self.answer_field}
        named.update(
            name
            for name in (
                self.prompt_field,
                self.reference_solution_field,
                self.source_uri_field,
                self.group_field,
            )
            if name
        )
        return named

    def iter_tasks(self) -> Iterator[PreparedTask]:
        version = builder_version(self.spec_payload())
        mapped = self._mapped_fields()
        for order, record in enumerate(self.iter_raw()):
            record_id = _required_scalar(record, self.record_id_field)
            statement = _required_scalar(record, self.statement_field)
            answer = _required_scalar(record, self.answer_field)
            group_id = _optional_scalar(record, self.group_field)
            source_uri = (
                _required_scalar(record, self.source_uri_field)
                if self.source_uri_field
                else self.source_uri
            )
            yield PreparedTask(
                identity=TaskIdentity(
                    task_uid=task_uid(self.source_id, record_id),
                    source_id=self.source_id,
                    source_record_id=record_id,
                    source_order=order,
                    split=self.split,
                    group_id=group_id,
                ),
                public=PublicInput(
                    statement=statement,
                    constraints=tuple(self.constraints),
                    domain=self.domain,
                    prompt=_required_scalar(record, self.prompt_field) if self.prompt_field else "",
                ),
                private=PrivateGroundTruth(
                    answer=answer,
                    answer_type=self.answer_type,
                    reference_solution=(
                        _required_scalar(record, self.reference_solution_field)
                        if self.reference_solution_field
                        else ""
                    ),
                    env_payload={},
                    extra={
                        **dict(self.constant_extra),
                        **{k: v for k, v in record.items() if k not in mapped},
                    },
                ),
                grading=GradingSpec(
                    grader_id=self.grader_id,
                    answer_space=dict(self.answer_space),
                    grader_params=dict(self.grader_params),
                ),
                lineage=Lineage(
                    source_uri=source_uri,
                    source_revision=self.source_revision,
                    dataset_license=self.dataset_license,
                    original_content_owner=self.original_content_owner,
                    original_content_license=self.original_content_license,
                    raw_digest=raw_digest(record),
                    builder_version=version,
                ),
            )


def _required_scalar(record: Mapping[str, Any], field_name: str) -> str:
    """Return one required JSON scalar without turning null into ``"None"``."""

    value = record[field_name]
    if value is None or isinstance(value, (bool, Mapping, list, tuple)):
        raise ValueError(f"required field {field_name!r} must be a non-null scalar")
    text = str(value)
    if not text.strip():
        raise ValueError(f"required field {field_name!r} must be a non-empty scalar")
    return text


def _optional_scalar(record: Mapping[str, Any], field_name: str | None) -> str | None:
    if field_name is None or record[field_name] is None:
        return None
    return _required_scalar(record, field_name)
