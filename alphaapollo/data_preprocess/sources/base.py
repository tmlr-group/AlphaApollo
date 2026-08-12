"""Source adapters: raw snapshot in, ``PreparedTask`` out.

Adapters are declarative on purpose. Onboarding another flat, row-oriented benchmark
should be one registry entry describing its field names, not another loader module —
that per-benchmark loader is exactly what #187 set out to remove.

``TabularSource`` holds everything that does not depend on the file format: where the
snapshot lives, which column means what, and how a row becomes a ``PreparedTask``. A
concrete adapter only has to yield raw rows.

Reading is deliberately restricted to *local* snapshots. Fetching from a dataset hub
resolves a moving reference and caches it, so two builds of the "same" source could
differ across days; vendoring the snapshot first is what lets ``source_revision`` name
an exact upstream commit.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from importlib import resources
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar, Protocol

from alphaapollo.data_preprocess.identity import builder_version, raw_digest, task_uid
from alphaapollo.data_preprocess.records import (
    GradingSpec,
    Lineage,
    PreparedTask,
    PrivateGroundTruth,
    PublicInput,
    TaskIdentity,
)

__all__ = ["JsonlSource", "ParquetSource", "SourceAdapter", "TabularSource"]


class SourceAdapter(Protocol):
    """What the store and the CLI need from any source."""

    source_id: str

    def iter_tasks(self) -> Iterator[PreparedTask]: ...


@dataclass(frozen=True, slots=True)
class TabularSource:
    """Field mapping and task construction for a flat, row-oriented snapshot.

    Any raw field not named by one of the ``*_field`` settings lands in
    ``PrivateGroundTruth.extra``, so the conversion is lossless and an unclassified
    field is never silently promoted into the public face.

    The snapshot comes either from a package resource (``raw_package`` +
    ``raw_filename``) or from a filesystem path (``raw_path``), since a large corpus
    has no business being shipped inside a wheel.
    """

    format_name: ClassVar[str] = "raw"

    source_id: str
    source_uri: str
    source_revision: str
    dataset_license: str
    answer_space: Mapping[str, Any]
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
                f"source {self.source_id!r} needs exactly one of "
                "(raw_package + raw_filename) or raw_path"
            )

    @property
    def raw_name(self) -> str:
        """Snapshot basename. Absolute paths stay out of digests: they differ per machine."""

        return Path(self.raw_path).name if self.raw_path else str(self.raw_filename)

    def raw_bytes(self) -> bytes:
        if self.raw_path:
            return Path(self.raw_path).read_bytes()
        return resources.files(str(self.raw_package)).joinpath(str(self.raw_filename)).read_bytes()

    def iter_raw(self) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    def spec_payload(self) -> dict[str, Any]:
        """The configuration that determines the output, for ``builder_version``."""

        return {
            "source_id": self.source_id,
            "format": self.format_name,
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

    def _mapped_fields(self) -> set[str]:
        named = {self.record_id_field, self.statement_field, self.answer_field}
        named.update(
            f
            for f in (
                self.prompt_field,
                self.reference_solution_field,
                self.source_uri_field,
                self.group_field,
            )
            if f
        )
        return named

    def iter_tasks(self) -> Iterator[PreparedTask]:
        version = builder_version(self.spec_payload())
        mapped = self._mapped_fields()
        for order, record in enumerate(self.iter_raw()):
            record_id = str(record[self.record_id_field])
            group_id = str(record[self.group_field]) if self.group_field else None
            source_uri = (
                str(record[self.source_uri_field]) if self.source_uri_field else self.source_uri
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
                    statement=str(record[self.statement_field]),
                    constraints=tuple(self.constraints),
                    domain=self.domain,
                    prompt=str(record[self.prompt_field]) if self.prompt_field else "",
                ),
                private=PrivateGroundTruth(
                    answer=str(record[self.answer_field]),
                    answer_type=self.answer_type,
                    reference_solution=(
                        str(record[self.reference_solution_field])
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


class JsonlSource(TabularSource):
    """A line-delimited JSON snapshot with one flat record per task."""

    __slots__ = ()
    format_name: ClassVar[str] = "jsonl"

    def iter_raw(self) -> Iterator[dict[str, Any]]:
        for line in self.raw_bytes().decode("utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)


class ParquetSource(TabularSource):
    """A Parquet snapshot, the format most benchmarks are actually published in.

    ``pyarrow`` is imported lazily, so the package installs and imports without it and
    only a source that needs it pays. Row order is file order, which is what
    ``source_order`` depends on.
    """

    __slots__ = ()
    format_name: ClassVar[str] = "parquet"

    def iter_raw(self) -> Iterator[dict[str, Any]]:
        try:
            import pyarrow.parquet as pq
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"source {self.source_id!r} is Parquet and needs pyarrow; "
                "install it with `pip install 'alphaapollo[data-parquet]'`"
            ) from exc

        yield from pq.read_table(BytesIO(self.raw_bytes())).to_pylist()
