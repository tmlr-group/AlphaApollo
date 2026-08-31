"""Load official ALE-Bench problems into AlphaApollo Workflow inputs.

The loader reads an already-downloaded ALE-Bench dataset checkout. It does not
import the optional ALE-Bench package or download data while tasks are being
discovered.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.workflows.records import WorkflowInput

BENCHMARK_NAME = "ale_bench"
SOURCE_REPOSITORY = "https://github.com/SakanaAI/ALE-Bench"
DATASET_REPOSITORY = "https://huggingface.co/datasets/SakanaAI/ALE-Bench"
ALE_BENCH_CODE_LANGUAGE = "cpp20"

# This is the only source revision audited for this adapter. Dataset files are
# distributed separately and are bound to each task with SHA-256 digests.
ALE_BENCH_SOURCE_REVISION = "f7d927906dc1dcd860ee086e4560d576438b1354"

# Official full-suite order from problem_ids.txt at the audited dataset state.
ALE_BENCH_TASK_IDS = (
    "ahc001",
    "ahc002",
    "ahc003",
    "ahc004",
    "ahc005",
    "future-contest-2022-qual",
    "ahc006",
    "ahc007",
    "ahc008",
    "ahc009",
    "ahc010",
    "ahc011",
    "ahc012",
    "ahc014",
    "ahc015",
    "ahc016",
    "ahc017",
    "ahc019",
    "ahc020",
    "ahc021",
    "toyota2023summer-final",
    "ahc024",
    "ahc025",
    "ahc026",
    "ahc027",
    "ahc028",
    "ahc030",
    "ahc031",
    "ahc032",
    "ahc033",
    "ahc034",
    "ahc035",
    "ahc038",
    "ahc039",
    "ahc040",
    "ahc041",
    "ahc042",
    "ahc044",
    "ahc045",
    "ahc046",
)

_TASK_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_SCORE_DIRECTIONS = frozenset(("minimize", "maximize"))
_PROBLEM_TYPES = frozenset(("batch", "reactive"))
_CATALOG_FILENAMES = frozenset(("problem_ids.txt", "problem_ids_lite.txt"))
_SUBMISSION_CONTRACT = """## Submission contract

Return one complete, self-contained C++20 program that reads the official
instance from standard input and writes the proposed solution to standard
output. Return only the program, optionally inside one `cpp` code fence. The
official ALE-Bench judge checks validity and computes the task score.
"""


class AleBenchDataError(ValueError):
    """An ALE-Bench catalog or task archive violates the adapter contract."""


def load_tasks(upstream_root: Path) -> tuple[WorkflowInput, ...]:
    """Load every task named by an official dataset checkout's catalog."""

    return load_catalog(upstream_root)


def load_catalog(
    upstream_root: Path,
    *,
    source_revision: str = ALE_BENCH_SOURCE_REVISION,
    catalog_filename: str = "problem_ids.txt",
) -> tuple[WorkflowInput, ...]:
    """Load tasks in the order declared by one official catalog file."""

    root = Path(upstream_root)
    if catalog_filename not in _CATALOG_FILENAMES:
        raise AleBenchDataError(f"unsupported ALE-Bench catalog {catalog_filename!r}")
    catalog_path = root / catalog_filename
    try:
        catalog_bytes = catalog_path.read_bytes()
        catalog_text = catalog_bytes.decode("utf-8")
    except OSError as exc:
        raise AleBenchDataError(f"could not read ALE-Bench catalog {catalog_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise AleBenchDataError(f"ALE-Bench catalog is not UTF-8 text: {catalog_path}") from exc
    task_ids = tuple(line.strip() for line in catalog_text.splitlines() if line.strip())
    if not task_ids:
        raise AleBenchDataError(f"ALE-Bench {catalog_filename} must name at least one task")
    if len(set(task_ids)) != len(task_ids):
        raise AleBenchDataError(f"ALE-Bench {catalog_filename} contains duplicate task ids")
    for task_id in task_ids:
        _validate_task_id(task_id)
    catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()
    return tuple(
        load_task(
            root,
            task_id,
            source_revision=source_revision,
            catalog_sha256=catalog_sha256,
        )
        for task_id in task_ids
    )


def load_task(
    upstream_root: Path,
    task_id: str,
    *,
    source_revision: str = ALE_BENCH_SOURCE_REVISION,
    catalog_sha256: str | None = None,
) -> WorkflowInput:
    """Load one official ``<task_id>.zip`` archive without importing ALE-Bench."""

    _validate_task_id(task_id)
    root = Path(upstream_root)
    archive_path = root / f"{task_id}.zip"
    try:
        archive_bytes = archive_path.read_bytes()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            data = json.loads(_read_archive_text(archive, task_id, "data.json"))
            statement = _read_archive_text(archive, task_id, "statement_en.md")
    except OSError as exc:
        raise AleBenchDataError(
            f"could not read ALE-Bench task archive {archive_path}: {exc}"
        ) from exc
    except zipfile.BadZipFile as exc:
        raise AleBenchDataError(
            f"ALE-Bench task archive is not a valid zip: {archive_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise AleBenchDataError(f"{archive_path} contains invalid data.json: {exc}") from exc
    if not isinstance(data, Mapping):
        raise AleBenchDataError(f"{archive_path} data.json must contain one JSON object")
    metadata = _mapping_field(data, "metadata", where=f"{archive_path} data.json")
    archived_task_id = _text_field(metadata, "problem_id", where="metadata")
    if archived_task_id != task_id:
        raise AleBenchDataError(
            f"ALE-Bench archive id mismatch: expected {task_id!r}, got {archived_task_id!r}"
        )
    if catalog_sha256 is None:
        catalog_path = root / "problem_ids.txt"
        if catalog_path.is_file():
            try:
                catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
            except OSError as exc:
                raise AleBenchDataError(
                    f"could not hash ALE-Bench catalog {catalog_path}: {exc}"
                ) from exc
    return workflow_input(
        {
            "metadata": metadata,
            "constraints": _mapping_field(data, "constraints", where="data.json"),
            "statement": statement,
        },
        source_revision=source_revision,
        catalog_sha256=catalog_sha256,
        archive_sha256=hashlib.sha256(archive_bytes).hexdigest(),
    )


def workflow_input(
    problem: object,
    *,
    source_revision: str = ALE_BENCH_SOURCE_REVISION,
    catalog_sha256: str | None = None,
    archive_sha256: str | None = None,
) -> WorkflowInput:
    """Project an official ALE-Bench ``Problem`` onto ``WorkflowInput``."""

    revision = _source_revision(source_revision)
    metadata = _object_field(problem, "metadata", where="problem")
    constraints = _object_field(problem, "constraints", where="problem")
    task_id = _text_object_field(metadata, "problem_id", where="problem.metadata")
    _validate_task_id(task_id)
    score_direction = _enum_text(
        _object_field(metadata, "score_type", where="problem.metadata"),
        where="problem.metadata.score_type",
    )
    if score_direction not in _SCORE_DIRECTIONS:
        raise AleBenchDataError("problem.metadata.score_type must be 'minimize' or 'maximize'")
    problem_type = _enum_text(
        _object_field(metadata, "problem_type", where="problem.metadata"),
        where="problem.metadata.problem_type",
    )
    if problem_type not in _PROBLEM_TYPES:
        raise AleBenchDataError("problem.metadata.problem_type must be 'batch' or 'reactive'")
    statement = _text_object_field(problem, "statement", where="problem")
    title = _text_object_field(metadata, "title", where="problem.metadata")
    contest_url = _text_object_field(metadata, "contest_url", where="problem.metadata")
    time_limit = _positive_number(
        _object_field(constraints, "time_limit", where="problem.constraints"),
        where="problem.constraints.time_limit",
    )
    memory_limit = _positive_int(
        _object_field(constraints, "memory_limit", where="problem.constraints"),
        where="problem.constraints.memory_limit",
    )
    public_metadata: dict[str, Any] = {
        "benchmark": BENCHMARK_NAME,
        "task_id": task_id,
        "title": title,
        "problem_type": problem_type,
        "score_direction": score_direction,
        "contest_url": contest_url,
        "time_limit_seconds": time_limit,
        "memory_limit_bytes": memory_limit,
        "source_repository": SOURCE_REPOSITORY,
        "dataset_repository": DATASET_REPOSITORY,
        "source_revision": revision,
        "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
        "code_language": ALE_BENCH_CODE_LANGUAGE,
    }
    if catalog_sha256 is not None:
        public_metadata["catalog_sha256"] = _sha256(catalog_sha256, where="catalog_sha256")
    if archive_sha256 is not None:
        public_metadata["archive_sha256"] = _sha256(archive_sha256, where="archive_sha256")
    return WorkflowInput(
        input_id=task_id,
        problem=f"{statement}\n\n{_SUBMISSION_CONTRACT}",
        metadata=public_metadata,
    )


def _read_archive_text(archive: zipfile.ZipFile, task_id: str, filename: str) -> str:
    expected_paths = {(task_id, filename), (filename,)}
    matches: list[zipfile.ZipInfo] = []
    for member in archive.infolist():
        normalized_path = _normalized_archive_path(member.filename)
        if not member.is_dir() and normalized_path in expected_paths:
            matches.append(member)
    if not matches:
        raise AleBenchDataError(f"ALE-Bench archive for {task_id!r} is missing {filename!r}")
    if len(matches) > 1:
        names = ", ".join(repr(member.filename) for member in matches)
        raise AleBenchDataError(
            f"ALE-Bench archive for {task_id!r} has ambiguous {filename!r} members: {names}"
        )
    member = matches[0]
    try:
        return archive.read(member).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AleBenchDataError(
            f"ALE-Bench archive member {member.filename!r} is not UTF-8 text"
        ) from exc


def _normalized_archive_path(member: str) -> tuple[str, ...]:
    if member.startswith("/") or "\\" in member or "\x00" in member:
        raise AleBenchDataError(f"ALE-Bench archive contains unsafe member path {member!r}")
    parts = tuple(part for part in member.split("/") if part)
    if any(part in {".", ".."} for part in parts):
        raise AleBenchDataError(f"ALE-Bench archive contains unsafe member path {member!r}")
    return parts


def _validate_task_id(task_id: object) -> str:
    value = _non_empty_text(task_id, where="task_id")
    if _TASK_ID_PATTERN.fullmatch(value) is None:
        raise AleBenchDataError(f"invalid ALE-Bench task id {value!r}")
    return value


def _mapping_field(value: Mapping[str, Any], name: str, *, where: str) -> Mapping[str, Any]:
    raw = value.get(name)
    if not isinstance(raw, Mapping):
        raise AleBenchDataError(f"{where}.{name} must be an object")
    return raw


def _text_field(value: Mapping[str, Any], name: str, *, where: str) -> str:
    return _non_empty_text(value.get(name), where=f"{where}.{name}")


def _object_field(value: object, name: str, *, where: str) -> object:
    if isinstance(value, Mapping):
        if name not in value:
            raise AleBenchDataError(f"{where} is missing {name!r}")
        return value[name]
    try:
        return getattr(value, name)
    except AttributeError as exc:
        raise AleBenchDataError(f"{where} is missing {name!r}") from exc


def _text_object_field(value: object, name: str, *, where: str) -> str:
    return _non_empty_text(
        _object_field(value, name, where=where),
        where=f"{where}.{name}",
    )


def _enum_text(value: object, *, where: str) -> str:
    raw = getattr(value, "value", value)
    return _non_empty_text(raw, where=where).lower()


def _non_empty_text(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AleBenchDataError(f"{where} must be a non-empty string")
    return value.strip()


def _positive_number(value: object, *, where: str) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise AleBenchDataError(f"{where} must be a positive number")
    return value


def _positive_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AleBenchDataError(f"{where} must be a positive integer")
    return value


def _sha256(value: object, *, where: str) -> str:
    digest = _non_empty_text(value, where=where).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise AleBenchDataError(f"{where} must be a 64-character hexadecimal SHA-256")
    return digest


def _source_revision(value: object) -> str:
    revision = _non_empty_text(value, where="source_revision")
    if revision != ALE_BENCH_SOURCE_REVISION:
        raise AleBenchDataError(
            "source_revision must match the adapter's audited ALE-Bench revision "
            f"{ALE_BENCH_SOURCE_REVISION}"
        )
    return revision


__all__ = [
    "ALE_BENCH_CODE_LANGUAGE",
    "ALE_BENCH_SOURCE_REVISION",
    "ALE_BENCH_TASK_IDS",
    "AleBenchDataError",
    "BENCHMARK_NAME",
    "DATASET_REPOSITORY",
    "SOURCE_REPOSITORY",
    "load_catalog",
    "load_task",
    "load_tasks",
    "workflow_input",
]
