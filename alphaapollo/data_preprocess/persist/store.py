"""Read and write prepared dataset directories.

Layout per ``<root>/<source_id>/<dataset_version>/``::

    manifest.json   counts, file digests, dataset-level lineage
    public.jsonl    TaskIdentity + PublicInput
    private.jsonl   ground truth, grading, per-record lineage

These directories are build *outputs* and are not committed. When one is absent the
readers derive the same records in memory from the registered source, so evaluation
works from a clean clone exactly as it did before this package existed. Writing them
is for training exports, sharing, and auditing.

Two properties this module has to hold:

* **Byte determinism.** Canonical JSON, fixed record order, and no wall-clock
  timestamps anywhere in the artifact. Build provenance belongs in a build log, not in
  a file whose job is to compare equal across builds.
* **Source order, not hash order.** ``evaluation.limit`` takes a prefix of the dataset,
  so ordering by ``task_uid`` would silently change which problems a limited run covers.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from alphaapollo.data_preprocess.benchmarks import get_source
from alphaapollo.data_preprocess.identity import canonical_json, sha256_hex
from alphaapollo.data_preprocess.records import (
    PreparedTask,
    PrivateTask,
    PublicTask,
    join_task,
    private_row,
    private_task,
    private_task_from_row,
    public_row,
    public_task,
    public_task_from_row,
)

__all__ = [
    "DEFAULT_VERSION",
    "MANIFEST_FILE",
    "PRIVATE_FILE",
    "PUBLIC_FILE",
    "Dataset",
    "build_tasks",
    "dataset_dir",
    "default_root",
    "open_dataset",
    "read_manifest",
    "read_prepared",
    "read_private",
    "read_public",
    "write_dataset",
]

DEFAULT_VERSION = "v1"
PUBLIC_FILE = "public.jsonl"
PRIVATE_FILE = "private.jsonl"
MANIFEST_FILE = "manifest.json"
MANIFEST_SCHEMA = 1


def default_root() -> Path:
    """Writable default for prepared build output.

    Installed packages may live in a read-only ``site-packages`` directory, so build
    output must not be rooted beside this module.  ``ALPHAAPOLLO_DATA_DIR`` provides a
    stable override for shared or managed environments.
    """

    configured = os.environ.get("ALPHAAPOLLO_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / ".alphaapollo" / "data_preprocess").resolve()


def _safe_segment(value: str, label: str) -> str:
    """One path component. A caller-supplied id must not walk out of the root."""

    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{label} {value!r} is not a single path segment")
    return value


def _version_key(name: str) -> tuple[int, str]:
    """Order ``v2`` before ``v10``; lexical order would pick the wrong latest."""

    digits = name[1:] if name.startswith("v") else name
    return (int(digits), name) if digits.isdigit() else (-1, name)


def dataset_dir(source_id: str, version: str | None = None, root: Path | None = None) -> Path:
    """Locate a written dataset version, or raise when nothing is on disk."""

    base = (root or default_root()) / _safe_segment(source_id, "source_id")
    if not base.is_dir():
        raise FileNotFoundError(f"no prepared data for source {source_id!r} under {base}")
    if version is not None:
        target = base / _safe_segment(version, "version")
        if not target.is_dir():
            raise FileNotFoundError(f"no dataset version {version!r} under {base}")
        return target
    versions = sorted((p.name for p in base.iterdir() if p.is_dir()), key=_version_key)
    if not versions:
        raise FileNotFoundError(f"no dataset versions under {base}")
    return base / versions[-1]


def _written_dataset_dir(source_id: str, version: str | None, root: Path | None) -> Path | None:
    """Resolve a written dataset, or None when the default root has nothing.

    An explicit ``root`` is treated as a demand: a missing directory there is an error
    rather than a silent fall back to an in-memory build the caller did not ask for.
    """

    if root is not None:
        return dataset_dir(source_id, version, root)
    try:
        return dataset_dir(source_id, version, None)
    except FileNotFoundError:
        return None


def build_tasks(source_id: str) -> list[PreparedTask]:
    """Convert a registered source, in stable ``(split, source_order)`` order."""

    tasks = list(get_source(source_id).iter_tasks())
    tasks.sort(key=lambda t: (t.identity.split, t.identity.source_order))
    return tasks


def _write_lines(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    text = "".join(f"{canonical_json(row)}\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return sha256_hex(text)


def write_dataset(
    source_id: str,
    root: Path,
    *,
    version: str = DEFAULT_VERSION,
    tasks: list[PreparedTask] | None = None,
) -> Path:
    """Write one prepared dataset version and return its directory."""

    tasks = (
        build_tasks(source_id)
        if tasks is None
        else sorted(tasks, key=lambda t: (t.identity.split, t.identity.source_order))
    )
    if not tasks:
        raise ValueError(f"source {source_id!r} produced no tasks")
    # The manifest labels the whole directory with `source_id`, so a task carrying a
    # different one would be filed under a name that does not describe it.
    mismatched = sorted({t.identity.source_id for t in tasks} - {source_id})
    if mismatched:
        raise ValueError(f"tasks for {mismatched} cannot be written as source {source_id!r}")

    # Writing and reading enforce the same contract; a rejected record must not reach
    # disk, where a later reader would trust it.
    from alphaapollo.data_preprocess.validate import has_errors, validate_tasks

    issues = validate_tasks(tasks)
    if has_errors(issues):
        failures = "; ".join(str(i) for i in issues if i.level == "error")
        raise ValueError(f"refusing to write {source_id!r}: {failures}")

    target = (
        root / _safe_segment(source_id, "source_id") / _safe_segment(version, "version")
    ).resolve()
    target.mkdir(parents=True, exist_ok=True)
    public_digest = _write_lines(target / PUBLIC_FILE, (public_row(t) for t in tasks))
    private_digest = _write_lines(target / PRIVATE_FILE, (private_row(t) for t in tasks))

    counts: dict[str, int] = {}
    for task in tasks:
        counts[task.identity.split] = counts.get(task.identity.split, 0) + 1

    first = tasks[0].lineage
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "source_id": source_id,
        "dataset_version": version,
        "builder_version": first.builder_version,
        "source_revision": first.source_revision,
        "dataset_license": first.dataset_license,
        "original_content_owner": first.original_content_owner,
        "original_content_license": first.original_content_license,
        "counts": {"total": len(tasks), "by_split": counts},
        # Hashes cover the payload files only; a manifest never hashes itself.
        "files": {PUBLIC_FILE: public_digest, PRIVATE_FILE: private_digest},
    }
    # Manifest last: a reader that finds it can trust the payload files are complete.
    (target / MANIFEST_FILE).write_text(f"{canonical_json(manifest)}\n", encoding="utf-8")
    return target


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _verified_rows(target: Path, filename: str) -> list[dict[str, Any]]:
    """Read a payload file only after its digest matches the manifest.

    Validation that only runs when someone calls `validate` is validation nobody runs.
    An edited `private.jsonl` has to fail the reader, not just the checker.
    """

    manifest_path = target / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{target}: no {MANIFEST_FILE}, so its payload is unverifiable")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text = (target / filename).read_text(encoding="utf-8")
    expected = manifest.get("files", {}).get(filename)
    if expected is None:
        raise ValueError(f"{manifest_path}: no digest recorded for {filename}")
    if sha256_hex(text) != expected:
        raise ValueError(
            f"{target / filename} does not match its manifest digest; "
            "rebuild it rather than reading edited data"
        )
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _reject_invalid(tasks: Sequence[PreparedTask], where: Path | None) -> None:
    """Apply the writer's contract to what was read back."""

    from alphaapollo.data_preprocess.validate import has_errors, validate_tasks

    issues = validate_tasks(tasks)
    if has_errors(issues):
        failures = "; ".join(str(i) for i in issues if i.level == "error")
        raise ValueError(f"{where}: prepared data fails validation: {failures}")


def _reject_duplicate_uids(uids: list[str], filename: str, target: Path) -> None:
    """A repeated uid makes the keyed join lossy, so refuse before it silently wins."""

    if len(uids) != len(set(uids)):
        seen: set[str] = set()
        repeated = sorted({uid for uid in uids if uid in seen or seen.add(uid)})
        raise ValueError(f"{target / filename}: duplicate task_uid {repeated}")


class Dataset:
    """A lazy, cached handle to one prepared dataset version.

    Reading ground truth stays a separate call, so a prompt-building path cannot pick
    it up by accident. Caches live on the handle rather than in a module-level table:
    a handle opened before a build would otherwise keep serving the older records.
    """

    __slots__ = (
        "source_id",
        "version",
        "root",
        "_target",
        "_target_resolved",
        "_built",
        "_public",
        "_private",
    )

    def __init__(
        self, source_id: str, version: str | None = None, root: Path | None = None
    ) -> None:
        self.source_id = source_id
        self.version = version
        self.root = root
        self._target: Path | None = None
        self._target_resolved = False
        self._built: tuple[PreparedTask, ...] | None = None
        self._public: tuple[PublicTask, ...] | None = None
        self._private: dict[str, PrivateTask] | None = None

    def __repr__(self) -> str:
        return f"Dataset(source_id={self.source_id!r}, version={self.version!r})"

    def written_dir(self) -> Path | None:
        """The directory backing this handle, or None when records are built in memory."""

        if not self._target_resolved:
            self._target = _written_dataset_dir(self.source_id, self.version, self.root)
            self._target_resolved = True
        return self._target

    def _tasks(self) -> tuple[PreparedTask, ...]:
        if self._built is None:
            self._built = tuple(build_tasks(self.source_id))
        return self._built

    def public(self) -> tuple[PublicTask, ...]:
        """Model-visible records. This is what a prompt-building path should hold."""

        if self._public is None:
            target = self.written_dir()
            if target is None:
                self._public = tuple(public_task(task) for task in self._tasks())
            else:
                rows = _verified_rows(target, PUBLIC_FILE)
                tasks = tuple(public_task_from_row(row) for row in rows)
                _reject_duplicate_uids(
                    [task.identity.task_uid for task in tasks], PUBLIC_FILE, target
                )
                self._public = tasks
        return self._public

    def private(self) -> Mapping[str, PrivateTask]:
        """Ground truth and grading, keyed by ``task_uid``. A separate call, on purpose."""

        if self._private is None:
            target = self.written_dir()
            if target is None:
                records = [private_task(task) for task in self._tasks()]
            else:
                rows = _verified_rows(target, PRIVATE_FILE)
                records = [private_task_from_row(row) for row in rows]
                _reject_duplicate_uids(
                    [record.task_uid for record in records], PRIVATE_FILE, target
                )
            self._private = {record.task_uid: record for record in records}
        return MappingProxyType(self._private)

    def prepared(self) -> tuple[PreparedTask, ...]:
        """Both halves rejoined by ``task_uid``. For scorers and exporters, not prompts.

        Fails closed twice. On disagreement between the two files, because joining by
        row position would silently pair a statement with someone else's answer. And on
        any record the writer would have refused: a digest proves a file was not edited
        after the fact, not that its contents were ever valid, so an invalid record
        written together with a matching manifest would otherwise pass.
        """

        public = self.public()
        private = self.private()
        public_uids = {task.identity.task_uid for task in public}
        if public_uids != set(private):
            where = self.written_dir() or f"in-memory build of {self.source_id!r}"
            missing = sorted(public_uids - set(private))
            orphaned = sorted(set(private) - public_uids)
            raise ValueError(
                f"{where}: public and private disagree; "
                f"{len(missing)} without ground truth, {len(orphaned)} orphaned"
            )
        tasks = tuple(join_task(task, private[task.identity.task_uid]) for task in public)
        if self.written_dir() is not None:
            _reject_invalid(tasks, self.written_dir())
        return tasks

    def manifest(self) -> dict[str, Any]:
        """Only a written dataset has one; an in-memory build describes no files."""

        target = self.written_dir()
        if target is None:
            raise FileNotFoundError(
                f"source {self.source_id!r} has no written dataset, so it has no manifest; "
                "run `python -m alphaapollo.data_preprocess build` first"
            )
        return json.loads((target / MANIFEST_FILE).read_text(encoding="utf-8"))


def open_dataset(source_id: str, version: str | None = None, root: Path | None = None) -> Dataset:
    """Open a handle that caches what it reads. Prefer this over repeated ``read_*``."""

    return Dataset(source_id, version, root)


def read_manifest(
    source_id: str, version: str | None = None, root: Path | None = None
) -> dict[str, Any]:
    return Dataset(source_id, version, root).manifest()


def read_public(
    source_id: str, version: str | None = None, root: Path | None = None
) -> tuple[PublicTask, ...]:
    """Model-visible records. Reads once; hold a :class:`Dataset` to reuse the result."""

    return Dataset(source_id, version, root).public()


def read_private(
    source_id: str, version: str | None = None, root: Path | None = None
) -> Mapping[str, PrivateTask]:
    """Ground truth and grading, keyed by ``task_uid``. Separate call, on purpose."""

    return Dataset(source_id, version, root).private()


def read_prepared(
    source_id: str, version: str | None = None, root: Path | None = None
) -> tuple[PreparedTask, ...]:
    """Rejoin both faces. For scorers and exporters, not for prompt construction."""

    return Dataset(source_id, version, root).prepared()
