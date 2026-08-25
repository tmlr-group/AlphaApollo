"""Conformance-check AlphaApollo's prepared Dataset against pinned LIBERO.

The runner loads every Task and every committed Initial State in AlphaApollo's
five supported LIBERO partitions, builds the prepared Dataset twice, and
compares the complete prepared rows and manifests. It does not start the
Simulator or read Demonstration trajectories; Backend and evaluator behavior
belong to their own conformance layers.

Usage:
    python -m alphaapollo.data_preprocess.robotics.check_libero_dataset \
        --checkout-path /path/to/LIBERO \
        --report libero-dataset-conformance.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from alphaapollo.data_preprocess import open_dataset, read_manifest, read_prepared
from alphaapollo.data_preprocess.core import PreparedDataset, PreparedExample, canonical_json
from alphaapollo.data_preprocess.robotics.prepare_libero import (
    BUILDER_NAME,
    BUILDER_VERSION,
    LIBERO_SUITES,
    _benchmark_api,
    _benchmark_factory,
    _compose_identity,
    _libero_import_root,
    _official_task_string,
    _within,
    prepare_from_checkout,
)

__all__ = [
    "EXPECTED_INITIAL_STATES_PER_TASK",
    "EXPECTED_TASK_COUNTS",
    "PINNED_LIBERO_REVISION",
    "run_conformance",
]


REPORT_SCHEMA_VERSION = 1
PINNED_LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
EXPECTED_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_90": 90,
    "libero_10": 10,
}
EXPECTED_INITIAL_STATES_PER_TASK = 50
_EXPECTED_SPLITS = {
    "libero_spatial": "test",
    "libero_object": "test",
    "libero_goal": "test",
    "libero_90": "train",
    "libero_10": "test",
}
_SOURCE_URI = "https://github.com/Lifelong-Robot-Learning/LIBERO"
_FAILURE_REPORT_MESSAGE = (
    "LIBERO Dataset conformance failed; see command stderr for local diagnostics"
)


class ConformanceError(RuntimeError):
    """A validation failure with a path-free message for JSON evidence."""

    def __init__(self, message: str, *, report_message: str | None = None) -> None:
        super().__init__(message)
        self.report_message = report_message or message


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConformanceError(message)


def _git(checkout_path: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout_path), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            f"could not inspect LIBERO checkout {checkout_path}: {detail.strip()}"
        ) from exc
    return completed.stdout.strip()


def _git_bytes(checkout_path: Path, *arguments: str) -> bytes:
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout_path), *arguments],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", b"")
        detail = os.fsdecode(stderr).strip() if stderr else str(exc)
        raise RuntimeError(f"could not inspect LIBERO checkout {checkout_path}: {detail}") from exc
    return completed.stdout


def _blob_oid(payload: bytes, *, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    digest.update(f"blob {len(payload)}\0".encode())
    digest.update(payload)
    return digest.hexdigest()


def _file_blob_oid(path: Path, *, algorithm: str) -> tuple[str, os.stat_result]:
    with path.open("rb") as stream:
        file_stat = os.fstat(stream.fileno())
        digest = hashlib.new(algorithm)
        digest.update(f"blob {file_stat.st_size}\0".encode())
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), file_stat


def _verify_tracked_worktree(repo_root: Path) -> None:
    raw_tree = _git_bytes(repo_root, "ls-tree", "-rz", "--full-tree", "HEAD")
    entries = [entry for entry in raw_tree.split(b"\0") if entry]
    _require(bool(entries), "LIBERO checkout HEAD contains no tracked files")
    object_format = _git(repo_root, "rev-parse", "--show-object-format")
    _require(
        object_format in hashlib.algorithms_available,
        f"unsupported Git object format {object_format!r}",
    )

    for entry in entries:
        metadata, separator, raw_relative = entry.partition(b"\t")
        _require(bool(separator), "could not parse tracked LIBERO tree entry")
        try:
            mode, object_type, expected_oid = metadata.decode("ascii").split()
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError("could not parse tracked LIBERO tree metadata") from exc
        relative = Path(os.fsdecode(raw_relative))
        path = repo_root / relative
        try:
            path_stat = path.lstat()
        except OSError as exc:
            raise RuntimeError(f"tracked path is missing from LIBERO checkout: {relative}") from exc

        if mode in {"100644", "100755"} and object_type == "blob":
            _require(
                stat.S_ISREG(path_stat.st_mode),
                f"tracked path type differs from HEAD: {relative}",
            )
            actual_oid, file_stat = _file_blob_oid(path, algorithm=object_format)
            expected_executable = mode == "100755"
            actual_executable = bool(file_stat.st_mode & 0o111)
            _require(
                actual_executable == expected_executable,
                f"tracked mode differs from HEAD: {relative}",
            )
        elif mode == "120000" and object_type == "blob":
            _require(
                stat.S_ISLNK(path_stat.st_mode),
                f"tracked path type differs from HEAD: {relative}",
            )
            actual_oid = _blob_oid(os.fsencode(os.readlink(path)), algorithm=object_format)
        elif mode == "160000" and object_type == "commit":
            _require(
                stat.S_ISDIR(path_stat.st_mode),
                f"tracked submodule is missing from LIBERO checkout: {relative}",
            )
            actual_oid = _git(path, "rev-parse", "HEAD")
        else:
            raise RuntimeError(
                f"unsupported tracked LIBERO tree entry: mode={mode}, type={object_type}"
            )
        _require(
            actual_oid == expected_oid,
            f"tracked content differs from HEAD: {relative}",
        )


def _verify_no_load_affecting_extras(repo_root: Path, import_root: Path) -> None:
    status = _git_bytes(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--ignore-submodules=none",
        "-z",
    )
    _require(
        not status,
        "LIBERO checkout has tracked or untracked changes; conformance requires the exact pin",
    )

    package_relative = (import_root / "libero").relative_to(repo_root)
    ignored = _git_bytes(
        repo_root,
        "ls-files",
        "--others",
        "--ignored",
        "--exclude-standard",
        "-z",
        "--",
        str(package_relative),
    )
    for raw_relative in (item for item in ignored.split(b"\0") if item):
        relative = Path(os.fsdecode(raw_relative))
        if relative.suffix == ".pyc" and "__pycache__" in relative.parts:
            # Explicit checkout sessions redirect bytecode lookup through
            # sys.pycache_prefix, so adjacent cache files cannot be imported.
            continue
        raise RuntimeError(
            f"LIBERO checkout contains an ignored file inside its import package: {relative}"
        )


def _checkout_provenance(checkout_path: Path, expected_revision: str) -> dict[str, Any]:
    checkout_path = checkout_path.expanduser().resolve()
    if not checkout_path.is_dir():
        raise ConformanceError(
            f"LIBERO checkout is not an existing directory: {checkout_path}",
            report_message="LIBERO checkout is not an existing directory",
        )
    import_root = _libero_import_root(checkout_path)
    repo_root = Path(_git(checkout_path, "rev-parse", "--show-toplevel")).resolve()
    _require(
        _within(import_root, repo_root),
        "LIBERO import package is outside the selected Git checkout",
    )
    package_root = import_root / "libero" / "libero"
    for name in ("benchmark", "bddl_files", "init_files", "assets"):
        _require((package_root / name).is_dir(), f"LIBERO checkout has no {name}/ directory")

    revision = _git(repo_root, "rev-parse", "--verify", "HEAD")
    _require(
        revision == expected_revision,
        f"LIBERO checkout revision mismatch: expected {expected_revision}, found {revision}",
    )
    _verify_tracked_worktree(repo_root)
    _verify_no_load_affecting_extras(repo_root, import_root)
    return {
        "checkout_revision": revision,
        "checkout_clean": True,
        # Paths are deliberately omitted: a report must not publish a user's
        # machine layout, and exact checkout identity is carried by the Git pin.
        "package_directories": ["assets", "bddl_files", "benchmark", "init_files"],
        "package_root": package_root,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _official_asset(root: Path, folder: str, filename: str, *, label: str) -> Path:
    candidate = (root / folder / filename).resolve()
    _require(_within(candidate, root), f"official {label} path escapes its asset root")
    _require(candidate.is_file(), f"official {label} file is missing: {folder}/{filename}")
    return candidate


def _array_content_record(values: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(values)
    description = {"dtype": values.dtype.str, "shape": list(values.shape)}
    digest = hashlib.sha256()
    digest.update(canonical_json(description).encode("utf-8"))
    digest.update(b"\0")
    digest.update(contiguous.tobytes(order="C"))
    return {**description, "content_sha256": digest.hexdigest()}


def _initial_states_record(states: Any, *, suite: str, task_index: int) -> dict[str, Any]:
    try:
        values = np.asarray(states)
    except Exception as exc:
        raise RuntimeError(
            f"LIBERO Initial States are not array-like for {suite} task {task_index}: {exc}"
        ) from exc
    _require(
        values.ndim >= 2 and values.shape[0] > 0 and all(size > 0 for size in values.shape[1:]),
        f"LIBERO Initial States have an empty shape for {suite} task {task_index}: {values.shape}",
    )
    _require(
        not values.dtype.hasobject,
        f"LIBERO Initial States use an object dtype for {suite} task {task_index}",
    )
    _require(
        np.issubdtype(values.dtype, np.number),
        f"LIBERO Initial States are not numeric for {suite} task {task_index}",
    )
    _require(
        bool(np.isfinite(values).all()),
        f"LIBERO Initial States contain non-finite values for {suite} task {task_index}",
    )
    return {
        **_array_content_record(values),
        "count": int(values.shape[0]),
        "states": [
            {"index": index, **_array_content_record(values[index])}
            for index in range(values.shape[0])
        ],
    }


def _official_snapshot(checkout_path: Path, package_root: Path) -> dict[str, Any]:
    suites: dict[str, Any] = {}
    registered_benchmarks: list[str]
    with _benchmark_api(checkout_path) as get_benchmark_dict:
        benchmarks = get_benchmark_dict()
        _require(isinstance(benchmarks, Mapping), "LIBERO registry must be a mapping")
        registered_benchmarks = sorted(str(name) for name in benchmarks)
        for suite in LIBERO_SUITES:
            expected_task_count = EXPECTED_TASK_COUNTS[suite]
            factory = _benchmark_factory(benchmarks, suite)
            _require(callable(factory), f"LIBERO suite factory is not callable: {suite}")
            try:
                benchmark = factory(0)
                task_count = int(benchmark.get_num_tasks())
            except Exception as exc:
                raise RuntimeError(
                    f"could not construct official LIBERO suite {suite}: {exc}"
                ) from exc
            _require(
                task_count == expected_task_count,
                f"LIBERO task count mismatch for {suite}: expected {expected_task_count}, "
                f"found {task_count}",
            )

            tasks: list[dict[str, Any]] = []
            for task_index in range(task_count):
                try:
                    task = benchmark.get_task(task_index)
                    task_name = _official_task_string(task, "name")
                    language = _official_task_string(task, "language")
                    problem = _official_task_string(task, "problem")
                    problem_folder = _official_task_string(task, "problem_folder")
                    bddl_file = _official_task_string(task, "bddl_file")
                    init_states_file = _official_task_string(task, "init_states_file")
                    initial_states = benchmark.get_task_init_states(task_index)
                    demonstration_path = str(benchmark.get_task_demonstration(task_index)).strip()
                except Exception as exc:
                    raise RuntimeError(
                        f"could not load official LIBERO metadata for {suite} task "
                        f"{task_index}: {exc}"
                    ) from exc
                _require(
                    bool(demonstration_path),
                    f"official demonstration path is empty for {suite} task {task_index}",
                )
                states_record = _initial_states_record(
                    initial_states,
                    suite=suite,
                    task_index=task_index,
                )
                _require(
                    states_record["count"] == EXPECTED_INITIAL_STATES_PER_TASK,
                    f"LIBERO Initial-State count mismatch for {suite} task {task_index}: "
                    f"expected {EXPECTED_INITIAL_STATES_PER_TASK}, "
                    f"found {states_record['count']}",
                )
                bddl_path = _official_asset(
                    package_root / "bddl_files",
                    problem_folder,
                    bddl_file,
                    label="BDDL",
                )
                init_states_path = _official_asset(
                    package_root / "init_files",
                    problem_folder,
                    init_states_file,
                    label="Initial-State",
                )
                tasks.append(
                    {
                        "task_index": task_index,
                        "task_name": task_name,
                        "language": language,
                        "problem": problem,
                        "problem_folder": problem_folder,
                        "bddl_file": bddl_file,
                        "bddl_sha256": _file_sha256(bddl_path),
                        "init_states_file": init_states_file,
                        "init_states_file_sha256": _file_sha256(init_states_path),
                        "initial_states": states_record,
                        "demonstration_path": demonstration_path,
                    }
                )
            _require(
                len({task["task_name"] for task in tasks}) == task_count,
                f"LIBERO suite {suite} contains duplicate Task names",
            )
            suites[suite] = {
                "task_count": task_count,
                "initial_state_count": sum(task["initial_states"]["count"] for task in tasks),
                "tasks": tasks,
            }
    return {"registered_benchmarks": registered_benchmarks, "suites": suites}


def _expected_env_payload(
    suite: str,
    task: Mapping[str, Any],
    initial_state_index: int,
    revision: str,
) -> dict[str, Any]:
    return {
        "benchmark": "libero",
        "environment_version": revision,
        "suite": suite,
        "task_order_index": 0,
        "task_index": task["task_index"],
        "task_name": task["task_name"],
        "problem_folder": task["problem_folder"],
        "bddl_file": task["bddl_file"],
        "init_states_file": task["init_states_file"],
        "initial_state_index": initial_state_index,
        "demonstration_path": task["demonstration_path"],
    }


def _validate_example(
    example: PreparedExample,
    *,
    suite: str,
    task: Mapping[str, Any],
    initial_state_index: int,
    source_order: int,
    revision: str,
) -> None:
    expected_record_id = _compose_identity(
        [suite, "0", str(task["task_index"]), str(task["task_name"]), str(initial_state_index)]
    )
    expected_split = _EXPECTED_SPLITS[suite]
    _require(example.source_id == suite, f"prepared source_id mismatch in {suite}")
    _require(example.source_record_id == expected_record_id, "prepared row identity mismatch")
    _require(example.source_order == source_order, f"prepared source order mismatch in {suite}")
    _require(example.split == expected_split, f"prepared split mismatch in {suite}")
    _require(example.group_id == suite, f"prepared group_id mismatch in {suite}")
    _require(example.statement == task["language"], f"prepared instruction mismatch in {suite}")
    _require(example.domain == "robotics", f"prepared domain mismatch in {suite}")
    _require(example.answer == "environment", f"prepared answer sentinel mismatch in {suite}")
    _require(example.grader_id == "environment_success", f"prepared grader mismatch in {suite}")
    _require(
        example.env_payload == _expected_env_payload(suite, task, initial_state_index, revision),
        f"prepared environment payload mismatch for {suite} row {source_order}",
    )
    _require(
        example.extra["source_metadata"] == {"problem": task["problem"]},
        f"prepared official metadata mismatch for {suite} row {source_order}",
    )
    _require(example.source_uri == _SOURCE_URI, f"prepared source URI mismatch in {suite}")
    _require(example.source_revision == revision, f"prepared source revision mismatch in {suite}")
    _require(example.builder_version == BUILDER_VERSION, f"prepared builder mismatch in {suite}")


def _validate_prepared_suite(
    prepared: PreparedDataset,
    *,
    suite: str,
    official_suite: Mapping[str, Any],
    revision: str,
) -> tuple[dict[str, Any], list[PreparedExample], dict[str, Any]]:
    reopened = open_dataset(prepared.root)
    _require(reopened == prepared, f"prepared Dataset did not reopen identically for {suite}")
    manifest = read_manifest(prepared.manifest_path)
    expected_split = _EXPECTED_SPLITS[suite]
    expected_rows = int(official_suite["initial_state_count"])
    _require(manifest.dataset_name == suite, f"manifest Dataset name mismatch for {suite}")
    _require(manifest.dataset_version == "v1", f"manifest Dataset version mismatch for {suite}")
    _require(manifest.builder_name == BUILDER_NAME, f"manifest builder mismatch for {suite}")
    _require(manifest.builder_version == BUILDER_VERSION, f"manifest version mismatch for {suite}")
    _require(manifest.source_revision == revision, f"manifest source revision mismatch for {suite}")
    _require(
        manifest.data_source
        == f"libero://checkout/{quote(revision, safe='')}/{quote(suite, safe='')}/0",
        f"manifest canonical source mismatch for {suite}",
    )
    _require(set(manifest.splits) == {expected_split}, f"manifest split mismatch for {suite}")
    split_manifest = manifest.splits[expected_split]
    _require(split_manifest.rows == expected_rows, f"manifest row count mismatch for {suite}")

    examples = read_prepared(suite, "v1", prepared.root.parent.parent)
    _require(len(examples) == expected_rows, f"prepared row count mismatch for {suite}")
    source_order = 0
    for task in official_suite["tasks"]:
        for initial_state_index in range(task["initial_states"]["count"]):
            _validate_example(
                examples[source_order],
                suite=suite,
                task=task,
                initial_state_index=initial_state_index,
                source_order=source_order,
                revision=revision,
            )
            source_order += 1
    _require(source_order == len(examples), f"prepared coverage mismatch for {suite}")
    manifest_record = manifest.model_dump(mode="json")
    summary = {
        "task_count": official_suite["task_count"],
        "official_initial_state_count": official_suite["initial_state_count"],
        "prepared_row_count": len(examples),
        "split": expected_split,
        "build_id": prepared.build_id,
        "manifest": {
            "schema_version": manifest.schema_version,
            "row_schema_version": manifest.row_schema_version,
            "builder_name": manifest.builder_name,
            "builder_version": manifest.builder_version,
            "source_fingerprint": manifest.source_fingerprint,
            "public_sha256": split_manifest.public_sha256,
            "private_sha256": split_manifest.private_sha256,
        },
        "tasks": official_suite["tasks"],
    }
    return summary, examples, manifest_record


def _build_all(
    checkout_path: Path,
    output_root: Path,
    official: Mapping[str, Any],
    revision: str,
) -> dict[str, tuple[dict[str, Any], list[PreparedExample], dict[str, Any]]]:
    results = {}
    for suite in LIBERO_SUITES:
        prepared = prepare_from_checkout(
            checkout_path=checkout_path,
            suite=suite,
            environment_version=revision,
            source_revision=revision,
            task_order_index=0,
            output_root=output_root,
            output_format="jsonl",
            if_exists="error",
        )
        results[suite] = _validate_prepared_suite(
            prepared,
            suite=suite,
            official_suite=official["suites"][suite],
            revision=revision,
        )
    return results


def run_conformance(
    *,
    checkout_path: Path | str,
    expected_revision: str = PINNED_LIBERO_REVISION,
) -> dict[str, Any]:
    """Run the complete pinned Dataset check and return a JSON-safe report."""

    checkout = Path(checkout_path).expanduser().resolve()
    expected_revision = expected_revision.strip()
    _require(bool(expected_revision), "expected_revision must be non-empty")
    provenance = _checkout_provenance(checkout, expected_revision)
    package_root = provenance.pop("package_root")

    first_official = _official_snapshot(checkout, package_root)
    expected_total_tasks = sum(EXPECTED_TASK_COUNTS.values())
    total_tasks = sum(item["task_count"] for item in first_official["suites"].values())
    total_initial_states = sum(
        item["initial_state_count"] for item in first_official["suites"].values()
    )
    _require(
        total_tasks == expected_total_tasks,
        f"expected {expected_total_tasks} official Tasks, found {total_tasks}",
    )
    _require(
        total_initial_states == expected_total_tasks * EXPECTED_INITIAL_STATES_PER_TASK,
        f"expected {expected_total_tasks * EXPECTED_INITIAL_STATES_PER_TASK} Initial States, "
        f"found {total_initial_states}",
    )

    with tempfile.TemporaryDirectory(prefix="alphaapollo-libero-conformance-") as work:
        work_root = Path(work)
        first_build = _build_all(checkout, work_root / "first", first_official, expected_revision)
        second_build = _build_all(
            checkout,
            work_root / "second",
            first_official,
            expected_revision,
        )

        suite_reports: dict[str, Any] = {}
        for suite in LIBERO_SUITES:
            first_summary, first_examples, first_manifest = first_build[suite]
            second_summary, second_examples, second_manifest = second_build[suite]
            _require(
                first_examples == second_examples,
                f"two canonical builds produced different rows for {suite}",
            )
            _require(
                first_manifest == second_manifest,
                f"two canonical builds produced different manifests for {suite}",
            )
            _require(
                first_summary == second_summary,
                f"two canonical builds produced different report evidence for {suite}",
            )
            suite_reports[suite] = first_summary

    second_official = _official_snapshot(checkout, package_root)
    _require(
        first_official == second_official,
        "official LIBERO metadata or Initial-State content changed during the run",
    )
    final_provenance = _checkout_provenance(checkout, expected_revision)
    final_provenance.pop("package_root")
    _require(
        final_provenance == provenance,
        "LIBERO checkout provenance changed during the conformance run",
    )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "passed",
        "source": {
            "uri": _SOURCE_URI,
            "expected_revision": expected_revision,
            **provenance,
            "registered_benchmarks": first_official["registered_benchmarks"],
            "conformed_partitions": list(LIBERO_SUITES),
        },
        "coverage": {
            "task_count": total_tasks,
            "initial_state_count": total_initial_states,
            "prepared_row_count": sum(
                report["prepared_row_count"] for report in suite_reports.values()
            ),
        },
        "checks": {
            "checkout_revision_and_cleanliness": "passed",
            "registry_task_counts": "passed",
            "bddl_and_initial_state_files": "passed",
            "all_initial_state_content": "passed",
            "prepared_metadata_and_identity": "passed",
            "manifest_integrity": "passed",
            "two_build_determinism": "passed",
        },
        "suites": suite_reports,
        "non_goals": [
            "Simulator execution",
            "Backend behavioral parity",
            "evaluator scheduling or aggregation",
            "VLA observation and action adaptation",
            "Demonstration trajectory loading",
        ],
    }


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout-path", type=Path, required=True)
    parser.add_argument(
        "--expected-revision",
        default=PINNED_LIBERO_REVISION,
        help=f"exact official LIBERO commit (default: {PINNED_LIBERO_REVISION})",
    )
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_conformance(
            checkout_path=args.checkout_path,
            expected_revision=args.expected_revision,
        )
    except Exception as exc:  # noqa: BLE001 - every failed check must produce JSON evidence
        error_message = (
            exc.report_message if isinstance(exc, ConformanceError) else _FAILURE_REPORT_MESSAGE
        )
        report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "status": "failed",
            "source": {
                "uri": _SOURCE_URI,
                "expected_revision": args.expected_revision,
            },
            "error": {
                "type": type(exc).__name__,
                "message": error_message,
            },
        }
        _write_report(args.report, report)
        print(f"LIBERO Dataset conformance failed: {exc}", file=sys.stderr)
        return 1
    _write_report(args.report, report)
    print(
        f"LIBERO Dataset conformance passed: {report['coverage']['task_count']} Tasks, "
        f"{report['coverage']['initial_state_count']} Initial States; report={args.report}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
