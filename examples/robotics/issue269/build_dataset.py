"""Materialize the four immutable LIBERO-Pro Issue 269 task instances."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .spec import (
    CASE_ORDER,
    CASES,
    DATASET_NAME,
    DATASET_SCHEMA_VERSION,
    DATASET_VERSION,
    ENVIRONMENT_VERSION,
    EVALUATION_SEED,
    PACKAGE_DISTRIBUTION,
    PACKAGE_VERSION,
    PI05_CHECKPOINT_REVISION,
    PI05_MODEL,
    PI05_RUNTIME,
    PI05_TOKENIZER_SHA256,
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def selected_state_sha256(value: Any) -> str:
    """Hash the exact numeric state consumed by ``env.set_init_state``."""

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError("building LIBERO-Pro data requires numpy") from exc
    array = np.ascontiguousarray(np.asarray(value))
    return sha256_bytes(array.tobytes())


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows
    )


def _package_resources() -> tuple[Any, Any, Path, Path]:
    try:
        installed = importlib.metadata.version(PACKAGE_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"{ENVIRONMENT_VERSION} must be installed to build this bundle") from exc
    if installed != PACKAGE_VERSION:
        raise RuntimeError(
            f"{PACKAGE_DISTRIBUTION} version mismatch: expected {PACKAGE_VERSION}, got {installed}"
        )
    try:
        from liberopro.liberopro import get_libero_path
        from liberopro.liberopro.benchmark import get_benchmark
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError("the installed package does not expose LIBERO-Pro") from exc
    return (
        get_benchmark,
        get_libero_path,
        Path(get_libero_path("bddl_files")).resolve(),
        Path(get_libero_path("init_states")).resolve(),
    )


def _write_checksums(root: Path) -> None:
    rows: list[str] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == "checksums.sha256":
            continue
        rows.append(f"{sha256_bytes(path.read_bytes())}  {path.relative_to(root).as_posix()}")
    (root / "checksums.sha256").write_text("\n".join(rows) + "\n", encoding="ascii")


def build_dataset(output_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Build atomically and return the emitted case manifest."""

    output_dir = output_dir.resolve()
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_dir}")
    get_benchmark, _, bddl_root, init_root = _package_resources()
    temp_parent = output_dir.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=temp_parent))
    try:
        public_rows: list[dict[str, Any]] = []
        private_rows: list[dict[str, Any]] = []
        manifest_cases: list[dict[str, Any]] = []
        for case in CASES:
            suite = get_benchmark(case.suite)()
            suite_task = suite.get_task(case.task_index)
            actual = {
                "task_name": suite_task.name,
                "instruction": suite_task.language.strip(),
                "problem_folder": suite_task.problem_folder,
                "bddl_file": suite_task.bddl_file,
                "init_states_file": suite_task.init_states_file,
            }
            expected = {"task_name": case.task_name, "instruction": case.instruction}
            for key, expected_value in expected.items():
                if actual[key] != expected_value:
                    raise RuntimeError(
                        f"{case.case_id} {key} mismatch: expected {expected_value!r}, "
                        f"got {actual[key]!r}"
                    )
            source_bddl = bddl_root / actual["problem_folder"] / actual["bddl_file"]
            source_init = init_root / actual["problem_folder"] / actual["init_states_file"]
            bddl_digest = sha256_bytes(source_bddl.read_bytes())
            init_digest = sha256_bytes(source_init.read_bytes())
            states = suite.get_task_init_states(case.task_index)
            if case.initial_state_index >= len(states):
                raise RuntimeError(f"{case.case_id} initial state index is out of range")
            state_digest = selected_state_sha256(states[case.initial_state_index])
            for name, actual_digest, expected_digest in (
                ("BDDL", bddl_digest, case.bddl_sha256),
                ("init states", init_digest, case.init_states_sha256),
                ("selected state", state_digest, case.selected_state_sha256),
            ):
                if actual_digest != expected_digest:
                    raise RuntimeError(
                        f"{case.case_id} {name} SHA256 mismatch: expected "
                        f"{expected_digest}, got {actual_digest}"
                    )
            relative_bddl = Path("assets/bddl") / case.suite / actual["bddl_file"]
            relative_init = Path("assets/init_states") / case.suite / actual["init_states_file"]
            (temp / relative_bddl).parent.mkdir(parents=True, exist_ok=True)
            (temp / relative_init).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_bddl, temp / relative_bddl)
            shutil.copyfile(source_init, temp / relative_init)
            task_payload = {
                "benchmark": "liberopro",
                "environment_version": ENVIRONMENT_VERSION,
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "dataset_name": DATASET_NAME,
                "dataset_version": DATASET_VERSION,
                "case_id": case.case_id,
                "suite": case.suite,
                "task_order_index": 0,
                "task_index": case.task_index,
                "task_name": actual["task_name"],
                "problem_folder": actual["problem_folder"],
                "bddl_file": actual["bddl_file"],
                "init_states_file": actual["init_states_file"],
                "bddl_asset": relative_bddl.as_posix(),
                "init_states_asset": relative_init.as_posix(),
                "bddl_sha256": bddl_digest,
                "init_states_sha256": init_digest,
                "initial_state_index": case.initial_state_index,
                "selected_state_sha256": state_digest,
                "package_distribution": PACKAGE_DISTRIBUTION,
                "package_version": PACKAGE_VERSION,
                "evaluation_seed": EVALUATION_SEED,
                "pi05_model": PI05_MODEL,
                "pi05_checkpoint_revision": PI05_CHECKPOINT_REVISION,
                "pi05_tokenizer_sha256": PI05_TOKENIZER_SHA256,
                "pi05_runtime": PI05_RUNTIME,
                "max_episode_steps": case.max_episode_steps,
            }
            public_rows.append(
                {
                    "task_id": case.case_id,
                    "problem": case.instruction,
                    "source_id": DATASET_NAME,
                    "split": case.case_id,
                }
            )
            private_rows.append({"task_id": case.case_id, "env_payload": task_payload})
            manifest_cases.append(
                {
                    "id": case.case_id,
                    "instruction": case.instruction,
                    **{key: task_payload[key] for key in task_payload if key not in {"case_id"}},
                }
            )
        manifest = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "dataset": {"name": DATASET_NAME, "version": DATASET_VERSION},
            "case_order": list(CASE_ORDER),
            "package": {"distribution": PACKAGE_DISTRIBUTION, "version": PACKAGE_VERSION},
            "cases": manifest_cases,
        }
        preprocessing = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "builder": "examples.robotics.issue269.build_dataset",
            "deterministic": True,
            "selected_state_hash": "sha256(contiguous numpy array raw bytes)",
            "source": {"distribution": PACKAGE_DISTRIBUTION, "version": PACKAGE_VERSION},
        }
        (temp / "public.jsonl").write_bytes(_jsonl_bytes(public_rows))
        (temp / "robot_task_payloads.jsonl").write_bytes(_jsonl_bytes(private_rows))
        (temp / "case_manifest.json").write_bytes(_json_bytes(manifest))
        (temp / "preprocessing_manifest.json").write_bytes(_json_bytes(preprocessing))
        (temp / "README.md").write_text(
            "# Issue 269 LIBERO-Pro prepared bundle\n\n"
            "Generated by `python -m examples.robotics.issue269.build_dataset`. "
            "Do not edit generated files; rebuild them from rpent-liberopro==0.1.1.\n",
            encoding="utf-8",
        )
        _write_checksums(temp)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temp.replace(output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def validate_case_payload(payload: dict[str, Any], case_id: str) -> None:
    """Refuse a prepared row that is not the predeclared historical instance."""

    cases = {case.case_id: case for case in CASES}
    if case_id not in cases:
        raise RuntimeError(f"unknown Issue 269 case id {case_id!r}")
    case = cases[case_id]
    expected = {
        "benchmark": "liberopro",
        "environment_version": ENVIRONMENT_VERSION,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "case_id": case.case_id,
        "suite": case.suite,
        "task_order_index": 0,
        "task_index": case.task_index,
        "task_name": case.task_name,
        "initial_state_index": case.initial_state_index,
        "bddl_sha256": case.bddl_sha256,
        "init_states_sha256": case.init_states_sha256,
        "selected_state_sha256": case.selected_state_sha256,
        "package_distribution": PACKAGE_DISTRIBUTION,
        "package_version": PACKAGE_VERSION,
        "evaluation_seed": EVALUATION_SEED,
        "pi05_model": PI05_MODEL,
        "pi05_checkpoint_revision": PI05_CHECKPOINT_REVISION,
        "pi05_tokenizer_sha256": PI05_TOKENIZER_SHA256,
        "pi05_runtime": PI05_RUNTIME,
        "max_episode_steps": case.max_episode_steps,
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Issue 269 prepared contract mismatch for {case_id}: {mismatches}")


def verify_dataset(root: Path) -> dict[str, Any]:
    """Verify the immutable bundle before opening a simulator or model service."""

    root = root.resolve()
    required = {
        "public.jsonl",
        "robot_task_payloads.jsonl",
        "case_manifest.json",
        "preprocessing_manifest.json",
        "checksums.sha256",
        "README.md",
    }
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise FileNotFoundError(f"Issue 269 bundle is missing required files: {missing}")
    declared: dict[str, str] = {}
    for number, line in enumerate((root / "checksums.sha256").read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as exc:
            raise RuntimeError(f"invalid checksums.sha256 line {number}") from exc
        if relative in declared:
            raise RuntimeError(f"duplicate checksum entry for {relative!r}")
        declared[relative] = digest
    actual_files = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and item.name != "checksums.sha256"
    }
    if set(declared) != actual_files:
        raise RuntimeError(
            "Issue 269 checksum file set mismatch: "
            f"missing={sorted(actual_files - set(declared))}, "
            f"extra={sorted(set(declared) - actual_files)}"
        )
    for relative, expected in declared.items():
        actual = sha256_bytes((root / relative).read_bytes())
        if actual != expected:
            raise RuntimeError(
                f"Issue 269 checksum mismatch for {relative}: expected {expected}, got {actual}"
            )
    manifest = json.loads((root / "case_manifest.json").read_text())
    if manifest.get("case_order") != list(CASE_ORDER):
        raise RuntimeError("Issue 269 case manifest does not preserve C1-C4 order")
    manifest_cases = manifest.get("cases", [])
    ids = [case.get("id") for case in manifest_cases]
    if ids != list(CASE_ORDER):
        raise RuntimeError(f"Issue 269 case manifest ids mismatch: {ids}")

    public_rows = [json.loads(line) for line in (root / "public.jsonl").read_text().splitlines()]
    private_rows = [
        json.loads(line) for line in (root / "robot_task_payloads.jsonl").read_text().splitlines()
    ]
    if [row.get("task_id") for row in public_rows] != list(CASE_ORDER):
        raise RuntimeError("Issue 269 public rows do not preserve C1-C4 identity and order")
    if [row.get("task_id") for row in private_rows] != list(CASE_ORDER):
        raise RuntimeError("Issue 269 private rows do not preserve C1-C4 identity and order")
    cases = {case.case_id: case for case in CASES}
    for public, private, manifest_case in zip(
        public_rows, private_rows, manifest_cases, strict=True
    ):
        case_id = public["task_id"]
        case = cases[case_id]
        expected_public = {
            "task_id": case_id,
            "problem": case.instruction,
            "source_id": DATASET_NAME,
            "split": case_id,
        }
        if public != expected_public:
            raise RuntimeError(f"Issue 269 public row mismatch for {case_id}")
        payload = private.get("env_payload")
        if not isinstance(payload, dict):
            raise RuntimeError(f"Issue 269 private row payload must be an object for {case_id}")
        validate_case_payload(payload, case_id)
        if (
            manifest_case.get("id") != case_id
            or manifest_case.get("instruction") != case.instruction
        ):
            raise RuntimeError(f"Issue 269 case manifest entry mismatch for {case_id}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_dataset(args.output), indent=2, sort_keys=True))
        return
    build_dataset(args.output, overwrite=args.overwrite)
    verify_dataset(args.output)


if __name__ == "__main__":
    main()
