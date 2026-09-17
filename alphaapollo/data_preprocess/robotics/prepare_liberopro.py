"""Prepare native LIBERO-Pro rows from a pinned published asset checkout.

The native profile consumes files already downloaded from one immutable
Hugging Face revision. It never imports a packaged LIBERO-Pro distribution or
generates assets while preparing/scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.request import urlopen

from alphaapollo.common.execution.robotics.sources import source as _source
from alphaapollo.data_preprocess.core import (
    BuildRequest,
    ExistingPolicy,
    OutputFormat,
    PreparedDataset,
    PreparedExample,
    prepare_dataset,
    raw_digest,
    task_uid,
)
from alphaapollo.data_preprocess.io import default_root
from alphaapollo.data_preprocess.robotics._prepare_libero.checkout import benchmark_api
from alphaapollo.data_preprocess.robotics._prepare_libero.provenance import verify_pinned_source

__all__ = [
    "LIBEROPRO_SUITES",
    "LIBEROPRO_UNAVAILABLE_SUITES",
    "LIBEROPRO_SOURCE_REVISION",
    "prepare",
    "prepare_assets",
]

BUILDER_NAME = "liberopro"
BUILDER_VERSION = "1"
LIBEROPRO_SOURCE_URI = "https://github.com/Zxy-MLlab/LIBERO-PRO"
LIBEROPRO_SOURCE_REVISION = "13613f0cc90e3869b157d34f7a88e7d6041cd423"
LIBEROPRO_HF_REVISION = "c86fc3b8293185a6f373677018ff3e37f8391602"
# SHA-256 of the canonical ``path\tblob_oid\n`` mapping returned by the
# pinned HF tree API.  This makes the offline snapshot cache independently
# verifiable instead of trusting a caller-edited manifest or cache.
LIBEROPRO_HF_TREE_SHA256 = "a85649d768217f0c661e1dae255800d95781257ad933f4dd206f560f77ff49e1"
LIBEROPRO_ROLLOUTS_PER_TASK = 50
_BASE_SUITES = ("libero_goal", "libero_spatial", "libero_10", "libero_object")
_PUBLISHED_PERTURBATIONS = ("object", "swap", "lan", "task")
_UNPUBLISHED_PERTURBATIONS = ("env",)
LIBEROPRO_SUITES = tuple(
    f"{suite}_{kind}" for suite in _BASE_SUITES for kind in _PUBLISHED_PERTURBATIONS
)
LIBEROPRO_UNAVAILABLE_SUITES = tuple(
    f"{suite}_{kind}" for suite in _BASE_SUITES for kind in _UNPUBLISHED_PERTURBATIONS
)
LIBEROPRO_CHECKOUT = _source("liberopro")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _instruction(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"\(:language\s+(?:\"([^\"]+)\"|([^\)]+))\)", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"LIBERO-Pro BDDL has no (:language ...) instruction: {path}")
    return (match.group(1) or match.group(2) or "").strip()


def _initial_state_count(path: Path) -> int:
    try:
        import torch

        states = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - identify the asset failure
        raise ValueError(f"cannot load LIBERO-Pro initial states {path}: {exc}") from exc
    try:
        count = len(states)
    except TypeError as exc:
        raise ValueError(f"LIBERO-Pro initial states are not a sequence: {path}") from exc
    if count < 50:
        raise ValueError(
            f"LIBERO-Pro asset has {count} initial states, expected at least 50: {path}"
        )
    return count


def _trusted_asset_manifest(asset_root: Path) -> tuple[str, dict[str, str]]:
    """Load the revision-specific manifest shipped beside an HF snapshot."""

    path = asset_root / "manifest.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"LIBERO-Pro asset snapshot must include a trusted manifest at {path}; "
            "run this module with --asset-root <snapshot> --prepare-assets first"
        ) from exc
    if raw.get("hf_revision") != LIBEROPRO_HF_REVISION:
        raise ValueError("LIBERO-Pro asset manifest revision does not match the pinned HF revision")
    files = raw.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("LIBERO-Pro asset manifest must contain a non-empty files mapping")
    normalized: dict[str, str] = {}
    for relative, digest in files.items():
        if not isinstance(relative, str) or not isinstance(digest, str):
            raise ValueError("LIBERO-Pro asset manifest entries must be string path/digest pairs")
        normalized[relative] = digest
    manifest_id = raw.get("manifest_id")
    if not isinstance(manifest_id, str) or not manifest_id.strip():
        manifest_id = hashlib.sha256(
            "".join(f"{key}\t{normalized[key]}\n" for key in sorted(normalized)).encode()
        ).hexdigest()
    return manifest_id, normalized


@lru_cache(maxsize=8)
def _hf_file_oids(asset_root: Path) -> dict[str, str]:
    """Return immutable file identities from the pinned HF tree revision.

    ``prepare_assets`` stores the verified tree metadata under
    ``.cache/huggingface/trees``. Prefer that pinned cache so
    offline GPU workers can validate assets; fall back to the HF API when the
    cache is absent.
    """

    cache_path = asset_root / ".cache" / "huggingface" / "trees" / f"{LIBEROPRO_HF_REVISION}.json"
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_files = cached.get("files", {})
            files = {
                path: value["blob_id"]
                for path, value in cached_files.items()
                if isinstance(path, str)
                and isinstance(value, dict)
                and isinstance(value.get("blob_id"), str)
            }
        except (OSError, json.JSONDecodeError, AttributeError, TypeError, KeyError) as exc:
            raise ValueError(f"invalid pinned LIBERO-Pro HF tree cache: {cache_path}") from exc
        if files and _hf_tree_digest(files) == LIBEROPRO_HF_TREE_SHA256:
            return files
        raise ValueError(f"pinned LIBERO-Pro HF tree cache digest mismatch: {cache_path}")

    url = (
        "https://huggingface.co/api/datasets/zhouxueyang/LIBERO-Pro/tree/"
        f"{LIBEROPRO_HF_REVISION}?recursive=true&expand=false&limit=1000"
    )
    try:
        with urlopen(url, timeout=30) as response:  # noqa: S310 - pinned HTTPS URL
            entries = json.load(response)
    except Exception as exc:  # noqa: BLE001 - preserve a reproducibility failure
        raise ValueError(f"cannot resolve pinned LIBERO-Pro HF tree: {exc}") from exc
    if not isinstance(entries, list):
        raise ValueError("pinned LIBERO-Pro HF tree response is not a file list")
    files = {
        entry["path"]: entry["oid"]
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and isinstance(entry.get("oid"), str)
        and entry.get("type") == "file"
    }
    if not files:
        raise ValueError("pinned LIBERO-Pro HF tree contains no files")
    if _hf_tree_digest(files) != LIBEROPRO_HF_TREE_SHA256:
        raise ValueError("pinned LIBERO-Pro HF tree digest does not match the pinned revision")
    return files


def _hf_tree_digest(files: dict[str, str]) -> str:
    canonical = "".join(f"{path}\t{files[path]}\n" for path in sorted(files))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _git_blob_oid(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _verify_trusted_asset(
    asset_root: Path,
    relative: str,
    trusted_files: dict[str, str],
    upstream_files: dict[str, str] | None = None,
) -> None:
    expected = trusted_files.get(relative)
    local = asset_root / relative
    if expected is None:
        raise ValueError(f"LIBERO-Pro asset is absent from the trusted manifest: {relative}")
    if not local.is_file() or _sha256(local) != expected:
        raise ValueError(f"LIBERO-Pro asset does not match the trusted manifest: {relative}")
    if upstream_files is not None:
        upstream_oid = upstream_files.get(relative)
        if upstream_oid is None:
            raise ValueError(f"LIBERO-Pro asset is absent from the pinned HF tree: {relative}")
        if _git_blob_oid(local) != upstream_oid:
            raise ValueError(
                f"LIBERO-Pro asset does not match the pinned HF tree identity: {relative}"
            )


def _write_new_asset_metadata(path: Path, data: dict[str, Any]) -> None:
    """Publish a complete metadata file without replacing an existing one."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.link(staged, path)
        finally:
            staged.unlink()


def prepare_assets(*, asset_root: Path) -> Path:
    """Verify downloaded native cells and freeze their input manifest, without unpickling."""

    suites = [
        suite
        for suite in LIBEROPRO_SUITES
        if any((asset_root / folder / suite).exists() for folder in ("bddl_files", "init_files"))
    ]
    if not suites:
        raise ValueError(f"no published LIBERO-Pro cell directories found at {asset_root}")
    upstream_files = _hf_file_oids(asset_root)
    files: dict[str, str] = {}
    for suite in suites:
        for folder, extension in (("bddl_files", ".bddl"), ("init_files", ".pruned_init")):
            prefix = f"{folder}/{suite}/"
            paths = sorted(
                path
                for path in upstream_files
                if path.startswith(prefix) and path.endswith(extension)
            )
            if not paths:
                raise ValueError(f"pinned HF tree has no {extension} assets for {suite}")
            for relative in paths:
                path = asset_root / relative
                if not path.is_file():
                    raise ValueError(f"incomplete LIBERO-Pro cell {suite}: missing {relative}")
                files[relative] = _sha256(path)
                _verify_trusted_asset(asset_root, relative, files, upstream_files)

    manifest_path = asset_root / "manifest.json"
    if manifest_path.exists():
        _, existing_files = _trusted_asset_manifest(asset_root)
        if existing_files != files:
            raise ValueError(
                "existing LIBERO-Pro manifest does not match the downloaded cells; "
                "prepare a separate snapshot directory instead of replacing it"
            )

    cache_path = asset_root / ".cache" / "huggingface" / "trees" / f"{LIBEROPRO_HF_REVISION}.json"
    if not cache_path.exists():
        _write_new_asset_metadata(
            cache_path,
            {"files": {path: {"blob_id": oid} for path, oid in upstream_files.items()}},
        )
    if not manifest_path.exists():
        _write_new_asset_metadata(
            manifest_path, {"hf_revision": LIBEROPRO_HF_REVISION, "files": files}
        )
    return manifest_path


def _official_task_names(suite: str) -> tuple[str, ...]:
    """Return task names in the order exposed by the pinned Pro registry."""

    verify_pinned_source(LIBEROPRO_CHECKOUT, LIBEROPRO_SOURCE_REVISION)
    with benchmark_api(LIBEROPRO_CHECKOUT) as get_benchmark_dict:
        benchmarks = get_benchmark_dict()
        factory = next(
            (value for name, value in benchmarks.items() if str(name).lower() == suite.lower()),
            None,
        )
        if not callable(factory):
            raise ValueError(f"LIBERO-Pro suite {suite!r} is not registered in the pinned checkout")
        benchmark = factory(0)
        return tuple(benchmark.get_task(index).name for index in range(benchmark.get_num_tasks()))


def _normalizer(*, suite: str, output_version: str):
    def normalize(raw: dict[str, Any], context: Any) -> PreparedExample:
        payload = {
            "benchmark": "liberopro",
            "environment_version": output_version,
            "source_kind": "official_checkout",
            "source_revision": LIBEROPRO_SOURCE_REVISION,
            "asset_manifest_id": raw["asset_manifest_id"],
            "suite": raw["suite"],
            "perturbation": raw["perturbation"],
            "task_order_index": 0,
            "task_index": raw["task_index"],
            "task_name": raw["task_name"],
            "problem_folder": raw["problem_folder"],
            # The suite registry identifies a task by its file names.  The
            # manifest paths identify the immutable published assets that the
            # backend must actually open.
            "bddl_file": raw["bddl_file"].split("/")[-1],
            "init_states_file": raw["init_states_file"].split("/")[-1],
            "asset_bddl_path": raw["bddl_file"],
            "asset_init_states_path": raw["init_states_file"],
            "asset_bddl_sha256": raw["bddl_sha256"],
            "asset_init_states_sha256": raw["init_states_sha256"],
            "initial_state_count": raw["initial_state_count"],
            "initial_state_index": raw["initial_state_index"],
        }
        return PreparedExample(
            task_uid=task_uid(context.source_id, raw["source_record_id"]),
            source_id=context.source_id,
            source_record_id=raw["source_record_id"],
            source_order=context.source_order,
            split=context.split,
            group_id=suite,
            statement=raw["instruction"],
            domain="robotics",
            answer="environment",
            answer_type="none",
            env_payload=payload,
            extra={
                "source_fields": sorted(raw),
                "source_metadata": {"hf_revision": LIBEROPRO_HF_REVISION},
            },
            grader_id="environment_success",
            source_uri=LIBEROPRO_SOURCE_URI,
            source_revision=LIBEROPRO_SOURCE_REVISION,
            dataset_license="unverified",
            original_content_owner="unverified",
            original_content_license="unverified",
            raw_digest=raw_digest(raw),
            builder_version=context.builder_version,
        )

    return normalize


def prepare(
    *,
    asset_root: Path,
    suite: str,
    output_root: Path | None = None,
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
    environment_version: str = "liberopro_native_v1",
) -> PreparedDataset:
    if suite not in LIBEROPRO_SUITES and suite not in LIBEROPRO_UNAVAILABLE_SUITES:
        raise ValueError(f"unsupported LIBERO-Pro suite {suite!r}")
    base, perturbation = suite.rsplit("_", 1)
    if perturbation == "env":
        raise ValueError("LIBERO-Pro env assets are not published in the pinned HF revision")
    bddl_root = Path(asset_root) / "bddl_files" / suite
    init_root = Path(asset_root) / "init_files" / suite
    if not bddl_root.is_dir() or not init_root.is_dir():
        raise ValueError(
            f"missing LIBERO-Pro asset directory for {suite}: {bddl_root} / {init_root}"
        )
    manifest_id, trusted_files = _trusted_asset_manifest(Path(asset_root))
    upstream_files = _hf_file_oids(Path(asset_root))
    rows: list[dict[str, Any]] = []
    for index, task_name in enumerate(_official_task_names(suite)):
        bddl = bddl_root / f"{task_name}.bddl"
        if not bddl.is_file():
            raise ValueError(
                f"official task {task_name!r} is missing from the published asset snapshot: {bddl}"
            )
        init = init_root / f"{bddl.stem}.pruned_init"
        if not init.is_file():
            raise ValueError(f"missing initial-state file for {bddl.name}: {init}")
        bddl_relative = str(bddl.relative_to(asset_root))
        init_relative = str(init.relative_to(asset_root))
        _verify_trusted_asset(Path(asset_root), bddl_relative, trusted_files, upstream_files)
        _verify_trusted_asset(Path(asset_root), init_relative, trusted_files, upstream_files)
        count = _initial_state_count(init)
        instruction = _instruction(bddl)
        for initial_state_index in range(LIBEROPRO_ROLLOUTS_PER_TASK):
            rows.append(
                {
                    "source_record_id": f"{suite}:{index}:{initial_state_index}",
                    "asset_manifest_id": manifest_id,
                    "suite": suite,
                    "perturbation": perturbation,
                    "task_index": index,
                    "task_name": bddl.stem,
                    "problem_folder": suite,
                    "bddl_file": bddl_relative,
                    "init_states_file": init_relative,
                    "instruction": instruction,
                    "initial_state_count": count,
                    "initial_state_index": initial_state_index,
                    "bddl_sha256": _sha256(bddl),
                    "init_states_sha256": _sha256(init),
                }
            )
    expected_rows = 10 * LIBEROPRO_ROLLOUTS_PER_TASK
    if len(rows) != expected_rows:
        raise ValueError(
            f"LIBERO-Pro suite {suite} must contain exactly {expected_rows} indexed rows, "
            f"found {len(rows)}"
        )
    request = BuildRequest(
        dataset_name=suite,
        dataset_version="v1",
        data_source=f"{LIBEROPRO_SOURCE_URI}/tree/{LIBEROPRO_SOURCE_REVISION}",
        revision=LIBEROPRO_SOURCE_REVISION,
        splits=("test",),
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )
    return prepare_dataset(
        request,
        _normalizer(suite=suite, output_version=environment_version),
        builder_name=BUILDER_NAME,
        builder_version=BUILDER_VERSION,
        build_options={
            "source_mode": "published-hf-assets",
            "environment_version": environment_version,
            "hf_revision": LIBEROPRO_HF_REVISION,
            "source_revision": LIBEROPRO_SOURCE_REVISION,
            "suite": suite,
        },
        source_rows={"test": rows},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=LIBEROPRO_SUITES)
    mode.add_argument(
        "--prepare-assets",
        action="store_true",
        help="verify downloaded cells and create their input manifest and offline tree metadata",
    )
    parser.add_argument("--output-root", type=Path, default=default_root())
    parser.add_argument(
        "--format", choices=[item.value for item in OutputFormat], default="parquet"
    )
    args = parser.parse_args(argv)
    if args.prepare_assets:
        print(prepare_assets(asset_root=args.asset_root))
        return 0
    print(
        prepare(
            asset_root=args.asset_root,
            suite=args.suite,
            output_root=args.output_root,
            output_format=args.format,
        ).root
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
