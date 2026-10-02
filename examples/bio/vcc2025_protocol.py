"""Freeze the public VCC 2025 split contract without reading response matrices."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

from alphaapollo.common.execution.bio.state_binding import STATE_MODEL_DIRECTORY

EXPERIMENT_ID = "vcc2025-frozen-vc-analog"
CONTROL_LABEL = "non-targeting"
EXPECTED_GENE_COUNT = 18_080
CELL_EVAL_COMMIT = "6928cf8bd7a706040ccfd13119e4085726dee64a"
STATE_PERT_MAP = f"{STATE_MODEL_DIRECTORY}/pert_onehot_map.pt"

SPLIT_FILES = {
    "train": ("train_h5ad", "train_counts", "adata_Training.h5ad", "pert_counts_Training.csv"),
    "validation": (
        "validation_h5ad",
        "validation_counts",
        "adata_Validation.h5ad",
        "pert_counts_Validation.csv",
    ),
    "test": ("test_h5ad", "test_counts", "adata_Test.h5ad", "pert_counts_Test.csv"),
}
ALLOWED_HDF5_PATHS = (
    "obs/target_gene/categories",
    "obs/target_gene/codes",
    "var/_index",
)
PROHIBITED_HDF5_PATHS = ("X", "layers", "raw/X", "obsm", "varm")


@dataclass(frozen=True, slots=True)
class ProtocolConfig:
    run_dir: Path
    asset_dir: Path
    state_image: str


StateSupportReader = Callable[[str], Sequence[str]]


class ProtocolError(ValueError):
    """A fail-closed violation of the frozen split contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _decode_strings(values: object) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _read_h5ad_public_metadata(path: Path) -> dict[str, object]:
    """Read only public labels and axes; never resolve X or another response path."""

    import h5py

    with h5py.File(path, "r") as handle:
        missing = [item for item in ALLOWED_HDF5_PATHS if item not in handle]
        if missing:
            raise ProtocolError(f"missing H5AD metadata paths in {path.name}: {missing}")
        categories = _decode_strings(handle["obs/target_gene/categories"][()])
        codes = handle["obs/target_gene/codes"][()]
        genes = _decode_strings(handle["var/_index"][()])
    if len(categories) != len(set(categories)):
        raise ProtocolError(f"duplicate target categories in {path.name}")
    if len(genes) != len(set(genes)):
        raise ProtocolError(f"non-unique gene axis in {path.name}")
    counts: Counter[str] = Counter()
    for code in codes.tolist():
        if not isinstance(code, Integral) or code < 0 or code >= len(categories):
            raise ProtocolError(f"invalid categorical code in {path.name}: {code}")
        counts[categories[int(code)]] += 1
    return {
        "n_obs": len(codes),
        "n_vars": len(genes),
        "target_cell_counts": dict(sorted(counts.items())),
        "gene_identifiers": genes,
        "accessed_hdf5_paths": list(ALLOWED_HDF5_PATHS),
    }


def _read_count_contract(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = ["target_gene", "n_cells", "median_umi_per_cell"]
        if reader.fieldnames != expected:
            raise ProtocolError(f"unexpected count-manifest columns in {path.name}")
        rows: list[dict[str, object]] = []
        seen: set[str] = set()
        for row in reader:
            target = row["target_gene"]
            if not target or target in seen:
                raise ProtocolError(f"duplicate or empty target in {path.name}: {target!r}")
            seen.add(target)
            count = int(row["n_cells"])
            if count <= 0:
                raise ProtocolError(f"non-positive cell count in {path.name}: {target}")
            rows.append(
                {
                    "target_gene": target,
                    "required_prediction_cells": count,
                    "median_umi_per_cell": float(row["median_umi_per_cell"]),
                }
            )
    if not rows:
        raise ProtocolError(f"empty count manifest: {path.name}")
    return rows


def _read_gene_contract(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if any(len(row) != 1 or not row[0] for row in rows):
        raise ProtocolError("gene_names.csv must be a non-empty, headerless single column")
    genes = [row[0] for row in rows]
    if len(genes) != EXPECTED_GENE_COUNT or len(genes) != len(set(genes)):
        raise ProtocolError("gene_names.csv must contain 18,080 unique ordered identifiers")
    return genes


def _asset_lookup(run_dir: Path) -> dict[str, dict[str, object]]:
    path = run_dir / "assets/asset_manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProtocolError("asset manifest is missing or invalid") from error
    records = payload.get("assets")
    if not isinstance(records, list):
        raise ProtocolError("asset manifest has no assets list")
    lookup: dict[str, dict[str, object]] = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("logical_name"), str):
            raise ProtocolError("asset manifest contains an invalid record")
        logical_name = item["logical_name"]
        if logical_name in lookup:
            raise ProtocolError(f"duplicate asset record: {logical_name}")
        lookup[logical_name] = item
    return lookup


def _source_record(record: dict[str, object], expected_path: Path) -> dict[str, object]:
    required = ("source_uri", "version_or_generation", "bytes", "sha256", "local_path")
    missing = [key for key in required if record.get(key) in {None, ""}]
    if missing:
        raise ProtocolError(f"asset provenance missing fields: {missing}")
    if Path(str(record["local_path"])).resolve() != expected_path.resolve():
        raise ProtocolError(f"asset path mismatch for {record['logical_name']}")
    if not expected_path.is_file() or expected_path.stat().st_size != int(record["bytes"]):
        raise ProtocolError(f"asset size mismatch for {record['logical_name']}")
    return {
        "logical_name": record["logical_name"],
        "source_uri": record["source_uri"],
        "generation": str(record["version_or_generation"]),
        "bytes": int(record["bytes"]),
        "sha256": record["sha256"],
    }


def read_state_supported_genes(state_image: str) -> Sequence[str]:
    if "@sha256:" not in state_image:
        raise ProtocolError("STATE image must use an immutable digest")
    script = (
        "import json,torch;"
        f"x=torch.load({STATE_PERT_MAP!r},map_location='cpu',weights_only=False);"
        "print(json.dumps(sorted(map(str,x.keys()))))"
    )
    result = subprocess.run(  # noqa: S603 - fixed argv and digest-pinned image
        ["podman", "run", "--rm", "--network", "none", state_image, "python", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise ProtocolError(f"STATE support export failed with exit {result.returncode}")
    try:
        genes = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ProtocolError("STATE support export was not JSON") from error
    if not isinstance(genes, list) or not all(isinstance(item, str) for item in genes):
        raise ProtocolError("STATE support export has an invalid schema")
    return genes


def _build_split_record(
    split: str,
    asset_dir: Path,
    assets: dict[str, dict[str, object]],
    genes: list[str],
    state_supported: set[str],
) -> dict[str, object]:
    h5_logical, counts_logical, h5_name, counts_name = SPLIT_FILES[split]
    h5_path = asset_dir / split / h5_name
    counts_path = asset_dir / split / counts_name
    h5_metadata = _read_h5ad_public_metadata(h5_path)
    rows = _read_count_contract(counts_path)
    observed = h5_metadata["target_cell_counts"]
    assert isinstance(observed, dict)
    if CONTROL_LABEL not in observed:
        raise ProtocolError(f"control label missing from {split}")
    targets = [str(row["target_gene"]) for row in rows]
    if CONTROL_LABEL in targets:
        raise ProtocolError(f"count manifest unexpectedly includes control in {split}")
    expected_counts = {str(row["target_gene"]): row["required_prediction_cells"] for row in rows}
    observed_targets = {key: value for key, value in observed.items() if key != CONTROL_LABEL}
    if expected_counts != observed_targets:
        raise ProtocolError(f"count manifest disagrees with H5AD obs metadata for {split}")
    if h5_metadata["gene_identifiers"] != genes:
        raise ProtocolError(f"gene order mismatch for {split}")
    target_records = [
        {
            **row,
            "state_supported": target in state_supported,
            "strict_model_unseen": None,
        }
        for target, row in zip(targets, rows, strict=True)
    ]
    return {
        "name": split,
        "sources": {
            "h5ad": _source_record(assets[h5_logical], h5_path),
            "count_manifest": _source_record(assets[counts_logical], counts_path),
        },
        "target_count": len(targets),
        "targets": target_records,
        "control": {"label": CONTROL_LABEL, "required_prediction_cells": observed[CONTROL_LABEL]},
        "required_prediction_cells_total": sum(expected_counts.values()) + observed[CONTROL_LABEL],
        "h5ad_public_metadata": {
            "n_obs": h5_metadata["n_obs"],
            "n_vars": h5_metadata["n_vars"],
            "accessed_hdf5_paths": h5_metadata["accessed_hdf5_paths"],
        },
        "state_supported_target_count": sum(target in state_supported for target in targets),
    }


def freeze_protocol(
    config: ProtocolConfig,
    *,
    state_support_reader: StateSupportReader = read_state_supported_genes,
) -> int:
    """Materialize the deterministic split and leakage contracts, or fail closed."""

    blockers: list[str] = []
    try:
        assets = _asset_lookup(config.run_dir)
        genes = _read_gene_contract(config.asset_dir / "gene_names.csv")
        gene_source = _source_record(assets["gene_names"], config.asset_dir / "gene_names.csv")
        supported_list = list(state_support_reader(config.state_image))
        if len(supported_list) != len(set(supported_list)) or CONTROL_LABEL not in supported_list:
            raise ProtocolError("STATE support map is duplicate or lacks non-targeting")
        supported_list.sort()
        state_supported = set(supported_list)
        splits = {
            name: _build_split_record(name, config.asset_dir, assets, genes, state_supported)
            for name in SPLIT_FILES
        }
        target_sets = {
            name: {str(item["target_gene"]) for item in record["targets"]}
            for name, record in splits.items()
        }
        overlaps = {
            "train_validation": sorted(target_sets["train"] & target_sets["validation"]),
            "train_test": sorted(target_sets["train"] & target_sets["test"]),
            "validation_test": sorted(target_sets["validation"] & target_sets["test"]),
        }
        if any(overlaps.values()):
            raise ProtocolError(f"unexpected target overlap: {overlaps}")
        support_payload = {
            "schema_version": 1,
            "state_image": config.state_image,
            "source_path": STATE_PERT_MAP,
            "supported_perturbation_count": len(supported_list),
            "supported_perturbations": supported_list,
        }
        support_digest = _canonical_digest(support_payload)
        split_manifest = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "control_label": CONTROL_LABEL,
            "gene_axis": {
                "source": gene_source,
                "count": len(genes),
                "ordered_identifiers": genes,
                "ordered_identifiers_sha256": _canonical_digest(genes),
            },
            "splits": splits,
            "partition_overlaps": overlaps,
            "state_support": {
                "state_image": config.state_image,
                "source_path": STATE_PERT_MAP,
                "supported_perturbation_count": len(supported_list),
                "manifest_sha256": support_digest,
            },
            "state_training_membership": {
                "status": "unresolved",
                "strict_model_unseen_values": None,
                "reason": (
                    "The frozen checkpoint has a support map but no recovered "
                    "training-membership manifest."
                ),
            },
            "prediction_contract": {
                "target_cell_counts_source": "official pert_counts CSV for each split",
                "control_cell_count_source": "public obs/target_gene metadata",
                "gene_order_source": "official headerless gene_names.csv",
                "control_required_by_cell_eval": True,
                "cell_eval_commit": CELL_EVAL_COMMIT,
                "cell_eval_max_cells": 200_000,
            },
        }
        if any(
            int(splits[name]["required_prediction_cells_total"]) > 200_000
            for name in ("validation", "test")
        ):
            raise ProtocolError("official prediction cell total exceeds pinned cell-eval limit")
        protocol_dir = config.run_dir / "protocol"
        _write_json_atomic(protocol_dir / "state_supported_perturbations.json", support_payload)
        _write_json_atomic(protocol_dir / "split_manifest.json", split_manifest)
        leakage_audit = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "phase": "freeze_protocol",
            "status": "passed",
            "protected_response_policy": "validation/test response values are evaluator-only",
            "allowed_hdf5_paths": list(ALLOWED_HDF5_PATHS),
            "prohibited_hdf5_paths": list(PROHIBITED_HDF5_PATHS),
            "response_values_accessed": False,
            "reader_module": str(Path(__file__).resolve()),
            "reader_module_sha256": _sha256(Path(__file__)),
            "split_manifest_sha256": _sha256(protocol_dir / "split_manifest.json"),
        }
        _write_json_atomic(protocol_dir / "leakage_audit.json", leakage_audit)
    except (KeyError, OSError, ProtocolError, ValueError, subprocess.SubprocessError) as error:
        blockers.append(f"{type(error).__name__}:{error}")
        _write_json_atomic(
            config.run_dir / "protocol/protocol_freeze_audit.json",
            {
                "schema_version": 1,
                "experiment_id": EXPERIMENT_ID,
                "status": "engineering_blocked",
                "blockers": blockers,
            },
        )
        return 2
    _write_json_atomic(
        config.run_dir / "protocol/protocol_freeze_audit.json",
        {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "status": "passed",
            "blockers": [],
            "split_manifest_sha256": _sha256(config.run_dir / "protocol/split_manifest.json"),
        },
    )
    return 0
