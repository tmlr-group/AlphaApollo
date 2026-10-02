from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from examples.bio.vcc2025_protocol import ProtocolConfig, freeze_protocol

h5py = pytest.importorskip("h5py", reason="needs the optional bio extra")


def _write_h5ad_metadata(path: Path, target: str, genes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    string = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        categories = handle.create_group("obs/target_gene")
        categories.create_dataset(
            "categories", data=np.array([target, "non-targeting"], dtype=object), dtype=string
        )
        categories.create_dataset("codes", data=np.array([0, 0, 1, 1, 1], dtype=np.int8))
        handle.create_dataset("var/_index", data=np.array(genes, dtype=object), dtype=string)
        # Deliberately omit X: protocol freezing must never require response values.


def _write_count_manifest(path: Path, target: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target_gene", "n_cells", "median_umi_per_cell"])
        writer.writerow([target, 2, 10.0])


def _protocol_fixture(tmp_path: Path, *, test_target: str = "TEST") -> ProtocolConfig:
    run_dir = tmp_path / "run"
    asset_dir = tmp_path / "assets"
    genes = [f"G{index:05d}" for index in range(18_080)]
    (asset_dir / "gene_names.csv").parent.mkdir(parents=True)
    (asset_dir / "gene_names.csv").write_text("\n".join(genes) + "\n", encoding="utf-8")
    names = {
        "train": ("TRAIN", "adata_Training.h5ad", "pert_counts_Training.csv"),
        "validation": ("VALID", "adata_Validation.h5ad", "pert_counts_Validation.csv"),
        "test": (test_target, "adata_Test.h5ad", "pert_counts_Test.csv"),
    }
    records: list[dict[str, object]] = []
    for split, (target, h5_name, counts_name) in names.items():
        h5_path = asset_dir / split / h5_name
        counts_path = asset_dir / split / counts_name
        _write_h5ad_metadata(h5_path, target, genes)
        _write_count_manifest(counts_path, target)
        records.extend(
            [
                {
                    "logical_name": f"{split}_h5ad",
                    "source_uri": f"gs://bucket/{split}.h5ad",
                    "version_or_generation": "1",
                    "bytes": h5_path.stat().st_size,
                    "sha256": "a" * 64,
                    "local_path": str(h5_path.resolve()),
                },
                {
                    "logical_name": f"{split}_counts",
                    "source_uri": f"gs://bucket/{split}.csv",
                    "version_or_generation": "1",
                    "bytes": counts_path.stat().st_size,
                    "sha256": "b" * 64,
                    "local_path": str(counts_path.resolve()),
                },
            ]
        )
    gene_path = asset_dir / "gene_names.csv"
    records.append(
        {
            "logical_name": "gene_names",
            "source_uri": "gs://bucket/gene_names.csv",
            "version_or_generation": "1",
            "bytes": gene_path.stat().st_size,
            "sha256": "c" * 64,
            "local_path": str(gene_path.resolve()),
        }
    )
    (run_dir / "assets").mkdir(parents=True)
    (run_dir / "assets/asset_manifest.json").write_text(
        json.dumps({"assets": records}), encoding="utf-8"
    )
    return ProtocolConfig(run_dir, asset_dir, "localhost/state@sha256:" + "d" * 64)


def test_freeze_protocol_uses_metadata_only_and_writes_complete_contract(tmp_path: Path) -> None:
    config = _protocol_fixture(tmp_path)

    exit_code = freeze_protocol(
        config,
        state_support_reader=lambda _image: ["TRAIN", "VALID", "TEST", "non-targeting"],
    )

    manifest = json.loads(
        (config.run_dir / "protocol/split_manifest.json").read_text(encoding="utf-8")
    )
    leakage = json.loads(
        (config.run_dir / "protocol/leakage_audit.json").read_text(encoding="utf-8")
    )
    assert exit_code == 0
    assert manifest["partition_overlaps"] == {
        "train_test": [],
        "train_validation": [],
        "validation_test": [],
    }
    assert manifest["splits"]["test"]["targets"][0]["strict_model_unseen"] is None
    assert manifest["splits"]["validation"]["targets"][0]["state_supported"] is True
    assert manifest["splits"]["train"]["required_prediction_cells_total"] == 5
    assert leakage["response_values_accessed"] is False
    assert "X" in leakage["prohibited_hdf5_paths"]
    assert all("X" not in item for item in leakage["allowed_hdf5_paths"])


def test_freeze_protocol_fails_closed_on_split_overlap(tmp_path: Path) -> None:
    config = _protocol_fixture(tmp_path, test_target="VALID")

    exit_code = freeze_protocol(
        config,
        state_support_reader=lambda _image: ["TRAIN", "VALID", "non-targeting"],
    )

    audit = json.loads(
        (config.run_dir / "protocol/protocol_freeze_audit.json").read_text(encoding="utf-8")
    )
    assert exit_code == 2
    assert audit["status"] == "engineering_blocked"
    assert "unexpected target overlap" in audit["blockers"][0]
    assert not (config.run_dir / "protocol/split_manifest.json").exists()
