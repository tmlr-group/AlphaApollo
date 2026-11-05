from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.bio.vcc2025_finalize import (
    FinalizeError,
    _record_blocked_ledger,
    compare_reproduction,
    finalize_engineering_blocked,
)


def test_blocked_ledger_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    record = {"event": "blocked_before_lock", "method_manifest_sha256": "a" * 64}

    _record_blocked_ledger(path, record)
    _record_blocked_ledger(path, record)

    assert len(path.read_text().splitlines()) == 1


def test_blocked_ledger_refuses_post_test_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"event": "test_evaluated"}) + "\n")

    with pytest.raises(FinalizeError, match="after method lock or test evaluation"):
        _record_blocked_ledger(
            path,
            {"event": "blocked_before_lock", "method_manifest_sha256": "a" * 64},
        )


def test_finalize_blocked_generates_missing_not_estimated_results(tmp_path: Path) -> None:
    for directory in ("assets", "protocol", "methods", "compatibility"):
        (tmp_path / directory).mkdir()
    for relative in (
        "assets/asset_manifest.json",
        "protocol/leakage_audit.json",
        "protocol/official_metric_mapping.json",
    ):
        (tmp_path / relative).write_text("{}\n", encoding="utf-8")
    (tmp_path / "environment.lock").write_text(
        json.dumps(
            {
                "state": {"image_reference": "image", "checkpoint_sha256": "checkpoint"},
                "cell_eval": {
                    "planned_version": "0.8.2",
                    "planned_git_commit": "commit",
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "evidence_acquisition_audit.json").write_text(
        json.dumps(
            {
                "started_at": "2026-08-28T00:00:00+00:00",
                "completed_at": "2026-08-28T00:01:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "commands.jsonl").write_text(
        json.dumps(
            {
                "phase": "preflight",
                "started_at": "2026-08-28T00:00:00+00:00",
                "completed_at": "2026-08-28T00:00:01+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "protocol/split_manifest.json").write_text(
        json.dumps(
            {
                "splits": {
                    "validation": {"target_count": 2},
                    "test": {"target_count": 3},
                }
            }
        )
    )
    (tmp_path / "methods/mapping_manifest.json").write_text(
        json.dumps(
            {
                "protected_response_access": False,
                "coverage": {
                    "validation": {"targets_with_top5": 2},
                    "test": {"targets_with_top5": 3},
                },
                "protocol": {
                    "k_values": [1, 3, 5],
                    "tau_values": [0.1, 0.5, 1.0],
                    "go_bundle_release": "2026-08-05",
                    "go_ontology_release": "2026-07-26",
                    "string_release": "12.0",
                },
                "analog_map_sha256": "a" * 64,
            }
        )
    )
    (tmp_path / "compatibility/state_output_axis_audit.json").write_text(
        json.dumps(
            {
                "status": "engineering_blocked",
                "blockers": ["state_output_gene_axis_not_identical_to_vcc"],
                "protected_response_values_accessed": False,
                "state_image": "local/state@sha256:" + "b" * 64,
                "model_axis": {"output_dim": 2},
                "official_axis": {"count": 3},
                "comparison": {
                    "actual_count": 2,
                    "expected_count": 3,
                    "first_mismatch_index": 0,
                    "first_actual_gene": "A",
                    "first_expected_gene": "B",
                    "actual_ordered_identifiers_sha256": "c" * 64,
                    "expected_ordered_identifiers_sha256": "d" * 64,
                },
            }
        )
    )

    assert finalize_engineering_blocked(tmp_path) == 2
    first_digest = (tmp_path / "methods/frozen_method_manifest.sha256").read_text()
    assert finalize_engineering_blocked(tmp_path) == 2

    comparison = json.loads((tmp_path / "evaluation/comparison.json").read_text())
    assert comparison["metrics"] == {"PDS": None, "DES": None, "MAE": None}
    assert comparison["test_evaluation_count"] == 0
    assert (tmp_path / "methods/frozen_method_manifest.sha256").read_text() == first_digest
    assert len((tmp_path / "evaluation/test_once_ledger.jsonl").read_text().splitlines()) == 1


def test_reproduction_comparison_is_byte_exact(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    reproduction = tmp_path / "reproduction"
    relative_paths = (
        "protocol/split_manifest.json",
        "methods/analog_map.jsonl",
        "methods/random_analog_sets.jsonl",
        "methods/identifier_mapping.jsonl",
        "methods/mapping_manifest.json",
        "methods/frozen_method_manifest.json",
        "methods/frozen_method_manifest.sha256",
        "evaluation/comparison.json",
    )
    for relative in relative_paths:
        for run_dir in (primary, reproduction):
            path = run_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative + "\n", encoding="utf-8")

    assert compare_reproduction(primary, reproduction) == 0
    result = json.loads((primary / "evaluation/reproducibility.json").read_text())
    assert result["status"] == "passed"
    assert result["classification_unchanged"] is True
    assert len(result["artifacts"]) == 8
