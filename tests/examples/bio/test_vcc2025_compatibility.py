from __future__ import annotations

import json
from pathlib import Path

from examples.bio.vcc2025_compatibility import (
    CompatibilityConfig,
    ProbeResult,
    check_state_compatibility,
    compare_gene_axes,
)


def test_compare_gene_axes_reports_first_mismatch() -> None:
    result = compare_gene_axes(["A", "B", "C"], ["A", "X"])

    assert result["identical"] is False
    assert result["first_mismatch_index"] == 1
    assert result["first_expected_gene"] == "B"
    assert result["first_actual_gene"] == "X"


def test_state_compatibility_fails_closed_on_output_axis(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "split_manifest.json").write_text(
        json.dumps({"gene_axis": {"ordered_identifiers": ["A", "B", "C"]}}),
        encoding="utf-8",
    )

    def runner(argv: object) -> ProbeResult:
        assert "/models/state-model" in argv[-1]
        assert "/models/fewshot" not in argv[-1]
        payload = {
            "input_dim": 2,
            "gene_dim": 3,
            "hvg_dim": 2,
            "output_dim": 2,
            "gene_names": ["A", "B"],
            "var_dims_sha256": "0" * 64,
        }
        return ProbeResult(tuple(argv), 0, json.dumps(payload), "")

    exit_code = check_state_compatibility(
        CompatibilityConfig(tmp_path, "local/state@sha256:" + "1" * 64),
        runner=runner,
    )

    audit = json.loads((tmp_path / "compatibility/state_output_axis_audit.json").read_text())
    assert exit_code == 2
    assert audit["status"] == "engineering_blocked"
    assert audit["protected_response_values_accessed"] is False
    assert audit["blockers"] == ["state_output_gene_axis_not_identical_to_vcc"]
