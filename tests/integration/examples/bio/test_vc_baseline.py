"""Runnable VC-only baseline integration tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs, PreparedGeneDiscovery
from examples.bio import vc_baseline
from examples.bio.vc_baseline import write_vc_baseline_result

REPO = Path(__file__).resolve().parents[4]


class _CaptureEvaluator:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def __call__(self, request: dict[str, object]) -> dict[str, object]:
        self.requests.append(request)
        return {
            "schema_version": 1,
            "aggregates": {"validation": {"recall_at_budget": 0.5, "recall_at_fdr": 0.75}},
        }


def _prepared(
    tmp_path: Path,
    *,
    alpha: float | None = 1.0,
    dataset_id: str = "replogle_k562_essential_full",
) -> PreparedGeneDiscovery:
    state_output = tmp_path / "state.h5ad"
    state_output.write_bytes(b"captured-vc-output")
    return PreparedGeneDiscovery(
        candidates=("G1", "G2", "G3"),
        effects={"G1": 0.1, "G2": 0.9, "G3": -1.2},
        labels={"G1": False, "G2": True, "G3": False},
        checkpoint_sha256="a" * 64,
        state_image_reference="localhost/alphaapollo-bio-vc:v1",
        state_image_digest=f"sha256:{'b' * 64}",
        state_output_sha256=hashlib.sha256(state_output.read_bytes()).hexdigest(),
        train_count=20,
        calibration_r2=0.7,
        state_output=state_output,
        calibration_alpha=alpha,
        dataset_id=dataset_id,
    )


def test_vc_baseline_writes_one_agent_free_complete_evaluation(tmp_path: Path) -> None:
    evaluator = _CaptureEvaluator()
    run_dir = tmp_path / "vc-baseline"

    payload = write_vc_baseline_result(
        _prepared(tmp_path, dataset_id="nadig_jurkat_essential_full"),
        evaluator=evaluator,
        run_dir=run_dir,
    )

    assert payload["kind"] == "state_gene_discovery_vc_baseline"
    assert payload["method"] == {
        "name": "VC-Ridge",
        "revision": "apollo-bio-vc-ridge-v1",
        "uses_agent": False,
        "uses_evolution": False,
        "allowed_tools": [],
        "score_semantics": "VC-predicted mean_diff; larger ranks first",
        "tie_break": "candidate_id ascending",
    }
    assert payload["provenance"]["validation_labels_visible_to_scorer"] is False
    assert payload["provenance"]["state_image_digest"] == f"sha256:{'b' * 64}"
    assert payload["provenance"]["state_output_sha256"]
    assert payload["task"]["dataset"] == "nadig_jurkat_essential_full"
    assert [row["candidate_id"] for row in payload["ranking"]] == ["G2", "G1", "G3"]
    assert payload["metrics"] == {"recall_at_budget": 0.5, "recall_at_fdr": 0.75}
    assert len(evaluator.requests) == 1
    submitted = evaluator.requests[0]["submissions"]["validation"]
    assert [row["pert"] for row in sorted(submitted, key=lambda row: -row["hit_score"])] == [
        "G2",
        "G1",
        "G3",
    ]
    stored = json.loads((run_dir / "vc_baseline_run.json").read_text())
    assert stored["run_id"] == payload["run_id"]


def test_run_vc_baseline_composes_state_once_without_an_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = GeneDiscoveryInputs(
        state_model_dir=tmp_path / "model",
        perturbhd_parquet=tmp_path / "perturbhd.parquet",
        run_dir=tmp_path / "run",
    )
    state_output = tmp_path / "prepared" / "state.h5ad"
    state_output.parent.mkdir()
    state_output.write_bytes(b"legacy-output-without-receipt")
    prepared_inputs = SimpleNamespace(
        state_output=state_output,
        checkpoint=tmp_path / "checkpoint",
        basal_path=tmp_path / "basal.h5ad",
        candidate_tsv=tmp_path / "candidates.tsv",
    )
    calls: list[str] = []

    def fake_state_inference(**_: object) -> Path:
        calls.append("state")
        state_output.parent.mkdir(exist_ok=True)
        state_output.write_bytes(b"captured-vc-output")
        return state_output

    prepared = _prepared(tmp_path)
    monkeypatch.setattr(
        vc_baseline,
        "prepare_gene_discovery_inputs",
        lambda _, **__: prepared_inputs,
    )
    monkeypatch.setattr(vc_baseline, "run_state_inference", fake_state_inference)
    monkeypatch.setattr(vc_baseline, "load_gene_discovery_evidence", lambda _: prepared)
    monkeypatch.setattr(vc_baseline, "build_evaluator_image", lambda _: _CaptureEvaluator())

    result = vc_baseline.run_vc_baseline(paths)

    assert calls == ["state"]
    assert result == paths.run_dir / "vc_baseline_run.json"
    assert result.is_file()


def test_vc_baseline_refuses_missing_calibration_provenance_before_evaluation(
    tmp_path: Path,
) -> None:
    evaluator = _CaptureEvaluator()

    with pytest.raises(ValueError, match="fitted Ridge alpha"):
        write_vc_baseline_result(
            _prepared(tmp_path, alpha=None), evaluator=evaluator, run_dir=tmp_path / "run"
        )

    assert evaluator.requests == []


def test_vc_baseline_cli_imports_the_current_worktree() -> None:
    completed = subprocess.run(
        [sys.executable, "examples/bio/run_vc_baseline.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--state-model-dir" in completed.stdout
