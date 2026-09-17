"""Command exit codes distinguish missing ensemble selections from scored failure."""

import json

import pytest

from alphaapollo.workflows import run as workflow_run
from tests.workflows.test_robotics_workflow import _prepared_workflow_config


@pytest.mark.parametrize(
    ("status", "selected_successes", "abstentions", "expected_exit"),
    [
        ("NO_SELECTION", None, [{"reason": "no_eligible_candidates"}], 1),
        ("PARTIAL_SELECTION", 1, [{"reason": "no_eligible_candidates"}], 1),
        ("COMPLETE", 0, [], 0),
    ],
)
def test_cli_reports_missing_selections_without_discarding_valid_replica_outcomes(
    tmp_path, monkeypatch, capsys, status, selected_successes, abstentions, expected_exit
):
    raw, _ = _prepared_workflow_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": "majority_vote"}
    source = tmp_path / "run.json"
    source.write_text(json.dumps(raw), encoding="utf-8")
    report = {
        "type": "robotics_ensemble",
        "ensemble_schema_version": 2,
        "status": status,
        "selected_successes": selected_successes,
        "selected_success_rate": None if abstentions else 0.0,
        "abstentions": abstentions,
    }
    calls = []

    def evaluate(config, **kwargs):
        assert config.execution.mode == "robotics_evaluation"
        assert config.workflow.ensemble.replicas == 2
        calls.append(config)
        return report

    monkeypatch.setattr(workflow_run, "run_robotics_evaluation", evaluate)

    assert workflow_run.main(["--config", str(source), "--quiet"]) == expected_exit
    assert len(calls) == 1
    stderr = capsys.readouterr().err
    if abstentions:
        assert "1 scheduled Episode(s) have no eligible candidates" in stderr
        assert "valid replica results are preserved" in stderr
        assert "see abstentions in the ensemble report" in stderr
        assert "workflow failed" not in stderr
        assert "every Episode was invalid" not in stderr
    else:
        assert stderr == ""
