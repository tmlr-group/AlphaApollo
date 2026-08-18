"""Runnable Bio gene-discovery and UI integration tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.data_preprocess.bio import PHENOTYPE, PreparedGeneDiscovery
from alphaapollo.reasoning.runtime.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from examples.bio.gene_discovery import (
    _pi_network_environment,
    _run_prepared_demo,
    create_state_only_executor,
)
from examples.bio.ui.app import render
from examples.bio.ui.run_view import build_view, find_runs

REPO = Path(__file__).resolve().parents[3]


class _HitFirstEvaluator:
    def __call__(self, request: dict) -> dict:
        aggregates = {}
        for name, rows in request["submissions"].items():
            ranked = sorted(rows, key=lambda row: row["hit_score"], reverse=True)
            score = 1.0 if ranked[0]["pert"] == "G2" else 0.0
            aggregates[name] = {"recall_at_budget": score, "recall_at_fdr": score}
        return {"schema_version": 1, "aggregates": aggregates}


def _prepared(tmp_path: Path) -> PreparedGeneDiscovery:
    state_output = tmp_path / "state.h5ad"
    state_output.write_bytes(b"real-state-output-placeholder")
    return PreparedGeneDiscovery(
        candidates=("G1", "G2", "G3"),
        effects={"G1": 0.1, "G2": 0.9, "G3": -0.2},
        labels={"G1": False, "G2": True, "G3": False},
        checkpoint_sha256="a" * 64,
        train_count=20,
        calibration_r2=0.7,
        state_output=state_output,
    )


def test_state_factory_exposes_only_state_and_exact_frozen_candidates(tmp_path: Path) -> None:
    basal = {
        "kind": "basal_control",
        "dataset": "test",
        "control": "non-targeting",
        "response_cells_included": False,
    }
    prepared = _prepared(tmp_path)
    executor = create_state_only_executor(
        {
            "candidates": ["G1", "G2"],
            "effects": {"G1": 0.1, "G2": 0.9},
            "artifact_store": str(tmp_path / "artifacts"),
            "state_output": str(prepared.state_output),
            "basal_payload": basal,
            "state_revision": "checkpoint",
        }
    )

    assert executor.allowed_tool_ids == frozenset({"state_predict"})
    assert [spec.tool_id for spec in executor.catalog.list_specs()] == ["state_predict"]
    assert hashlib.sha256(
        json.dumps(basal, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    response = executor.execute(
        ToolRequest(
            call_id="state-call",
            tool_id="state_predict",
            arguments={
                "basal_artifact_id": hashlib.sha256(
                    json.dumps(basal, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                "candidate_ids": ["G1", "G2"],
            },
            source="test",
        ),
        ExecutionContext(session_id="state-bridge-test"),
    )
    body = json.loads(response.stdout)
    assert response.exit_code == 0
    assert body["result"]["response_manifest_artifact_id"] == body["artifact"]["id"]
    matrix_id = body["result"]["predicted_cells_artifact_id"]
    assert executor.resolve_response_matrix(body["artifact"]["id"]).id == matrix_id
    assert str(prepared.state_output) not in response.stdout


def test_gene_discovery_cli_imports_the_current_worktree() -> None:
    completed = subprocess.run(
        [sys.executable, "examples/bio/run_gene_discovery.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--state-model-dir" in completed.stdout


def test_pi_environment_makes_the_current_worktree_importable() -> None:
    roots = _pi_network_environment()["PYTHONPATH"].split(":")

    assert str(REPO) in roots


def test_five_round_demo_accumulates_state_evidence_and_renders_ui(tmp_path: Path) -> None:
    answer = json.dumps(
        {"ranking": ["G2", "G1", "G3"], "rationale": "STATE gives G2 the largest effect."}
    )
    sessions: list[FakeExternalSession] = []

    def session_factory() -> FakeExternalSession:
        session = FakeExternalSession(
            answer=answer,
            reasoning="Inspect STATE, then update the complete ranking.",
            tool_id="state_predict",
            tool_arguments={
                "basal_artifact_id": "basal-id",
                "candidate_ids": ["G1", "G2", "G3"],
            },
            tool_result=json.dumps(
                {
                    "artifact": {"id": "state-evidence"},
                    "result": {"effects": {"G1": 0.1, "G2": 0.9, "G3": -0.2}},
                }
            ),
        )
        sessions.append(session)
        return session

    runtime = ExternalAgentRuntime(
        session_factory,
        agent="codex_via_pi",
        model="gpt-5.4",
        workspace_root=tmp_path / "workspaces",
    )
    run_dir = tmp_path / "runs" / "gene-demo"
    try:
        payload = _run_prepared_demo(
            _prepared(tmp_path),
            run_dir=run_dir,
            runtime=runtime,
            evaluator=_HitFirstEvaluator(),
            basal_id="basal-id",
            rounds=5,
            model="gpt-5.4",
        )
    finally:
        runtime.close()

    assert len(payload["rounds"]) == 6
    assert [one["status"] for one in payload["rounds"]] == [
        "accepted",
        "accepted",
        "rejected",
        "rejected",
        "rejected",
        "rejected",
    ]
    assert payload["runtime"]["allowed_tools"] == ["state_predict"]
    assert payload["rounds"][-1]["cumulative"] == {
        "state_calls": 5,
        "unique_candidates_inspected": 3,
        "artifacts": 1,
    }
    assert payload["rounds"][1]["tool_evidence"][0]["top_effects"][0]["gene"] == "G2"
    assert all(session.closed for session in sessions)

    assert find_runs(tmp_path / "runs") == [run_dir]
    view = build_view(run_dir)
    assert view["kind"] == "state_gene_discovery_demo"
    page = render(tmp_path / "runs")
    assert "Scientific agent workflow" in page
    assert "Evidence → proposal → verification" in page
    assert "VIRTUAL CELL" in page
    assert "SINGLE-CELL RESPONSE" in page
    assert "Animated DNA helix" in page
    assert "Revision graph" in page
    assert "ACCEPTED HEAD" in page
    assert "rollback to head" in page
    assert page.count("class=round-canvas") == 6
    assert "codex-via-pi" in page
    assert "state_predict" in page
    assert PHENOTYPE in page


def test_demo_fails_loudly_when_every_external_proposal_fails(tmp_path: Path) -> None:
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(answer="", termination_reason="external_error"),
        agent="codex_via_pi",
        model="broken-model",
        workspace_root=tmp_path / "workspaces",
    )
    run_dir = tmp_path / "runs" / "failed-demo"
    try:
        with pytest.raises(RuntimeError, match="all ranking proposals failed"):
            _run_prepared_demo(
                _prepared(tmp_path),
                run_dir=run_dir,
                runtime=runtime,
                evaluator=_HitFirstEvaluator(),
                basal_id="basal-id",
                rounds=5,
                model="broken-model",
            )
    finally:
        runtime.close()

    payload = json.loads((run_dir / "demo_run.json").read_text())
    assert payload["runtime"]["locked"] is False
    assert all(round_["metrics"] == {} for round_ in payload["rounds"][1:])
