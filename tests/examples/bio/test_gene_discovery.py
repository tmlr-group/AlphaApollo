"""Runnable Bio gene-discovery and UI integration tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.data_preprocess.bio import (
    PHENOTYPE,
    PreparedGeneDiscovery,
    PreparedGeneDiscoveryInputs,
)
from alphaapollo.reasoning.runtime.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from demo.adapters.bio import build_view, find_runs
from demo.adapters.math_view import build_math_view
from demo.adapters.vla_view import build_vla_view, resolve_vla_video
from demo.ui import components
from demo.ui.app import _parse_byte_range, render
from examples.bio._gene_discovery.report import _response_matrix_view, _state_response_artifacts
from examples.bio._gene_discovery.run import (
    _load_precomputed_state_evidence,
    _memory_task_id,
    _pi_network_environment,
    _run_prepared_demo,
    build_evaluator_image,
    create_state_only_executor,
    write_state_bridge_config,
)

REPO = Path(__file__).resolve().parents[3]


class _HitFirstEvaluator:
    def __call__(self, request: dict) -> dict:
        aggregates = {}
        for name, rows in request["submissions"].items():
            ranked = sorted(rows, key=lambda row: row["hit_score"], reverse=True)
            score = 1.0 if ranked[0]["pert"] == "G2" else 0.0
            aggregates[name] = {"recall_at_budget": score, "recall_at_fdr": score}
        return {"schema_version": 1, "aggregates": aggregates}


def test_state_artifact_discovery_ignores_binary_response_matrix(tmp_path: Path) -> None:
    from alphaapollo.common.execution import ArtifactStore

    store = ArtifactStore(tmp_path / "tool-artifacts")
    store.put(b"\x89HDF\r\n\x1a\n", type_="application/x-hdf5", created_by="test")
    response = store.put(
        json.dumps({"kind": "state_response", "data": {"effects": {"G1": 0.5}}}).encode(),
        type_="application/json",
        created_by="test",
    )
    assert _state_response_artifacts(tmp_path) == [{"id": response.id, "effects": {"G1": 0.5}}]
    path = store.root / response.id[:2] / response.id
    path.write_text(json.dumps({"kind": "state_response", "data": {"effects": {"G1": 99.0}}}))
    with pytest.raises(ValueError, match="hash mismatch"):
        _state_response_artifacts(tmp_path)


def test_response_matrix_view_projects_real_cell_deltas(tmp_path: Path) -> None:
    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    matrix_path = tmp_path / "predicted.h5ad"
    matrix = ad.AnnData(
        X=np.asarray(
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [3.0, 1.0, 2.0],
                [2.0, 1.0, 3.0],
            ]
        ),
        obs={"gene": ["non-targeting", "non-targeting", "G1", "G1"]},
    )
    matrix.write_h5ad(matrix_path)

    view = _response_matrix_view(matrix_path, displayed_cells=2, displayed_features=2)

    assert view["available"] is True
    assert view["transform"] == "predicted_cell_minus_control_mean"
    assert view["profiles"]["G1"]["feature_ids"] == ["0", "2"]
    assert view["profiles"]["G1"]["values"] == [[2.0, 1.0], [1.0, 2.0]]


def _prepared(
    tmp_path: Path,
    *,
    dataset_id: str = "replogle_k562_essential_full",
) -> PreparedGeneDiscovery:
    state_output = tmp_path / "state.h5ad"
    state_output.write_bytes(b"real-state-output-placeholder")
    return PreparedGeneDiscovery(
        candidates=("G1", "G2", "G3"),
        effects={"G1": 0.1, "G2": 0.9, "G3": -0.2},
        labels={"G1": False, "G2": True, "G3": False},
        checkpoint_sha256="a" * 64,
        state_image_reference="localhost/alphaapollo-bio-vc:v1",
        state_image_digest=f"sha256:{'b' * 64}",
        state_output_sha256=hashlib.sha256(state_output.read_bytes()).hexdigest(),
        train_count=20,
        calibration_r2=0.7,
        state_output=state_output,
        dataset_id=dataset_id,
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
            "state_image_reference": "localhost/alphaapollo-bio-vc:v1",
            "state_image_digest": f"sha256:{'b' * 64}",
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


def test_state_bridge_config_preserves_dataset_identity(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path, dataset_id="nadig_hepg2_essential_full")

    path, _ = write_state_bridge_config(prepared, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["basal_payload"]["dataset"] == "nadig_hepg2_essential_full"


def test_memory_task_identity_includes_dataset() -> None:
    k562 = _memory_task_id("gene", "replogle_k562_essential_full", ("G1", "G2"), PHENOTYPE)
    rpe1 = _memory_task_id("gene", "replogle_rpe1_essential_full", ("G1", "G2"), PHENOTYPE)

    assert k562 != rpe1


def test_evaluator_image_build_disables_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> SimpleNamespace:
        calls.append(argv)
        stdout = f"sha256:{'c' * 64}\n" if argv[1:3] == ["image", "inspect"] else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("examples.bio._gene_discovery.run.subprocess.run", run)

    build_evaluator_image(_prepared(tmp_path))

    assert calls[0][0:4] == ["podman", "build", "--network=none", "--pull=false"]


def test_gene_discovery_cli_imports_the_current_worktree() -> None:
    completed = subprocess.run(
        [sys.executable, "examples/bio/run_gene_discovery.py", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--state-model-dir" in completed.stdout


def test_precomputed_state_evidence_requires_matching_published_provenance(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    output = source / "state.h5ad"
    output.write_bytes(b"real-state-output")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    image_digest = f"sha256:{'b' * 64}"
    state_tool = source / "state-tool.json"
    state_tool.write_text(
        json.dumps(
            {
                "candidates": ["G1", "G2"],
                "effects": {"G1": 0.1, "G2": 0.2},
                "state_output": str(output),
                "state_revision": checkpoint_sha,
                "state_image_reference": "localhost/state:v1",
                "state_image_digest": image_digest,
            }
        ),
        encoding="utf-8",
    )
    (source / "demo_run.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "state_checkpoint_sha256": checkpoint_sha,
                    "state_output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "state_image_reference": "localhost/state:v1",
                    "state_image_digest": image_digest,
                    "calibration_examples": 20,
                    "calibration_r2": 0.7,
                }
            }
        ),
        encoding="utf-8",
    )
    inputs = PreparedGeneDiscoveryInputs(
        candidates=("G1", "G2"),
        labels={"G1": False, "G2": True},
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha,
        released_prediction=tmp_path / "released.h5ad",
        perturbhd_parquet=tmp_path / "benchmark.parquet",
        basal_path=tmp_path / "basal.h5ad",
        candidate_tsv=tmp_path / "candidates.tsv",
        state_output=tmp_path / "new-state.h5ad",
    )

    prepared = _load_precomputed_state_evidence(inputs, state_tool)

    from dataclasses import replace

    with pytest.raises(ValueError, match="cached scores lack TRAIN holdout"):
        _load_precomputed_state_evidence(
            replace(inputs, expression_identity={"verified": True}), state_tool
        )
    assert prepared.effects == {"G1": 0.1, "G2": 0.2}
    assert prepared.state_output_sha256 == hashlib.sha256(output.read_bytes()).hexdigest()


def test_pi_environment_makes_the_current_worktree_importable() -> None:
    roots = _pi_network_environment()["PYTHONPATH"].split(":")

    assert str(REPO) in roots


@pytest.mark.parametrize("phenotype", [PHENOTYPE, "configured-target"])
def test_five_round_demo_accumulates_state_evidence_and_renders_ui(
    tmp_path: Path, phenotype
) -> None:
    from dataclasses import replace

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
            replace(
                _prepared(tmp_path, dataset_id="replogle_rpe1_essential_full"), phenotype=phenotype
            ),
            run_dir=run_dir,
            runtime=runtime,
            evaluator=_HitFirstEvaluator(),
            rounds=5,
            model="gpt-5.4",
        )
    finally:
        runtime.close()

    assert payload["task"]["phenotype"] == phenotype
    assert len(payload["rounds"]) == 6
    assert [one["status"] for one in payload["rounds"]] == [
        "accepted",
        "rejected",
        "rejected",
        "rejected",
        "rejected",
        "rejected",
    ]
    assert payload["rounds"][0]["strategy_id"] == "vc-ridge-seed"
    assert payload["runtime"]["thinking"] == "high"
    assert payload["runtime"]["allowed_tools"] == ["state_predict"]
    assert payload["task"]["dataset"] == "replogle_rpe1_essential_full"
    assert payload["rounds"][-1]["cumulative"] == {
        "state_calls": 5,
        "unique_candidates_inspected": 3,
        "artifacts": 1,
    }
    assert payload["rounds"][1]["tool_evidence"][0]["top_effects"][0]["gene"] == "G2"
    assert payload["rounds"][1]["tool_evidence"][0]["proposal_effects"][0] == {
        "gene": "G2",
        "effect": 0.9,
    }
    assert all(session.closed for session in sessions)

    assert find_runs(tmp_path / "runs") == [run_dir]
    view = build_view(run_dir)
    assert view["kind"] == "state_gene_discovery_demo"
    page = render(tmp_path / "runs")
    assert "data-section=workflow" in page
    assert "Evidence → proposal → verification" in page
    assert "VIRTUAL CELL" in page
    assert "SINGLE-CELL RESPONSE" in page
    assert "Animated DNA helix" in page
    assert "Revision graph" in page
    assert "ACCEPTED HEAD" in page
    assert "↩ rollback" in page
    assert "LIVE VIRTUAL CELL RESPONSE" in page
    assert "LOCUS SCHEMATIC · MATRIX FROM RAW STATE OUTPUT" in page
    assert "data-bio-cell-response" in page
    assert "data-bio-effect-bar" in page
    assert "Gene perturbation → predicted pathway response" in page
    assert "LLM OUTPUT TRAJECTORY" in page
    assert "VC-Ridge seed" in page
    assert page.count("data-workbench-block=") == 3
    assert "data-run-domain=bio" in page
    assert "Recorded runs" in page
    assert "Video + execution trajectory" not in page
    assert "Proposal-by-proposal optimization" not in page
    assert "Evolution trace · evidence accumulates" not in page
    assert "codex-via-pi" in page
    assert "state_predict" in page
    assert phenotype in page

    vla_page = render(tmp_path / "runs", "view=vla")
    assert "Video + execution trajectory" in vla_page
    assert "DATA PENDING" in vla_page
    assert "Scientific discovery loop" not in vla_page
    assert "Proposal-by-proposal optimization" not in vla_page

    math_page = render(tmp_path / "runs", "view=math")
    assert "Proposal-by-proposal optimization" in math_page
    assert "REPLAY NOT ATTACHED" in math_page
    assert "Scientific discovery loop" not in math_page
    assert "Video + execution trajectory" not in math_page


def test_math_replay_projects_detailed_proposals_and_statistics(tmp_path: Path) -> None:
    replay = {
        "schema_version": 6,
        "source": "alphaapollo_feedback_loop_external_codex",
        "suite": {
            "task_id": "euclidean-steiner-scale-suite",
            "objective": "explicit_tree_length",
            "evaluation_case_count": 18,
        },
        "run": {
            "algorithm": "final optimized tree",
            "iterations": [
                {
                    "iteration": 1,
                    "agent_summary": "Proposed a deterministic terminal MST.",
                    "algorithm": "terminal MST",
                    "code_changed": True,
                    "agent_seconds": 12.5,
                    "evaluation_seconds": 2.0,
                    "valid": True,
                }
            ],
            "run_id": "math-run",
            "model": "Codex",
            "agent_invocations": 1,
            "tool_calls": 4,
            "input_tokens": 100,
            "output_tokens": 20,
        },
        "cases": [
            {
                "id": "heldout-1000",
                "terminal_count": 1000,
                "dimension": 3,
                "solutions": [
                    {
                        "iteration": 1,
                        "status": "improved",
                        "candidate": {"improvement_percent": 3.0},
                        "best": {"improvement_percent": 3.0},
                        "aggregate": {
                            "candidate_normalized_length": 0.97,
                            "best_normalized_length": 0.97,
                            "candidate_improvement_percent": 3.0,
                            "best_improvement_percent": 3.0,
                        },
                    }
                ],
            }
        ],
    }
    path = tmp_path / "run-data.js"
    path.write_text(f"window.STEINER_SCALE_RUN={json.dumps(replay)};\n")

    view = build_math_view(path)
    assert view["representative_case"] == {
        "id": "heldout-1000",
        "scale": 1000,
        "dimension": 3,
        "label": "3D · 1,000 points",
    }
    assert view["steps"][0]["summary"] == "Proposed a deterministic terminal MST."
    assert view["steps"][0]["best_improvement"] == 3.0
    html = components.math_evolution(view)
    assert "DETAILED PROPOSAL" in html
    assert "Proposed a deterministic terminal MST." in html
    assert "best improvement" in html
    assert "3.000%" in html
    assert "LIVE SOLUTION GEOMETRY" in html
    assert "data-math-curve" in html
    assert "data-math-timeline" in html
    assert "/ui-assets/math_replay.js" in html
    summary = components.math_task_summary(view) + components.math_workflow(view)
    assert "Euclidean Steiner tree construction" in summary
    assert "Propose → validate → evaluate → retain or revise" in summary
    assert "evaluation cases" in summary
    assert "data-section=task" in summary
    assert "data-section=workflow" in summary
    assert "LLM OUTPUT TRAJECTORY" in html
    sidebar = components.math_run_sidebar([view], view)
    assert "data-run-domain=math" in sidebar
    assert "Recorded optimization tasks · 1" in sidebar
    assert "Connect every point with less wire" in sidebar
    assert "gene-demo" not in sidebar
    standalone = render(tmp_path / "no-bio-runs", "view=math", math_data=path)
    assert "data-run-domain=math" in standalone
    assert "MATH · math-run" in standalone


def test_vla_bundle_projects_cases_video_trajectory_and_metrics(tmp_path: Path) -> None:
    bundle = tmp_path / "viewer"
    case_dir = bundle / "cases" / "C1"
    (case_dir / "agentic").mkdir(parents=True)
    (case_dir / "direct").mkdir()
    (case_dir / "agentic" / "episode.mp4").write_bytes(b"agentic-video")
    (case_dir / "direct" / "episode.mp4").write_bytes(b"direct-video")
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "title": "Robotics fixture",
                "default_case": "C1",
                "cases": [
                    {
                        "id": "C1",
                        "title": "Placement",
                        "task_instruction": "put the object in the bowl",
                        "case_json": "cases/C1/case.json",
                    }
                ],
            }
        )
    )
    event = {
        "id": "event-1",
        "category": "vla",
        "kind": "vla_chunk",
        "label": "VLA chunk 1",
        "text": "Executed five actions",
        "source_time_s": 0.5,
        "status": "complete",
    }
    condition = {
        "display_name": "Condition",
        "official_success": True,
        "termination_reason": "task_success",
        "environment_steps": 10,
        "vla_calls": 2,
        "tool_calls": 2,
        "wall_time_s": 1.5,
        "tool_grant": ["vla_act"],
        "video": {
            "duration_s": 2.0,
            "fps": 20,
            "path": "agentic/episode.mp4",
            "preview_segments": [{"start_s": 0, "end_s": 2, "label": "full"}],
        },
        "events": [event],
        "provenance": {"condition": "fixture"},
    }
    direct = {**condition, "display_name": "Direct", "official_success": False}
    direct["video"] = {**condition["video"], "path": "direct/episode.mp4"}
    (case_dir / "case.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_id": "C1",
                "title": "Placement",
                "task_instruction": "put the object in the bowl",
                "comparison_status": "historical_reference",
                "positive_demo_eligibility": False,
                "provenance_notice": "Historical fixture only.",
                "conditions": {"agentic": condition, "direct": direct},
            }
        )
    )

    view = build_vla_view(bundle)
    assert view["case_id"] == "C1"
    assert view["conditions"][0]["video"]["url"] == "/vla-media/C1/agentic/episode.mp4"
    assert view["conditions"][1]["event_count"] == 1
    assert resolve_vla_video(bundle, "C1", "direct") == case_dir / "direct" / "episode.mp4"
    html = components.vla_comparison(view)
    assert "put the object in the bowl" in html
    assert html.count("<video controls") == 2
    assert "Executed five actions" in html
    assert "DATA PENDING" not in html
    summary = components.vla_task_summary(view) + components.vla_workflow(view)
    assert "TASK DESCRIPTION" in summary
    assert "Observation → reasoning → action → environment feedback" in summary
    assert "20 ENV STEPS" in summary
    assert "data-section=task" in summary
    assert "data-section=workflow" in summary
    assert "data-section=results" in html
    details = components.vla_step_details(view)
    assert details.count("TRAJECTORY OUTPUT") == 2
    assert "Executed five actions" in details
    sidebar = components.vla_run_sidebar(view)
    assert "data-run-domain=vla" in sidebar
    assert "C1 · Placement" in sidebar
    assert "bio-run" not in sidebar
    assert "case=C1" in sidebar
    standalone = render(tmp_path / "no-bio-runs", "view=vla&case=C1", vla_bundle=bundle)
    assert "data-run-domain=vla" in standalone
    assert "VLA · C1" in standalone

    assert _parse_byte_range(None, 100) is None
    assert _parse_byte_range("bytes=10-19", 100) == (10, 19)
    assert _parse_byte_range("bytes=-10", 100) == (90, 99)
    assert _parse_byte_range("bytes=100-", 100) is False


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
                rounds=5,
                model="broken-model",
            )
    finally:
        runtime.close()

    payload = json.loads((run_dir / "demo_run.json").read_text())
    assert payload["runtime"]["locked"] is False
    assert all(round_["metrics"] == {} for round_ in payload["rounds"][1:])


def test_evaluator_build_failure_closes_runtime(tmp_path, monkeypatch):
    from examples.bio._gene_discovery import run

    prepared = _prepared(tmp_path)
    closed = []
    runtime = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(run, "load_state_model_binding", lambda _: object())
    monkeypatch.setattr(run, "prepare_gene_discovery_inputs", lambda *a, **k: prepared)
    monkeypatch.setattr(run, "_load_precomputed_state_evidence", lambda *a, **k: prepared)
    monkeypatch.setattr("examples.bio.agent.build_bio_external_agent_runtime", lambda **k: runtime)

    def fail(*args):
        raise RuntimeError("constructed evaluator build failure")

    monkeypatch.setattr(run, "build_evaluator_image", fail)
    paths = SimpleNamespace(state_model_binding=tmp_path / "binding", run_dir=tmp_path)
    with pytest.raises(RuntimeError, match="evaluator build failure"):
        run.run_gene_discovery(paths, precomputed_state_evidence=tmp_path / "state-tool.json")
    assert closed == [True]


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), True, -1])
def test_invalid_timeout_fails_before_preparation(timeout):
    from examples.bio.gene_discovery import run_gene_discovery

    with pytest.raises(ValueError, match="session_timeout_s"):
        run_gene_discovery(None, session_timeout_s=timeout)


@pytest.mark.parametrize("failure_at", ["seed", "revisions"])
def test_evaluation_outage_fails_run_and_report(tmp_path, failure_at):
    class FailingEvaluator:
        calls = 0

        def __call__(self, request):
            self.calls += 1
            if failure_at == "seed" or self.calls > 1:
                raise RuntimeError("constructed private evaluator outage")
            return _HitFirstEvaluator()(request)

    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer=json.dumps({"ranking": ["G2", "G1", "G3"], "rationale": "test"}),
            tool_id="state_predict",
            tool_arguments={"candidate_ids": ["G1", "G2", "G3"]},
            tool_result=json.dumps({"effects": {"G1": 0.1, "G2": 0.9, "G3": -0.2}}),
        ),
        agent="fake",
        model="test",
        workspace_root=tmp_path / "workspaces",
    )
    run_dir = tmp_path / "runs" / "outage"
    try:
        with pytest.raises(RuntimeError, match="evaluation"):
            _run_prepared_demo(
                _prepared(tmp_path),
                run_dir=run_dir,
                runtime=runtime,
                evaluator=FailingEvaluator(),
                rounds=2,
                model="test",
            )
    finally:
        runtime.close()
    payload = json.loads((run_dir / "demo_run.json").read_text())
    assert payload["status"] == "failed"
    assert payload["runtime"]["locked"] is False
    assert payload["rounds"][-1]["status"] == "failed"
    assert payload["rounds"][-1]["metrics"] == {}
    assert "private evaluator outage" not in json.dumps(payload)
    assert build_view(run_dir)["status"] == "failed"
    assert "FAILED RUN" in render(tmp_path / "runs")


@pytest.mark.parametrize("model, thinking", [("", "high"), ("test", " ")])
def test_invalid_runtime_never_prepares_or_runs_state(tmp_path, monkeypatch, model, thinking):
    from examples.bio._gene_discovery import run

    def forbidden(*args, **kwargs):
        pytest.fail("invalid runtime reached input preparation or inference")

    for name in (
        "load_state_model_binding",
        "prepare_gene_discovery_inputs",
        "run_state_inference",
    ):
        monkeypatch.setattr(run, name, forbidden)
    with pytest.raises(ValueError):
        run.run_gene_discovery(SimpleNamespace(), model=model, thinking=thinking)


@pytest.mark.parametrize(
    "refs, expected",
    [
        (["correct"], 0.5),
        ([], None),
        (["missing"], None),
        (["correct", "unrelated"], None),
    ],
)
def test_report_hydrates_only_unambiguous_artifact_identity(tmp_path, monkeypatch, refs, expected):
    from examples.bio._gene_discovery import report

    monkeypatch.setattr(
        report,
        "_state_response_artifacts",
        lambda _: [
            {"id": "unrelated", "effects": {"G1": 99.0}},
            {"id": "correct", "effects": {"G1": 0.5}},
        ],
    )
    evidence = {
        "call_id": "call",
        "queried_candidates": ["G1"],
        "artifact_refs": refs[:],
        "top_effects": [],
        "proposal_effects": [],
    }
    payload = {"rounds": [{"ranking_top10": ["G1"], "tool_evidence": [evidence]}]}
    report._hydrate_payload_evidence(payload, tmp_path)
    assert evidence["artifact_refs"] == refs
    assert evidence["top_effects"] == (
        [] if expected is None else [{"gene": "G1", "effect": expected}]
    )
    assert evidence["proposal_effects"] == evidence["top_effects"]


@pytest.mark.parametrize("option", ["fixed_tool_max_calls", "proposal_top_k"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_fixed_limits_fail_before_preparation(option, value):
    from examples.bio.gene_discovery import run_gene_discovery

    with pytest.raises(ValueError, match=option):
        run_gene_discovery(None, **{option: value})


def test_fixed_path_supports_one_round_and_configured_limits(tmp_path, monkeypatch):
    from examples.bio._gene_discovery import run

    prepared = _prepared(tmp_path)
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer='{"ranking":["G2"],"rationale":"one priority gene"}',
            tool_id="state_predict",
            tool_arguments={"candidate_ids": ["G2"]},
            tool_result='{"artifact":{"id":"state-ref"},"result":{"effects":{"G2":0.9}}}',
        ),
        agent="fake",
        model="test",
        workspace_root=tmp_path / "workspaces",
    )
    monkeypatch.setattr(run, "load_state_model_binding", lambda _: object())
    monkeypatch.setattr(run, "prepare_gene_discovery_inputs", lambda *a, **k: prepared)
    monkeypatch.setattr(run, "_load_precomputed_state_evidence", lambda *a, **k: prepared)
    monkeypatch.setattr("examples.bio.agent.build_bio_external_agent_runtime", lambda **k: runtime)
    monkeypatch.setattr(run, "build_evaluator_image", lambda *a: _HitFirstEvaluator())
    bridge_builder = run.bio_external_bridge

    def checked_bridge(**kwargs):
        assert kwargs["max_tool_calls"] == 3
        return bridge_builder(**kwargs)

    monkeypatch.setattr(run, "bio_external_bridge", checked_bridge)
    paths = SimpleNamespace(state_model_binding=tmp_path / "binding", run_dir=tmp_path)
    result = run.run_gene_discovery(
        paths,
        precomputed_state_evidence=tmp_path / "state-tool.json",
        rounds=1,
        fixed_tool_max_calls=3,
        proposal_top_k=1,
        agent="pi",
        provider="deepseek",
    )
    payload = json.loads(result.read_text())
    assert payload["runtime"]["agent"] == "pi"
    assert payload["runtime"]["provider"] == "deepseek"
    assert payload["status"] == "completed"
    assert len(payload["rounds"]) == 2
    assert payload["rounds"][-1]["ranking_top10"] == ["G2", "G1", "G3"]


def test_explicit_oversized_prefix_fails_before_evaluation(tmp_path):
    with pytest.raises(ValueError, match="proposal_top_k"):
        _run_prepared_demo(
            _prepared(tmp_path),
            run_dir=tmp_path / "run",
            runtime=None,
            evaluator=None,
            rounds=1,
            model="test",
            proposal_top_k=99,
        )
    assert not (tmp_path / "run").exists()
