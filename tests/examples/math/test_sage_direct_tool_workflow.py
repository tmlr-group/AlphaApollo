"""SageMath demo ownership: Agent generates and trusted Python scores."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import VerificationRequest
from examples.math.sage_spectral.problem import (
    SageSpectralSuite,
    baseline_state,
    score_candidate,
    write_demo_javascript,
)
from examples.math.sage_spectral.verifier import (
    CANDIDATE_FILENAME,
    EMPTY_CANDIDATE,
    INCUMBENT_FILENAME,
    SageSpectralVerifier,
    initialize_agent_workspace,
)


def _suite() -> SageSpectralSuite:
    return SageSpectralSuite(
        task_id="test-spectral",
        statement="test",
        suite_version="fixed-budget-spectral-network-v1",
        node_count=8,
        edge_budget=10,
        max_degree=4,
    )


def _strategy(limit: int) -> dict[str, Any]:
    return {
        "algorithm": "one Agent-selected SageMath search",
        "strategy": "weak_cut",
        "candidate_limit": limit,
    }


def _improving_candidate(
    suite: SageSpectralSuite,
    baseline: dict[str, Any],
    strategy: dict[str, Any],
) -> dict[str, Any]:
    original = {tuple(edge) for edge in baseline["edges"]}
    baseline_score = baseline["metrics"]["algebraic_connectivity"]
    nodes = range(suite.node_count)
    for removed in original:
        for added in itertools.combinations(nodes, 2):
            if added in original:
                continue
            edges = [list(edge) for edge in sorted((original - {removed}) | {added})]
            candidate = {
                "kind": "sage_spectral_state",
                "problem": suite.problem,
                "iteration": 1,
                "edges": edges,
                "metrics": {"untrusted": True},
                "action": {key: value for key, value in strategy.items() if key != "algorithm"},
            }
            try:
                score = score_candidate(candidate, suite)
            except ValueError:
                continue
            if score["algebraic_connectivity"] > baseline_score + 1e-10:
                return candidate
    raise AssertionError("test fixture has no improving one-edge swap")


def _request(iteration: int, *, finish: bool = False) -> VerificationRequest:
    return VerificationRequest(
        f"request-{iteration}",
        "problem",
        "Agent called sage_execute and produced candidate.json",
        metadata={"workflow_step_id": "finish" if finish else "evaluate"},
    )


def test_sage_workspace_grants_generic_tool_and_task_script(tmp_path: Path) -> None:
    suite = _suite()
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=baseline_state(suite))

    readme = (workspace / "README.md").read_text(encoding="utf-8")
    assert "sage_execute" in readme
    assert "Verifier never calls SageMath" in readme
    assert (workspace / "sage" / "alphaapollo_spectral_propose.py").is_file()
    assert json.loads((workspace / CANDIDATE_FILENAME).read_text()) == EMPTY_CANDIDATE


def test_sage_verifier_recomputes_metrics_and_retains_best(tmp_path: Path) -> None:
    suite = _suite()
    baseline = baseline_state(suite)
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=baseline)
    evidence = tmp_path / "verification.json"
    verifier = SageSpectralVerifier(
        suite,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
        baseline=baseline,
        evidence_path=evidence,
    )
    strategy = _strategy(64)
    candidate = _improving_candidate(suite, baseline, strategy)
    (workspace / "strategy.json").write_text(json.dumps(strategy), encoding="utf-8")
    (workspace / CANDIDATE_FILENAME).write_text(json.dumps(candidate), encoding="utf-8")

    result = verifier.verify_batch([_request(1)])[0]
    finished = verifier.verify_batch([_request(2, finish=True)])[0]

    assert result.verdict == "pass"
    assert result.details["status"] == "improved"
    incumbent = json.loads((workspace / INCUMBENT_FILENAME).read_text())
    assert incumbent["metrics"].get("untrusted") is None
    assert (
        incumbent["metrics"]["algebraic_connectivity"]
        > baseline["metrics"]["algebraic_connectivity"]
    )
    assert json.loads((workspace / CANDIDATE_FILENAME).read_text()) == EMPTY_CANDIDATE
    assert finished.verdict == "pass"
    payload = json.loads(evidence.read_text())
    assert payload["engine"]["candidate_generator"] == "sage_execute"
    assert payload["engine"]["trusted_scorer"].startswith("numpy-")


def test_sage_verifier_rejects_modified_incumbent_before_scoring(tmp_path: Path) -> None:
    suite = _suite()
    baseline = baseline_state(suite)
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=baseline)
    verifier = SageSpectralVerifier(
        suite,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
        baseline=baseline,
    )
    tampered = dict(baseline)
    tampered["metrics"] = {**baseline["metrics"], "algebraic_connectivity": 99.0}
    (workspace / INCUMBENT_FILENAME).write_text(json.dumps(tampered), encoding="utf-8")

    result = verifier.verify_batch([_request(1)])[0]

    assert result.verdict == "fail"
    assert "incumbent.json was modified" in result.feedback


def test_sage_replay_writer_removes_machine_local_markdown_targets(tmp_path: Path) -> None:
    path = tmp_path / "run-data.js"
    payload = {
        "rounds": [
            {
                "agent_summary": (
                    "Created [strategy.json](/data/operator/run/workspace/strategy.json) "
                    "and retained the measured score."
                )
            }
        ]
    }

    write_demo_javascript(payload, path)

    rendered = path.read_text(encoding="utf-8")
    assert "/data/" not in rendered
    assert "Created strategy.json and retained the measured score." in rendered
    assert payload["rounds"][0]["agent_summary"].startswith("Created [strategy.json]")
