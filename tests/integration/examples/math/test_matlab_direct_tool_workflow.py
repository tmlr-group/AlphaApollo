"""MATLAB demo ownership: Agent generates, task Verifier scores and retains."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification import VerificationRequest
from examples.math.matlab_topology.problem import (
    MatlabTopologySuite,
    baseline_state,
    validate_candidate_state,
    write_demo_javascript,
)
from examples.math.matlab_topology.verifier import (
    CANDIDATE_FILENAME,
    EMPTY_CANDIDATE,
    INCUMBENT_FILENAME,
    MatlabTopologyVerifier,
    initialize_agent_workspace,
)


class _Evaluator:
    def __init__(self, scores: list[float]) -> None:
        self.scores = iter(scores)
        self.closed = False
        self.calls: list[dict[str, Any]] = []

    def evaluate(self, candidate: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        self.calls.append(dict(candidate))
        compliance = next(self.scores)
        return (
            {
                "compliance": compliance,
                "load_compliances": [compliance * 0.34, compliance * 0.33, compliance * 0.33],
                "max_displacement": 0.1,
                "volume_fraction": 0.38,
                "gray_fraction": 1.0,
            },
            {"source": "mathworks-matlab-engine", "revision": "26.1-test"},
        )

    def close(self) -> None:
        self.closed = True


def _suite() -> MatlabTopologySuite:
    return MatlabTopologySuite(
        task_id="test-topology",
        statement="test",
        suite_version="fixed-material-multiload-topology-v1",
        nelx=6,
        nely=4,
        volume_fraction=0.38,
        penalization=3.0,
        filter_radius=1.5,
        load_weights=[0.34, 0.33, 0.33],
    )


def _baseline(suite: MatlabTopologySuite) -> dict[str, Any]:
    state = validate_candidate_state(
        baseline_state(suite), suite, expected_iteration=0, expected_action={}
    )
    state["metrics"] = {
        "compliance": 100.0,
        "load_compliances": [34.0, 33.0, 33.0],
        "max_displacement": 0.2,
        "volume_fraction": 0.38,
        "gray_fraction": 1.0,
    }
    state["engine"] = {"source": "mathworks-matlab-engine", "revision": "26.1-test"}
    return state


def _strategy(*, move_limit: float) -> dict[str, Any]:
    return {
        "algorithm": "one Agent-selected bounded update",
        "strategy": "redistribute",
        "penalization": 3.0,
        "filter_radius": 1.8,
        "move_limit": move_limit,
        "projection_beta": 0.0,
    }


def _candidate(
    suite: MatlabTopologySuite, *, iteration: int, strategy: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "kind": "matlab_topology_state",
        "problem": suite.problem,
        "iteration": iteration,
        "density": [[0.38 for _ in range(suite.nelx)] for _ in range(suite.nely)],
        "metrics": {"untrusted": True},
        "action": {key: value for key, value in strategy.items() if key != "algorithm"},
    }


def _request(iteration: int, *, finish: bool = False) -> VerificationRequest:
    return VerificationRequest(
        f"request-{iteration}",
        "problem",
        "Agent called matlab_execute and produced candidate.json",
        metadata={"workflow_step_id": "finish" if finish else "evaluate"},
    )


def test_matlab_workspace_grants_generic_tool_instructions_and_task_functions(
    tmp_path: Path,
) -> None:
    suite = _suite()
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=_baseline(suite))

    readme = (workspace / "README.md").read_text(encoding="utf-8")
    assert "matlab_execute" in readme
    assert "Verifier to generate a candidate" in readme
    assert (workspace / "matlab" / "alphaapollo_topology_propose.m").is_file()
    assert json.loads((workspace / CANDIDATE_FILENAME).read_text()) == EMPTY_CANDIDATE


def test_matlab_verifier_scores_agent_candidate_and_rolls_back_regression(
    tmp_path: Path,
) -> None:
    suite = _suite()
    baseline = _baseline(suite)
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=baseline)
    evaluator = _Evaluator([80.0, 90.0])
    evidence = tmp_path / "verification.json"
    verifier = MatlabTopologyVerifier(
        suite,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=2,
        evaluator=evaluator,
        baseline=baseline,
        evidence_path=evidence,
    )

    first_strategy = _strategy(move_limit=0.2)
    (workspace / "strategy.json").write_text(json.dumps(first_strategy), encoding="utf-8")
    (workspace / CANDIDATE_FILENAME).write_text(
        json.dumps(_candidate(suite, iteration=1, strategy=first_strategy)), encoding="utf-8"
    )
    first = verifier.verify_batch([_request(1)])[0]

    assert first.verdict == "pass"
    assert first.details["status"] == "improved"
    incumbent = json.loads((workspace / INCUMBENT_FILENAME).read_text())
    assert incumbent["metrics"]["compliance"] == 80.0
    assert incumbent["metrics"].get("untrusted") is None
    assert json.loads((workspace / CANDIDATE_FILENAME).read_text()) == EMPTY_CANDIDATE

    second_strategy = _strategy(move_limit=0.1)
    (workspace / "strategy.json").write_text(json.dumps(second_strategy), encoding="utf-8")
    (workspace / CANDIDATE_FILENAME).write_text(
        json.dumps(_candidate(suite, iteration=2, strategy=second_strategy)), encoding="utf-8"
    )
    second = verifier.verify_batch([_request(2)])[0]
    finished = verifier.verify_batch([_request(3, finish=True)])[0]

    assert second.details["status"] == "regressed"
    assert finished.verdict == "pass"
    payload = json.loads(evidence.read_text())
    assert payload["schema_version"] == 2
    assert payload["retained_best"]["metrics"]["compliance"] == 80.0
    assert payload["rounds"][1]["candidate_metrics"]["compliance"] == 90.0
    assert payload["rounds"][1]["retained_metrics"]["compliance"] == 80.0
    assert len(evaluator.calls) == 2
    assert evaluator.closed is True


def test_matlab_verifier_rejects_modified_incumbent_before_scoring(tmp_path: Path) -> None:
    suite = _suite()
    baseline = _baseline(suite)
    workspace = tmp_path / "workspace"
    initialize_agent_workspace(suite, workspace, baseline=baseline)
    evaluator = _Evaluator([80.0])
    verifier = MatlabTopologyVerifier(
        suite,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
        evaluator=evaluator,
        baseline=baseline,
    )
    tampered = dict(baseline)
    tampered["metrics"] = {**baseline["metrics"], "compliance": 1.0}
    (workspace / INCUMBENT_FILENAME).write_text(json.dumps(tampered), encoding="utf-8")

    result = verifier.verify_batch([_request(1)])[0]

    assert result.verdict == "fail"
    assert "incumbent.json was modified" in result.feedback
    assert evaluator.calls == []
    verifier.close()


def test_matlab_replay_writer_removes_machine_local_markdown_targets(tmp_path: Path) -> None:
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
