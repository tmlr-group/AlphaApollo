from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.applications.optimization.adapters.workflow import WorkflowArtifactAdapter
from alphaapollo.workflows.config import RunConfig, parse_run_config
from alphaloop.artifacts import ArtifactMutation
from alphaloop.optimization import (
    SearchTrialFeedback,
    WorkflowOptimizationBudget,
)
from alphaloop.optimizers.aflow import AFlowAdapterError
from alphaloop.optimizers.aflow.contracts import (
    AFlowSearchRecord,
    AFlowSearchResult,
)
from alphaloop.optimizers.aflow.optimizer import AFlowWorkflowOptimizer


class _LLM:
    def propose(self, messages):  # noqa: ANN001, ANN201
        raise AssertionError(f"stubbed search must not call the model: {messages}")


def _config(tmp_path: Path) -> RunConfig:
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "toy-workflow",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "solve",
                        "tools": [],
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
            },
            "dataset": {"path": "tasks.jsonl"},
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {
                            "type": "openai_compatible",
                            "options": {
                                "base_url": "http://localhost/v1",
                                "api_key": "test",
                            },
                        },
                        "model": "test-model",
                    },
                }
            },
            "verifiers": {},
            "environment": {"type": "circle_packing", "options": {}},
            "output": {"directory": "output", "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


class _Trials:
    def __init__(self, scores: list[float | None]) -> None:
        self._scores = iter(scores)
        self._trials_used = 0
        self.labels: list[str] = []

    @property
    def trials_used(self) -> int:
        return self._trials_used

    def evaluate(self, candidate: RunConfig, *, candidate_id: str) -> SearchTrialFeedback:
        self._trials_used += 1
        self.labels.append(candidate_id)
        score = next(self._scores)
        if score is None:
            raise RuntimeError("sandbox failed")
        return SearchTrialFeedback(
            candidate_id=candidate_id,
            artifact_digest=WorkflowArtifactAdapter.candidate_digest(candidate),
            score=score,
            cost_seconds=0.25,
        )


def _optimizer(tmp_path: Path) -> AFlowWorkflowOptimizer:
    return AFlowWorkflowOptimizer(
        artifact_adapter=WorkflowArtifactAdapter(
            _config(tmp_path),
            output_root=tmp_path / "execution",
        ),
        aflow_root=tmp_path / "aflow",
        optimizer_llm=_LLM(),
        workspace=tmp_path / "search",
        rounds=3,
        sample=2,
        validation_rounds=1,
    )


def test_optimizer_returns_controller_proposal_and_method_owned_search_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = _config(tmp_path)
    role = replace(incumbent.workflow.roles[0], system_prompt="solve carefully")
    candidate = replace(incumbent, workflow=replace(incumbent.workflow, roles=(role,)))

    def fake_search(config, evaluator, **kwargs):  # noqa: ANN001, ANN202
        incumbent_trial = evaluator(config, "aflow-round-000001-repeat-001")
        candidate_trial = evaluator(candidate, "aflow-round-000002-repeat-001")
        assert incumbent_trial.score == 0.4
        assert candidate_trial.score == 0.8
        assert kwargs["rounds"] == 1
        return AFlowSearchResult(
            upstream_digest="a" * 64,
            initial_score=0.4,
            best_score=0.8,
            best_candidate=candidate,
            records=(
                AFlowSearchRecord(
                    1,
                    None,
                    None,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    "Initial Apollo Workflow",
                    None,
                    (incumbent_trial.candidate_id,),
                    (0.4,),
                    0.25,
                    0.25,
                    True,
                ),
                AFlowSearchRecord(
                    2,
                    1,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    WorkflowArtifactAdapter.candidate_digest(candidate),
                    "Improve the solver prompt",
                    ArtifactMutation("prompt", ("roles[solver].system_prompt",)),
                    (candidate_trial.candidate_id,),
                    (0.8,),
                    0.25,
                    0.25,
                    True,
                ),
            ),
            workspace=tmp_path / "search" / "AlphaApollo" / "workflows",
        )

    monkeypatch.setattr("alphaloop.optimizers.aflow.optimizer.run_aflow_search", fake_search)
    trials = _Trials([0.4, 0.8])

    proposal = _optimizer(tmp_path).optimize(
        incumbent,
        budget=WorkflowOptimizationBudget(2),
        evaluate_trial=trials,
    )

    assert proposal.method_id == "aflow"
    assert proposal.parent_workflow_digest == WorkflowArtifactAdapter.candidate_digest(incumbent)
    assert proposal.candidate_config == candidate
    assert proposal.mutation_record == {
        "round": 2,
        "parent_round": 1,
        "parent_digest": WorkflowArtifactAdapter.candidate_digest(incumbent),
        "kind": "prompt",
        "paths": ["roles[solver].system_prompt"],
    }
    assert proposal.search_record["trial_count"] == 2
    assert proposal.search_record["rounds_requested"] == 3
    assert proposal.search_record["rounds_planned"] == 1
    assert proposal.search_record["rounds_run"] == 1
    assert proposal.search_record["aflow_source_digest"] == "a" * 64
    assert trials.labels == [
        "aflow-round-000001-repeat-001",
        "aflow-round-000002-repeat-001",
    ]


def test_optimizer_rejects_a_budget_that_cannot_measure_incumbent_and_child(
    tmp_path: Path,
) -> None:
    with pytest.raises(AFlowAdapterError, match="requires at least 2 trials"):
        _optimizer(tmp_path).optimize(
            _config(tmp_path),
            budget=WorkflowOptimizationBudget(1),
            evaluate_trial=_Trials([]),
        )


def test_failed_controller_trial_never_becomes_an_aflow_numeric_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_search(config, evaluator, **_kwargs):  # noqa: ANN001, ANN202
        evaluator(config, "aflow-round-000001-repeat-001")
        raise AssertionError("failed evidence must stop before AFlow receives a score")

    monkeypatch.setattr("alphaloop.optimizers.aflow.optimizer.run_aflow_search", fake_search)

    with pytest.raises(AFlowAdapterError, match="sandbox failed"):
        _optimizer(tmp_path).optimize(
            _config(tmp_path),
            budget=WorkflowOptimizationBudget(2),
            evaluate_trial=_Trials([None]),
        )


def test_optimizer_restores_trial_failure_swallowed_by_official_aflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = _config(tmp_path)

    def fake_search(config, evaluator, **_kwargs):  # noqa: ANN001, ANN202
        try:
            evaluator(config, "aflow-round-000001-repeat-001")
        except AFlowAdapterError:
            pass
        return AFlowSearchResult(
            upstream_digest="a" * 64,
            initial_score=0.0,
            best_score=0.0,
            best_candidate=config,
            records=(
                AFlowSearchRecord(
                    1,
                    None,
                    None,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    "Initial Apollo Workflow",
                    None,
                    (),
                    (),
                    0.0,
                    0.0,
                    False,
                    "trial failed",
                ),
            ),
            workspace=tmp_path / "search" / "AlphaApollo" / "workflows",
        )

    monkeypatch.setattr("alphaloop.optimizers.aflow.optimizer.run_aflow_search", fake_search)

    with pytest.raises(AFlowAdapterError, match="sandbox failed"):
        _optimizer(tmp_path).optimize(
            incumbent,
            budget=WorkflowOptimizationBudget(2),
            evaluate_trial=_Trials([None]),
        )


def test_optimizer_rejects_trial_evidence_assigned_to_the_wrong_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = _config(tmp_path)
    role = replace(incumbent.workflow.roles[0], system_prompt="candidate prompt")
    candidate = replace(incumbent, workflow=replace(incumbent.workflow, roles=(role,)))

    def fake_search(config, evaluator, **_kwargs):  # noqa: ANN001, ANN202
        incumbent_trial = evaluator(config, "incumbent-trial")
        candidate_trial = evaluator(candidate, "candidate-trial")
        return AFlowSearchResult(
            upstream_digest="a" * 64,
            initial_score=0.4,
            best_score=0.8,
            best_candidate=candidate,
            records=(
                AFlowSearchRecord(
                    1,
                    None,
                    None,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    "Initial Apollo Workflow",
                    None,
                    (candidate_trial.candidate_id,),
                    (0.4,),
                    0.0,
                    0.0,
                    True,
                ),
                AFlowSearchRecord(
                    2,
                    1,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    WorkflowArtifactAdapter.candidate_digest(candidate),
                    "Change solver prompt",
                    ArtifactMutation("prompt", ("roles[solver].system_prompt",)),
                    (incumbent_trial.candidate_id,),
                    (0.8,),
                    0.0,
                    0.0,
                    True,
                ),
            ),
            workspace=tmp_path / "search" / "AlphaApollo" / "workflows",
        )

    monkeypatch.setattr("alphaloop.optimizers.aflow.optimizer.run_aflow_search", fake_search)

    with pytest.raises(AFlowAdapterError, match="does not match its round artifact"):
        _optimizer(tmp_path).optimize(
            incumbent,
            budget=WorkflowOptimizationBudget(2),
            evaluate_trial=_Trials([0.4, 0.8]),
        )


def test_optimizer_rejects_a_search_with_no_measured_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = _config(tmp_path)

    def fake_search(config, evaluator, **_kwargs):  # noqa: ANN001, ANN202
        incumbent_trial = evaluator(config, "incumbent-trial")
        return AFlowSearchResult(
            upstream_digest="a" * 64,
            initial_score=0.4,
            best_score=0.4,
            best_candidate=config,
            records=(
                AFlowSearchRecord(
                    1,
                    None,
                    None,
                    WorkflowArtifactAdapter.candidate_digest(config),
                    "Initial Apollo Workflow",
                    None,
                    (incumbent_trial.candidate_id,),
                    (0.4,),
                    0.0,
                    0.0,
                    True,
                ),
                AFlowSearchRecord(
                    2,
                    None,
                    None,
                    None,
                    "",
                    None,
                    (),
                    (),
                    0.0,
                    0.0,
                    False,
                    "invalid generated Workflow",
                ),
            ),
            workspace=tmp_path / "search" / "AlphaApollo" / "workflows",
        )

    monkeypatch.setattr("alphaloop.optimizers.aflow.optimizer.run_aflow_search", fake_search)

    with pytest.raises(AFlowAdapterError, match="invalid generated Workflow"):
        _optimizer(tmp_path).optimize(
            incumbent,
            budget=WorkflowOptimizationBudget(2),
            evaluate_trial=_Trials([0.4]),
        )
