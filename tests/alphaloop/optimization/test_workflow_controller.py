from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.workflows.config import (
    ResourceConfig,
    RunConfig,
    config_digest,
    parse_run_config,
)
from alphaloop.operators.workflow import WorkflowMutationPolicy
from alphaloop.optimization import (
    ExecutionEvidence,
    ReasoningModuleVersion,
    WorkflowCandidateProposal,
    WorkflowOptimizationBudget,
    WorkflowOptimizationController,
)


def _config(tmp_path: Path) -> RunConfig:
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "seed-workflow",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "seed",
                        "tools": [],
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
            },
            "dataset": {"path": "tasks.jsonl"},
            "runtimes": {"solver": {"type": "alphaapollo", "options": {}}},
            "verifiers": {},
            "environment": {"type": "circle_packing", "options": {}},
            "output": {"directory": "output", "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


def _rename(config: RunConfig, name: str) -> RunConfig:
    return replace(config, workflow=replace(config.workflow, name=name))


class _Adapter:
    def __init__(self, incumbent: RunConfig, scores: dict[str, float | Exception]) -> None:
        digest = config_digest(incumbent)
        self.seed = ReasoningModuleVersion("v-seed", None, "artifact://seed", digest)
        self.configs = {self.seed.artifact_ref: incumbent}
        self.scores = scores
        self.materialized: list[str] = []
        self.evaluated: list[str] = []

    def read_config(self, version: ReasoningModuleVersion) -> RunConfig:
        return self.configs[version.artifact_ref]

    def materialize_workflow(
        self,
        parent: ReasoningModuleVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ReasoningModuleVersion:
        self.materialized.append(candidate_id)
        version = ReasoningModuleVersion(
            f"v-{candidate_id}",
            parent.version_id,
            f"artifact://{candidate_id}",
            config_digest(candidate),
        )
        self.configs[version.artifact_ref] = candidate
        return version

    def evaluate(
        self,
        version: ReasoningModuleVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        self.evaluated.append(candidate_id)
        value = self.scores[candidate_id]
        if isinstance(value, Exception):
            raise value
        return ExecutionEvidence(
            candidate_id,
            "complete",
            workflow_digest=version.workflow_digest,
            score=value,
        )


class _OneShotOptimizer:
    method_id = "one-shot"

    def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
        assert budget.max_trials >= 0
        assert evaluate_trial.trials_used == 0
        return WorkflowCandidateProposal(
            self.method_id,
            config_digest(incumbent),
            _rename(incumbent, "one-shot-candidate"),
            mutation_record={"operation": "rename"},
        )


class _IterativeOptimizer:
    method_id = "iterative"

    def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
        candidate = _rename(incumbent, "trial-candidate")
        trial = evaluate_trial.evaluate(candidate, candidate_id="search-0")
        return WorkflowCandidateProposal(
            self.method_id,
            config_digest(incumbent),
            candidate,
            mutation_record={"operation": "rename"},
            search_record={"trial_score": trial.score},
        )


@pytest.fixture(autouse=True)
def _native_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "alphaloop.operators.workflow.validate_composition_config",
        lambda _candidate: None,
    )


def _controller(optimizer, adapter: _Adapter, *, max_trials: int = 1):  # noqa: ANN001, ANN202
    return WorkflowOptimizationController(
        optimizer,
        adapter,
        budget=WorkflowOptimizationBudget(max_trials=max_trials),
        mutation_policy=WorkflowMutationPolicy(frozenset({"workflow.name"})),
    )


@pytest.mark.parametrize("optimizer", [_OneShotOptimizer(), _IterativeOptimizer()])
def test_different_optimizers_use_the_same_controller_and_gate(tmp_path: Path, optimizer) -> None:
    adapter = _Adapter(
        _config(tmp_path),
        {"trial-search-0": 0.5, "incumbent": 0.4, "candidate": 0.6},
    )

    result = _controller(optimizer, adapter).run(adapter.seed)

    assert result.promoted is True
    assert result.reason == "higher_promotion_score"
    assert result.selected_version == result.candidate_version
    assert result.proposal is not None
    assert result.proposal.method_id == optimizer.method_id
    assert result.to_record()["proposal"]["candidate_workflow_digest"]


def test_iterative_optimizer_uses_metered_trial_before_independent_gate_evidence(
    tmp_path: Path,
) -> None:
    adapter = _Adapter(
        _config(tmp_path),
        {"trial-search-0": 0.55, "incumbent": 0.4, "candidate": 0.6},
    )

    result = _controller(_IterativeOptimizer(), adapter).run(adapter.seed)

    assert result.trial_count == 1
    assert result.proposal is not None
    assert result.proposal.search_record == {"trial_score": 0.55}
    assert adapter.evaluated == ["trial-search-0", "incumbent", "candidate"]
    assert result.incumbent is not None and result.incumbent.candidate_id == "incumbent"
    assert result.candidate is not None and result.candidate.candidate_id == "candidate"


def test_frozen_run_envelope_change_fails_before_materialization(tmp_path: Path) -> None:
    class RuntimeChangingOptimizer:
        method_id = "bad-runtime"

        def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
            del budget, evaluate_trial
            candidate = replace(
                incumbent,
                runtimes={"solver": ResourceConfig("fake", {"response": "changed"})},
            )
            return WorkflowCandidateProposal(
                self.method_id,
                config_digest(incumbent),
                candidate,
            )

    adapter = _Adapter(_config(tmp_path), {})

    result = _controller(RuntimeChangingOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.reason == "invalid_proposal"
    assert result.candidate is not None
    assert "frozen RunConfig fields" in str(result.candidate.error)
    assert adapter.materialized == []
    assert adapter.evaluated == []


def test_disallowed_workflow_field_change_fails_closed(tmp_path: Path) -> None:
    class RoleChangingOptimizer:
        method_id = "bad-role"

        def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
            del budget, evaluate_trial
            role = replace(incumbent.workflow.roles[0], system_prompt="changed")
            candidate = replace(
                incumbent,
                workflow=replace(incumbent.workflow, roles=(role,)),
            )
            return WorkflowCandidateProposal(
                self.method_id,
                config_digest(incumbent),
                candidate,
            )

    adapter = _Adapter(_config(tmp_path), {})

    result = _controller(RoleChangingOptimizer(), adapter).run(adapter.seed)

    assert result.reason == "invalid_proposal"
    assert result.candidate is not None
    assert "workflow.roles" in str(result.candidate.error)


def test_stale_and_unchanged_proposals_retain_incumbent(tmp_path: Path) -> None:
    class ProposalOptimizer:
        method_id = "proposal"

        def __init__(self, parent_digest: str | None, changed: bool) -> None:
            self.parent_digest = parent_digest
            self.changed = changed

        def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
            del budget, evaluate_trial
            return WorkflowCandidateProposal(
                self.method_id,
                self.parent_digest or config_digest(incumbent),
                _rename(incumbent, "changed") if self.changed else incumbent,
            )

    for optimizer, expected in (
        (ProposalOptimizer("stale", True), "invalid_proposal"),
        (ProposalOptimizer(None, False), "no_change"),
    ):
        adapter = _Adapter(_config(tmp_path), {})
        result = _controller(optimizer, adapter).run(adapter.seed)
        assert result.selected_version == adapter.seed
        assert result.reason == expected
        assert adapter.evaluated == []


def test_trial_budget_exhaustion_is_auditable_and_retains_incumbent(tmp_path: Path) -> None:
    class GreedyOptimizer:
        method_id = "greedy"

        def optimize(self, incumbent, *, budget, evaluate_trial):  # noqa: ANN001, ANN201
            del budget
            candidate = _rename(incumbent, "candidate")
            evaluate_trial.evaluate(candidate, candidate_id="first")
            evaluate_trial.evaluate(candidate, candidate_id="second")
            raise AssertionError("unreachable")

    adapter = _Adapter(_config(tmp_path), {"trial-first": 0.5})

    result = _controller(GreedyOptimizer(), adapter, max_trials=1).run(adapter.seed)

    assert result.selected_version == adapter.seed
    assert result.reason == "trial_budget_exhausted"
    assert result.trial_count == 1
    assert adapter.evaluated == ["trial-first"]


@pytest.mark.parametrize(
    ("scores", "reason"),
    [
        ({"incumbent": 0.6, "candidate": 0.6}, "tie"),
        ({"incumbent": 0.6, "candidate": RuntimeError("server down")}, "candidate_failed"),
        ({"incumbent": RuntimeError("missing"), "candidate": 0.9}, "insufficient_evidence"),
    ],
)
def test_final_gate_failure_paths_retain_incumbent(
    tmp_path: Path,
    scores: dict[str, float | Exception],
    reason: str,
) -> None:
    adapter = _Adapter(_config(tmp_path), scores)

    result = _controller(_OneShotOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.selected_version == adapter.seed
    assert result.reason == reason
