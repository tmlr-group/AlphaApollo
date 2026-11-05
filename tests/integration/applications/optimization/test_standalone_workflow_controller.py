from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from alphahebe.control import (
    ArtifactVersion,
    ExecutionEvidence,
    TrialBudget,
    WorkflowCandidateProposal,
    WorkflowOptimizationController,
)

from alphaapollo.applications.optimization.adapters.workflow.mutation import (
    WorkflowMutationPolicy,
    validate_workflow_candidate,
)
from alphaapollo.workflows.config import (
    ResourceConfig,
    RunConfig,
    config_digest,
    parse_run_config,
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


def _replace_role(config: RunConfig, **changes: object) -> RunConfig:
    role = replace(config.workflow.roles[0], **changes)
    return replace(config, workflow=replace(config.workflow, roles=(role,)))


class _Adapter:
    def __init__(self, incumbent: RunConfig, scores: dict[str, float | Exception]) -> None:
        digest = config_digest(incumbent)
        self.seed = ArtifactVersion("v-seed", None, "artifact://seed", digest)
        self.configs = {self.seed.artifact_ref: incumbent}
        self.scores = scores
        self.materialized: list[str] = []
        self.evaluated: list[str] = []

    def read_config(self, version: ArtifactVersion) -> RunConfig:
        return self.configs[version.artifact_ref]

    @staticmethod
    def candidate_digest(candidate: RunConfig) -> str:
        return config_digest(candidate)

    @staticmethod
    def validate_candidate(
        incumbent: RunConfig,
        candidate: RunConfig,
        mutation_policy: object,
    ) -> None:
        assert isinstance(mutation_policy, WorkflowMutationPolicy)
        validate_workflow_candidate(incumbent, candidate, mutation_policy)

    def materialize_workflow(
        self,
        parent: ArtifactVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ArtifactVersion:
        self.materialized.append(candidate_id)
        version = ArtifactVersion(
            f"v-{candidate_id}",
            parent.version_id,
            f"artifact://{candidate_id}",
            config_digest(candidate),
        )
        self.configs[version.artifact_ref] = candidate
        return version

    def collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        self.evaluated.append(candidate_id)
        value = self.scores[candidate_id]
        if isinstance(value, Exception):
            raise value
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=version.artifact_digest,
            score=value,
        )


class _OneShotOptimizer:
    method_id = "one-shot"

    def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
        assert budget.max_trials >= 0
        assert run_trial.trials_used == 0
        return WorkflowCandidateProposal(
            self.method_id,
            config_digest(incumbent),
            _rename(incumbent, "one-shot-candidate"),
            mutation_record={"operation": "rename"},
        )


class _IterativeOptimizer:
    method_id = "iterative"

    def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
        candidate = _rename(incumbent, "trial-candidate")
        trial = run_trial.run(candidate, candidate_id="search-0")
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
        "alphaapollo.applications.optimization.adapters.workflow.mutation.validate_composition_config",
        lambda _candidate: None,
    )


def _controller(optimizer, adapter: _Adapter, *, max_trials: int = 1):  # noqa: ANN001, ANN202
    return WorkflowOptimizationController(
        optimizer,
        adapter,
        budget=TrialBudget(max_trials=max_trials),
        mutation_policy=WorkflowMutationPolicy(frozenset({"workflow.name"})),
        search_collector=adapter,
        promotion_collector=adapter,
    )


@pytest.mark.parametrize("optimizer", [_OneShotOptimizer(), _IterativeOptimizer()])
def test_different_optimizers_use_the_same_controller_and_gate(tmp_path: Path, optimizer) -> None:
    adapter = _Adapter(
        _config(tmp_path),
        {"trial-000001-search-0": 0.5, "incumbent": 0.4, "candidate": 0.6},
    )

    result = _controller(optimizer, adapter).run(adapter.seed)

    assert result.promoted is True
    assert result.reason == "higher_promotion_score"
    assert result.selected_version == result.candidate_version
    assert result.proposal is not None
    assert result.proposal.method_id == optimizer.method_id
    assert result.to_record()["proposal"]["candidate_artifact_digest"]


def test_iterative_optimizer_uses_metered_trial_before_independent_gate_evidence(
    tmp_path: Path,
) -> None:
    adapter = _Adapter(
        _config(tmp_path),
        {"trial-000001-search-0": 0.55, "incumbent": 0.4, "candidate": 0.6},
    )

    result = _controller(_IterativeOptimizer(), adapter).run(adapter.seed)

    assert result.trial_count == 1
    assert result.proposal is not None
    assert result.proposal.search_record == {"trial_score": 0.55}
    assert adapter.evaluated == ["trial-000001-search-0", "incumbent", "candidate"]
    assert result.incumbent is not None and result.incumbent.candidate_id == "incumbent"
    assert result.candidate is not None and result.candidate.candidate_id == "candidate"


def test_reused_optimizer_candidate_id_gets_isolated_execution_ids(tmp_path: Path) -> None:
    class ReusedLabelOptimizer:
        method_id = "reused-label"

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            assert budget.max_trials == 2
            candidate = _rename(incumbent, "trial-candidate")
            first = run_trial.run(candidate, candidate_id="search-0")
            second = run_trial.run(candidate, candidate_id="search-0")
            return WorkflowCandidateProposal(
                self.method_id,
                config_digest(incumbent),
                candidate,
                search_record={
                    "first_execution_id": first.candidate_id,
                    "second_execution_id": second.candidate_id,
                },
            )

    adapter = _Adapter(
        _config(tmp_path),
        {
            "trial-000001-search-0": 0.5,
            "trial-000002-search-0": 0.6,
            "incumbent": 0.4,
            "candidate": 0.6,
        },
    )

    result = _controller(ReusedLabelOptimizer(), adapter, max_trials=2).run(adapter.seed)

    assert result.trial_count == 2
    assert adapter.materialized == [
        "trial-000001-search-0",
        "trial-000002-search-0",
        "candidate",
    ]
    assert adapter.evaluated == [
        "trial-000001-search-0",
        "trial-000002-search-0",
        "incumbent",
        "candidate",
    ]
    assert result.proposal is not None
    assert result.proposal.search_record == {
        "first_execution_id": "trial-000001-search-0",
        "second_execution_id": "trial-000002-search-0",
    }


def test_unsafe_optimizer_candidate_id_is_rejected_before_materialization(tmp_path: Path) -> None:
    class UnsafeLabelOptimizer:
        method_id = "unsafe-label"

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget
            run_trial.run(_rename(incumbent, "candidate"), candidate_id="../escape")
            raise AssertionError("unreachable")

    adapter = _Adapter(_config(tmp_path), {})

    result = _controller(UnsafeLabelOptimizer(), adapter).run(adapter.seed)

    assert result.reason == "method_failed"
    assert result.trial_count == 0
    assert result.candidate is not None
    assert "safe non-empty trial label" in str(result.candidate.error)
    assert adapter.materialized == []
    assert adapter.evaluated == []


def test_frozen_run_envelope_change_fails_before_materialization(tmp_path: Path) -> None:
    class RuntimeChangingOptimizer:
        method_id = "bad-runtime"

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget, run_trial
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

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget, run_trial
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


def test_invalid_candidate_that_has_no_digest_still_returns_a_rejection(tmp_path: Path) -> None:
    class InvalidCandidateOptimizer:
        method_id = "invalid-candidate"

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget, run_trial
            return WorkflowCandidateProposal(
                self.method_id,
                config_digest(incumbent),
                object(),
            )

    adapter = _Adapter(_config(tmp_path), {})

    result = _controller(InvalidCandidateOptimizer(), adapter).run(adapter.seed)

    assert result.selected_version == adapter.seed
    assert result.reason == "invalid_proposal"
    assert result.candidate is not None
    assert result.candidate.artifact_digest is None
    assert (
        result.candidate.error == "TypeError: incumbent and candidate must be RunConfig instances"
    )
    assert adapter.materialized == []
    assert adapter.evaluated == []


def test_role_prompt_authority_changes_only_the_selected_inline_prompt(tmp_path: Path) -> None:
    incumbent = _config(tmp_path)
    candidate = _replace_role(incumbent, system_prompt="changed prompt")
    policy = WorkflowMutationPolicy(
        frozenset(),
        mutable_role_prompts=frozenset({"solver"}),
    )

    validate_workflow_candidate(incumbent, candidate, policy)


def test_role_prompt_authority_rejects_other_role_fields(tmp_path: Path) -> None:
    incumbent = _config(tmp_path)
    policy = WorkflowMutationPolicy(
        frozenset(),
        mutable_role_prompts=frozenset({"solver"}),
    )
    candidates = {
        "model": _replace_role(incumbent, model="optimizer-selected-model"),
        "tools": _replace_role(incumbent, tools=("bash",)),
        "prompt_ref": _replace_role(
            incumbent,
            system_prompt=None,
            prompt_ref="roles.model_default",
        ),
    }

    for field_name, candidate in candidates.items():
        with pytest.raises(ValueError, match=rf"roles\[solver\].{field_name}"):
            validate_workflow_candidate(incumbent, candidate, policy)


def test_role_prompt_authority_rejects_role_identity_changes(tmp_path: Path) -> None:
    incumbent = _config(tmp_path)
    role = replace(incumbent.workflow.roles[0], id="renamed")
    step = replace(incumbent.workflow.steps[0], role="renamed")
    candidate = replace(
        incumbent,
        workflow=replace(incumbent.workflow, roles=(role,), steps=(step,)),
    )
    policy = WorkflowMutationPolicy(
        frozenset({"workflow.steps"}),
        mutable_role_prompts=frozenset({"solver"}),
    )

    with pytest.raises(ValueError, match="workflow.roles"):
        validate_workflow_candidate(incumbent, candidate, policy)


def test_coarse_role_field_authority_is_not_a_supported_policy() -> None:
    with pytest.raises(ValueError, match="workflow.roles"):
        WorkflowMutationPolicy(frozenset({"workflow.roles"}))


def test_stale_and_unchanged_proposals_retain_incumbent(tmp_path: Path) -> None:
    class ProposalOptimizer:
        method_id = "proposal"

        def __init__(self, parent_digest: str | None, changed: bool) -> None:
            self.parent_digest = parent_digest
            self.changed = changed

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget, run_trial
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

        def optimize(self, incumbent, *, budget, run_trial):  # noqa: ANN001, ANN201
            del budget
            candidate = _rename(incumbent, "candidate")
            run_trial.run(candidate, candidate_id="first")
            run_trial.run(candidate, candidate_id="second")
            raise AssertionError("unreachable")

    adapter = _Adapter(_config(tmp_path), {"trial-000001-first": 0.5})

    result = _controller(GreedyOptimizer(), adapter, max_trials=1).run(adapter.seed)

    assert result.selected_version == adapter.seed
    assert result.reason == "trial_budget_exhausted"
    assert result.trial_count == 1
    assert adapter.evaluated == ["trial-000001-first"]


@pytest.mark.parametrize("failure", ["parent", "digest", "artifact"])
def test_materialized_candidate_must_match_validated_proposal(
    tmp_path: Path,
    failure: str,
) -> None:
    incumbent = _config(tmp_path)
    adapter = _Adapter(incumbent, {"incumbent": 0.4, "candidate": 0.9})

    def corrupt_materialization(
        parent: ArtifactVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ArtifactVersion:
        digest = config_digest(candidate)
        version = ArtifactVersion(
            f"v-{candidate_id}",
            None if failure == "parent" else parent.version_id,
            f"artifact://{candidate_id}",
            "wrong-digest" if failure == "digest" else digest,
        )
        adapter.configs[version.artifact_ref] = incumbent if failure == "artifact" else candidate
        return version

    adapter.materialize_workflow = corrupt_materialization  # type: ignore[method-assign]

    result = _controller(_OneShotOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.selected_version == adapter.seed
    assert result.reason == "materialization_failed"
    assert result.candidate is not None and result.candidate.status == "failed"
    assert adapter.evaluated == []


def test_materialization_exception_is_auditable_and_retains_incumbent(tmp_path: Path) -> None:
    adapter = _Adapter(_config(tmp_path), {})

    def fail_materialization(
        parent: ArtifactVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ArtifactVersion:
        del parent, candidate, candidate_id
        raise RuntimeError("artifact store unavailable")

    adapter.materialize_workflow = fail_materialization  # type: ignore[method-assign]

    result = _controller(_OneShotOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.reason == "materialization_failed"
    assert result.candidate is not None
    assert result.candidate.error == "RuntimeError: artifact store unavailable"
    assert adapter.evaluated == []


def test_trial_materialization_binding_is_checked_before_execution(tmp_path: Path) -> None:
    adapter = _Adapter(_config(tmp_path), {"trial-000001-search-0": 0.5})

    def wrong_parent(
        parent: ArtifactVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ArtifactVersion:
        return ArtifactVersion(
            f"v-{candidate_id}",
            None,
            f"artifact://{candidate_id}",
            config_digest(candidate),
        )

    adapter.materialize_workflow = wrong_parent  # type: ignore[method-assign]

    result = _controller(_IterativeOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.reason == "method_failed"
    assert result.trial_count == 1
    assert result.candidate is not None
    assert "wrong parent" in str(result.candidate.error)
    assert adapter.evaluated == []


@pytest.mark.parametrize("malformed", ["candidate_id", "artifact_digest"])
def test_malformed_final_evidence_fails_closed(tmp_path: Path, malformed: str) -> None:
    adapter = _Adapter(_config(tmp_path), {"incumbent": 0.4})

    def collect(
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        if candidate_id == "incumbent":
            return _Adapter.collect(adapter, version, candidate_id)
        return ExecutionEvidence(
            "wrong-candidate" if malformed == "candidate_id" else candidate_id,
            "complete",
            artifact_digest=(
                "wrong-digest" if malformed == "artifact_digest" else version.artifact_digest
            ),
            score=0.9,
        )

    adapter.collect = collect  # type: ignore[method-assign]

    result = _controller(_OneShotOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.selected_version == adapter.seed
    assert result.reason == "candidate_failed"
    assert result.candidate is not None and result.candidate.status == "failed"
    assert result.candidate.candidate_id == "candidate"
    assert result.candidate.artifact_digest == result.candidate_version.artifact_digest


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


def test_workflow_gate_rejects_mismatched_evaluator_identity(tmp_path: Path) -> None:
    adapter = _Adapter(_config(tmp_path), {"incumbent": 0.4, "candidate": 0.9})

    def collect(
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        evidence = _Adapter.collect(adapter, version, candidate_id)
        return ExecutionEvidence(
            candidate_id=evidence.candidate_id,
            status=evidence.status,
            artifact_digest=evidence.artifact_digest,
            evaluator_digest=f"evaluator-{candidate_id}",
            score=evidence.score,
        )

    adapter.collect = collect  # type: ignore[method-assign]

    result = _controller(_OneShotOptimizer(), adapter).run(adapter.seed)

    assert result.promoted is False
    assert result.selected_version == adapter.seed
    assert result.reason == "evaluator_mismatch"
