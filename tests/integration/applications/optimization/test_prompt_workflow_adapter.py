from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from alphahebe.control import ExecutionEvidence, PromptPatch, RolePromptTarget, text_digest

from alphaapollo.applications.optimization.adapters.prompt import (
    PromptArtifactAdapter,
    WorkflowPromptMaterializer,
    WorkflowPromptSampler,
)
from alphaapollo.applications.optimization.adapters.workflow.runtime import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
    terminal_transition_evidence,
)
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.tool_execution.environments import EnvironmentTransition
from alphaapollo.workflows.config import ResourceConfig, parse_run_config
from alphaapollo.workflows.records import StepResult, WorkflowInput, WorkflowResult


def _config(tmp_path: Path):  # noqa: ANN202 - test fixture helper
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "circle-packing",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "seed prompt",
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
            "output": {"directory": "base-output", "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


def _result(reward: float, *, success: bool = True) -> WorkflowResult:
    response = SimpleNamespace(
        finish_reason="stop",
        usage={"prompt_tokens": 11, "completion_tokens": 7},
        tool_calls=(),
    )
    transition = EnvironmentTransition(
        observation="done",
        reward=reward,
        done=True,
        success=success,
        termination_reason="completed",
        metadata={"sum_radii": 2.5},
    )
    agent = AgentResult(
        task_id="circle:solve:1",
        final_text="candidate program",
        turns=(AgentTurn(0, object(), response, transition),),
    )
    step = StepResult("circle", "solve", "solver", 1, 0, agent)
    return WorkflowResult(
        input_id="circle",
        workflow_name="circle-packing",
        steps=(step,),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )


def test_materializes_only_the_registered_prompt_into_candidate_local_output(
    tmp_path: Path,
) -> None:
    base = _config(tmp_path)
    evaluator = WorkflowPromptMaterializer(
        base,
        role_id="solver",
        output_root=tmp_path / "experiment",
    )

    candidate = evaluator.materialize("new prompt", "candidate")

    assert evaluator.incumbent_text == "seed prompt"
    assert candidate.workflow.roles[0].system_prompt == "new prompt"
    assert candidate.workflow.roles[0].target == base.workflow.roles[0].target
    assert candidate.workflow.steps == base.workflow.steps
    assert candidate.runtimes == base.runtimes
    assert candidate.environment == base.environment
    assert candidate.output.directory == (tmp_path / "experiment" / "candidate").resolve()
    assert base.workflow.roles[0].system_prompt == "seed prompt"


def test_materializes_a_prompt_patch_as_a_child_module_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _config(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.workflow.runtime.validate_composition_config",
        lambda _config: None,
    )
    adapter = WorkflowArtifactAdapter(base)
    patch = PromptPatch(
        target=RolePromptTarget("solver"),
        before_digest=text_digest("seed prompt"),
        after_text="new prompt",
        method_id="gepa",
    )

    candidate = adapter.materialize(adapter.seed_version, patch, "candidate")

    assert candidate.parent_version_id == adapter.seed_version.version_id
    assert candidate.artifact_digest != adapter.seed_version.artifact_digest
    assert adapter.read_prompt(candidate, patch.target) == "new prompt"
    assert adapter.read_prompt(adapter.seed_version, patch.target) == "seed prompt"


def test_prompt_adapter_exposes_only_the_prompt_artifact_lifecycle(tmp_path: Path) -> None:
    workflow = WorkflowArtifactAdapter(_config(tmp_path))
    adapter = PromptArtifactAdapter(workflow)
    target = RolePromptTarget("solver")
    patch = PromptPatch(
        target=target,
        before_digest=adapter.prompt_digest(adapter.seed_version, target),
        after_text="new prompt",
        method_id="gepa",
    )

    candidate = adapter.materialize(adapter.seed_version, patch, "candidate")

    assert adapter.read_prompt(adapter.seed_version, target) == "seed prompt"
    assert adapter.read_prompt(candidate, target) == "new prompt"
    assert adapter.prompt_digest(candidate, target) == text_digest("new prompt")


def test_materializes_a_complete_workflow_as_a_child_module_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _config(tmp_path)
    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.workflow.runtime.validate_composition_config",
        lambda _config: None,
    )
    adapter = WorkflowArtifactAdapter(base)
    candidate_config = replace(
        base,
        workflow=replace(base.workflow, name="candidate-workflow"),
    )

    candidate = adapter.materialize_workflow(
        adapter.seed_version,
        candidate_config,
        "candidate",
    )

    assert candidate.parent_version_id == adapter.seed_version.version_id
    assert candidate.artifact_digest == adapter.candidate_digest(candidate_config)
    assert adapter.read_config(candidate) == candidate_config
    assert adapter.read_config(adapter.seed_version) == base


def test_refuses_a_stale_prompt_patch(tmp_path: Path) -> None:
    adapter = WorkflowArtifactAdapter(_config(tmp_path))
    stale = PromptPatch(
        target=RolePromptTarget("solver"),
        before_digest=text_digest("different prompt"),
        after_text="new prompt",
        method_id="gepa",
    )

    with pytest.raises(ValueError, match="stale"):
        adapter.materialize(adapter.seed_version, stale, "candidate")


def test_extracts_circle_score_cost_and_complete_trajectory_reference(tmp_path: Path) -> None:
    config = _config(tmp_path)

    evidence = terminal_transition_evidence(
        "candidate",
        WorkflowArtifactAdapter.candidate_digest(config),
        config,
        [_result(0.95)],
        wall_seconds=1.25,
    )

    assert evidence.status == "complete"
    assert evidence.score == 0.95
    assert evidence.rewards == (0.95,)
    assert evidence.successes == (True,)
    assert evidence.trajectory_refs == ("circle:solve:1",)
    assert evidence.trajectory_path == str(
        (config.output.directory / "trajectories.jsonl").resolve()
    )
    assert evidence.cost.prompt_tokens == 11
    assert evidence.cost.completion_tokens == 7
    assert evidence.cost.model_calls == 1
    assert evidence.cost.wall_seconds == 1.25


def test_terminal_evidence_accepts_webshop_results(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), environment=ResourceConfig("webshop"))

    evidence = terminal_transition_evidence(
        "candidate",
        WorkflowArtifactAdapter.candidate_digest(config),
        config,
        [_result(0.95)],
        wall_seconds=1.0,
    )

    assert evidence.score == 0.95


def test_workflow_identity_excludes_environment_dataset_and_output(tmp_path: Path) -> None:
    base = _config(tmp_path)
    other_binding = replace(
        base,
        environment=ResourceConfig("webshop"),
        dataset=replace(base.dataset, path=tmp_path / "other.jsonl"),
        output=replace(base.output, directory=tmp_path / "other-output"),
    )

    assert WorkflowArtifactAdapter.candidate_digest(base) == (
        WorkflowArtifactAdapter.candidate_digest(other_binding)
    )


def test_webshop_can_inject_its_own_promotion_evidence_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _config(tmp_path)
    webshop = replace(base, environment=ResourceConfig("webshop"))
    artifacts = WorkflowArtifactAdapter(base)
    calls: dict[str, object] = {}

    def build(candidate_id, artifact_digest, config, results, **kwargs):  # noqa: ANN001, ANN003
        calls.update(config=config, results=results, kwargs=kwargs)
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=artifact_digest,
            evaluator_digest="webshop-evaluator-digest",
            score=0.75,
        )

    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.workflow.runtime.validate_composition_config",
        lambda _config: None,
    )
    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.workflow.runtime.run_workflow",
        lambda _config, *, inputs: [_result(0.1)],
    )
    evaluator = WorkflowEvidenceCollector(
        artifacts,
        webshop,
        output_root=tmp_path / "webshop-promotion",
        inputs=(WorkflowInput("shop", "buy item"),),
        evaluator_id="webshop-protected-v1",
        evidence_builder=build,
    )

    evidence = evaluator.collect(artifacts.seed_version, "candidate")

    assert evidence.score == 0.75
    assert calls["config"].environment.type == "webshop"
    assert calls["kwargs"]["evaluator_id"] == "webshop-protected-v1"


def test_custom_evaluator_identity_requires_its_implementation(tmp_path: Path) -> None:
    base = _config(tmp_path)
    artifacts = WorkflowArtifactAdapter(base)

    with pytest.raises(ValueError, match="requires an injected evidence_builder"):
        WorkflowEvidenceCollector(
            artifacts,
            base,
            output_root=tmp_path / "promotion",
            evaluator_id="undeclared-private-evaluator",
        )


def test_prompt_search_trial_uses_candidate_local_complete_workflow(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = _config(tmp_path)
    workflow_input = WorkflowInput(input_id="circle", problem="pack circles")
    calls: dict[str, object] = {}

    def fake_validate(candidate):  # noqa: ANN001, ANN202
        calls["validated"] = candidate

    def fake_run(candidate, *, inputs):  # noqa: ANN001, ANN202
        calls["run_config"] = candidate
        calls["inputs"] = inputs
        return [_result(0.9)]

    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.validate_composition_config",
        fake_validate,
    )
    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.run_workflow", fake_run
    )
    sampler = WorkflowPromptSampler(
        config,
        role_id="solver",
        inputs=[workflow_input],
        output_root=tmp_path / "search",
    )

    assert sampler.thread_safe is True
    assert sampler.score.thread_safe is True

    sample = sampler.sample("trial prompt", "pack circles")

    run_config = calls["run_config"]
    assert run_config.workflow.roles[0].system_prompt == "trial prompt"
    assert run_config.output.directory.parent == (tmp_path / "search").resolve()
    assert calls["validated"] is run_config
    assert calls["inputs"] == [workflow_input]
    assert sample.completion == "candidate program"
    assert sample.runtime_result.input_id == "circle"
    assert sample.usage == {"prompt_tokens": 11, "completion_tokens": 7}
    assert sampler.execution_cost.prompt_tokens == 11
    assert sampler.execution_cost.completion_tokens == 7
    assert sampler.execution_cost.model_calls == 1
    assert sampler.score({"problem": "pack circles", "gold": "private"}, sample.completion) == (
        0.9,
        "Reward: 0.9; success: True.",
    )
    with pytest.raises(ValueError, match="no complete Workflow trial"):
        sampler.score({"problem": "pack circles"}, sample.completion)


def test_custom_prompt_scorer_must_explicitly_declare_thread_safety(tmp_path: Path) -> None:
    def scorer(_result: WorkflowResult) -> tuple[float, str]:
        return 1.0, "ok"

    unsafe = WorkflowPromptSampler(
        _config(tmp_path),
        role_id="solver",
        inputs=[WorkflowInput(input_id="circle", problem="pack circles")],
        output_root=tmp_path / "unsafe",
        score_result=scorer,
    )
    scorer.thread_safe = True  # type: ignore[attr-defined]
    safe = WorkflowPromptSampler(
        _config(tmp_path),
        role_id="solver",
        inputs=[WorkflowInput(input_id="circle", problem="pack circles")],
        output_root=tmp_path / "safe",
        score_result=scorer,
    )

    assert unsafe.thread_safe is False
    assert unsafe.score.thread_safe is False
    assert safe.thread_safe is True
    assert safe.score.thread_safe is True


def test_parallel_identical_completions_keep_their_own_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completion collision must not exchange evidence between worker threads."""

    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.validate_composition_config",
        lambda _config: None,
    )

    def fake_run(config, *, inputs):  # noqa: ANN001, ANN202
        del inputs
        prompt = config.workflow.roles[0].system_prompt
        return [_result(0.1 if prompt == "prompt-a" else 0.9)]

    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.run_workflow",
        fake_run,
    )
    sampler = WorkflowPromptSampler(
        _config(tmp_path),
        role_id="solver",
        inputs=[WorkflowInput(input_id="circle", problem="pack circles")],
        output_root=tmp_path / "search",
    )
    sampled = Barrier(2)
    b_scored = Event()

    def evaluate(prompt: str) -> float:
        sample = sampler.sample(prompt, "pack circles")
        sampled.wait()
        if prompt == "prompt-a":
            assert b_scored.wait(timeout=5)
        score, _ = sampler.score({"problem": "pack circles"}, sample.completion)
        if prompt == "prompt-b":
            b_scored.set()
        return score

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(evaluate, "prompt-a")
        second = executor.submit(evaluate, "prompt-b")
        assert first.result(timeout=10) == 0.1
        assert second.result(timeout=10) == 0.9


def test_unscored_trial_cannot_leave_stale_feedback_for_the_next_trial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.validate_composition_config",
        lambda _config: None,
    )

    def fake_run(config, *, inputs):  # noqa: ANN001, ANN202
        del inputs
        prompt = config.workflow.roles[0].system_prompt
        return [_result(0.1 if prompt == "abandoned" else 0.9)]

    monkeypatch.setattr(
        "alphaapollo.applications.optimization.adapters.prompt.run_workflow",
        fake_run,
    )
    sampler = WorkflowPromptSampler(
        _config(tmp_path),
        role_id="solver",
        inputs=[WorkflowInput(input_id="circle", problem="pack circles")],
        output_root=tmp_path / "search",
    )

    sampler.sample("abandoned", "pack circles")
    current = sampler.sample("current", "pack circles")

    assert sampler.score({"problem": "pack circles"}, current.completion)[0] == 0.9
