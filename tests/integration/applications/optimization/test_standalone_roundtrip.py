"""Real standalone optimizer/controller execution, replacing only model generation."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
import yaml
from alphadiana.scorer.integer import check_integer_answer
from alphahebe.optimization.lifecycle import (
    ExecutionEvidence,
    PromptOptimizationController,
    RolePromptTarget,
)

from alphaapollo.integrations.hebe.adapters.prompt import (
    ConfiguredPromptSearchMethod,
    PromptArtifactAdapter,
    WorkflowPromptSampler,
)
from alphaapollo.integrations.hebe.adapters.workflow.runtime import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
    _execution_cost,
)
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows.config import config_digest, parse_run_config
from alphaapollo.workflows.setup.runtime import _FakeBackend
from tests.integration.workflows.test_main import _run_mapping


def test_textgrad_registry_runner_workflow_collector_and_promotion(tmp_path, monkeypatch):
    pytest.importorskip("textgrad")
    raw = _run_mapping(tmp_path)
    raw["workflow"]["roles"][0]["system_prompt"] = "seed"
    config = parse_run_config(raw)
    generated = []
    original = _FakeBackend._generate_one

    def generate(backend, request):
        system = " ".join(m["content"] for m in request.messages if m["role"] == "system")
        response = replace(original(backend, request), content="55" if "better" in system else "54")
        generated.append((system, response.content))
        return response

    monkeypatch.setattr(_FakeBackend, "_generate_one", generate)

    def score_result(result):
        passed = check_integer_answer(result.output.final_text, "55") is True
        return float(passed), "Correct." if passed else "Try again."

    inputs = [WorkflowInput("sum", "What is 21 + 34?")]
    sampler = WorkflowPromptSampler(
        config,
        role_id="solver",
        inputs=inputs,
        output_root=tmp_path / "search",
        evaluator_id="diana-integer-test",
        score_result=score_result,
    )
    search = tmp_path / "search.yaml"
    search.write_text(
        yaml.safe_dump(
            {
                "alphahebe": {
                    "prompt_search": {
                        "optimizer": "textgrad",
                        "seed_text": "seed",
                        "steps": 1,
                        "batch_size": 1,
                        "endpoint": {"model": "fake-model"},
                        "budget": {"wall_time_s": 20},
                        "data": {
                            "train": [{"problem": inputs[0].problem}],
                            "val": [{"problem": inputs[0].problem}],
                        },
                    }
                }
            }
        )
    )

    class ReflectionModel:
        def propose(self, messages):
            return "<IMPROVED_VARIABLE>better</IMPROVED_VARIABLE>"

    method = ConfiguredPromptSearchMethod(
        str(search),
        target=RolePromptTarget("solver"),
        task_llm=sampler,
        reflection_llm=ReflectionModel(),
        score_fn=sampler.score,
    )
    artifacts = WorkflowArtifactAdapter(config)

    def evidence(candidate_id, artifact_digest, config, results, *, evaluator_id, wall_seconds):
        scores = [score_result(result)[0] for result in results]
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="complete",
            artifact_digest=artifact_digest,
            execution_digest=config_digest(config),
            evaluator_digest=sha256(evaluator_id.encode()).hexdigest(),
            score=sum(scores) / len(scores),
            trajectory_refs=tuple(ref for result in results for ref in result.trajectory_refs),
            trajectory_path=str(config.output.directory / "trajectories.jsonl"),
            cost=_execution_cost(results, wall_seconds=wall_seconds),
        )

    collector = WorkflowEvidenceCollector(
        artifacts,
        config,
        inputs=inputs,
        output_root=tmp_path / "promotion",
        evaluator_id="diana-integer-test",
        evidence_builder=evidence,
    )
    result = PromptOptimizationController(
        method, PromptArtifactAdapter(artifacts), promotion_collector=collector
    ).run(artifacts.seed_version)
    assert result.selected == "candidate"
    assert artifacts.read_prompt(result.selected_version, method.target) == "better"
    assert result.incumbent.score == 0 and result.candidate.score == 1
    assert result.proposal.search_record["calls"]["task"] == 3
    assert result.proposal.search_record["calls"]["reflection"] > 0
    assert result.proposal.search_record["workflow_execution_cost"]["model_calls"] == 3
    assert len(generated) == 5
    trajectories = list(tmp_path.glob("**/trajectories.jsonl"))
    assert len(trajectories) == 5
    assert all(json.loads(path.read_text())["turns"] for path in trajectories)
