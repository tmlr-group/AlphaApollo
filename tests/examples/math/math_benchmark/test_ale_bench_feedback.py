"""State and workflow tests for iterative ALE-Bench evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from alphaapollo.workflows.config import load_workflow_config, read_config_mapping
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.records import Workflow, WorkflowInput
from examples.math.ale_bench.feedback_verifier import AleBenchFeedbackVerifier
from examples.math.ale_bench.run_iterative import configured_run

PACKAGE_ROOT = Path(__file__).resolve().parents[4] / "examples" / "math" / "ale_bench"


class ScriptedVerifier(Verifier):
    def __init__(
        self,
        results: list[dict[str, Any]],
        *,
        trust_level: int = 2,
        false_positive_risk: float = 0.0,
    ) -> None:
        self.results = list(results)
        self.candidates: list[str] = []
        self.closed = False
        self.trust_level = trust_level
        self.false_positive_risk = false_positive_risk

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        outputs = []
        for request in requests:
            self.candidates.append(request.candidate)
            configured = self.results.pop(0)
            verdict = configured.get("verdict", "pass" if configured["valid"] else "fail")
            details = {key: value for key, value in configured.items() if key != "verdict"}
            outputs.append(
                VerificationResult(
                    request_id=request.request_id,
                    verdict=verdict,
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                    feedback="official scripted result",
                    details=details,
                    trust_level=self.trust_level,
                    false_positive_risk=self.false_positive_risk,
                )
            )
        return outputs

    def close(self) -> None:
        self.closed = True


class WorkspaceRuntime(AgentRuntime):
    def __init__(self, workspace: Path, sources: list[str]) -> None:
        self.workspace = workspace
        self.sources = list(sources)
        self.calls = 0
        self.tasks: list[AgentTask] = []

    def run_batch(self, tasks: list[AgentTask] | tuple[AgentTask, ...]) -> list[AgentResult]:
        outputs = []
        for task in tasks:
            self.tasks.append(task)
            if self.sources:
                source = self.sources.pop(0)
                (self.workspace / "solution.cpp").write_text(source + "\n", encoding="utf-8")
            else:
                source = (self.workspace / "solution.cpp").read_text(encoding="utf-8").strip()
            self.calls += 1
            outputs.append(
                AgentResult(
                    task_id=task.task_id,
                    final_text=f"```cpp\n{source}\n```",
                    termination_reason="final",
                    metadata=task.metadata,
                )
            )
        return outputs


def _details(raw_score: int, *, private: bool = False) -> dict[str, Any]:
    common_score = 1700 if private else -raw_score
    return {
        "benchmark": "ale_bench",
        "task_id": "ahc017",
        "valid": True,
        "benchmark_success": True,
        "raw_score": common_score if private else raw_score,
        "score": common_score,
        "score_direction": "maximize",
        "metrics": {
            "judge_result": "ACCEPTED",
            "absolute_score": raw_score,
            "absolute_score_direction": "minimize",
            "accepted_case_count": 3,
            "case_count": 3,
            "cases": [
                {"judge_result": "ACCEPTED", "raw_score": raw_score - 5},
                {"judge_result": "ACCEPTED", "raw_score": raw_score},
                {"judge_result": "ACCEPTED", "raw_score": raw_score + 5},
            ],
        },
        "evaluation_settings": {"split": "private" if private else "public"},
    }


def _request(
    number: int,
    source: str,
    *,
    step: str,
    candidate_ref: str | None = None,
) -> VerificationRequest:
    return VerificationRequest(
        request_id=f"request-{number}",
        problem="Optimize the road repair schedule.",
        candidate=f"```cpp\n{source}\n```",
        candidate_ref=candidate_ref or f"agent-{number}",
        metadata={"task_id": "ahc017", "workflow_step_id": step},
    )


def test_feedback_loop_retains_champion_and_privately_scores_it_once(tmp_path: Path) -> None:
    public = ScriptedVerifier([_details(100), _details(80), _details(90)])
    private = ScriptedVerifier([_details(8000, private=True)])
    workspace = tmp_path / "workspace"
    versions = tmp_path / "versions"
    evidence = tmp_path / "verification.json"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=private,
        workspace=workspace,
        algorithm_versions=versions,
        round_budget=3,
        evidence_path=evidence,
    )
    sources = [
        "int main() { return 1; }",
        "int main() { return 2; }",
        "int main() { return 3; }",
    ]

    for number, source in enumerate(sources, start=1):
        (workspace / "solution.cpp").write_text(source + "\n", encoding="utf-8")
        result = verifier.verify(_request(number, source, step="evaluate"))
        assert result.details["optimization_round"] == number

    assert (workspace / "solution.cpp").read_text(encoding="utf-8").strip() == sources[2]
    assert (workspace / "best_solution.cpp").read_text(encoding="utf-8").strip() == sources[1]
    assert [record["improved"] for record in verifier.rounds] == [True, True, False]
    assert public.candidates == sources

    final = verifier.verify(_request(4, sources[1], step="finish", candidate_ref="agent-2"))

    assert final.verdict == "pass"
    assert final.details["score"] == 1700
    assert final.details["best_round"] == 2
    assert final.details["optimization_rounds"] == 3
    assert private.candidates == [f"```cpp\n{sources[1]}\n```"]
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    assert payload["best_round"] == 2
    assert payload["final"]["final_evaluation"]["evaluation_settings"]["split"] == "private"
    assert sorted(path.name for path in versions.iterdir()) == [
        "round-01.cpp",
        "round-02.cpp",
        "round-03.cpp",
    ]
    assert sorted(path.name for path in (workspace / "history").iterdir()) == [
        "round-01.cpp",
        "round-02.cpp",
        "round-03.cpp",
    ]
    public_history = json.loads((workspace / "evaluation_history.json").read_text(encoding="utf-8"))
    assert len(public_history["rounds"]) == 3
    assert public_history["best_candidate_ref"] == "agent-2"
    verifier.close()
    assert public.closed is True
    assert private.closed is True


def test_native_workflow_runs_four_public_rounds_then_one_private_round(tmp_path: Path) -> None:
    sources = [
        "int main() { return 1; }",
        "int main() { return 2; }",
        "int main() { return 3; }",
        "int main() { return 4; }",
    ]
    public = ScriptedVerifier([_details(100), _details(80), _details(90), _details(95)])
    private = ScriptedVerifier([_details(7000, private=True)])
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=private,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=4,
    )
    runtime = WorkspaceRuntime(workspace, sources)
    workflow = Workflow.from_config(load_workflow_config(PACKAGE_ROOT / "workflow_iterative.yaml"))
    result = WorkflowExecutor(
        workflow,
        runtimes={"solver": runtime},
        verifiers={"ale_bench_feedback_verifier": verifier},
    ).run(
        WorkflowInput(
            input_id="ahc017",
            problem="Optimize the fixture.",
            metadata={"task_id": "ahc017"},
        )
    )

    assert [step.step_id for step in result.steps] == [
        "propose",
        "evaluate",
        "revise",
        "evaluate",
        "revise",
        "evaluate",
        "revise",
        "evaluate",
        "finish",
    ]
    assert result.status == "completed"
    assert result.output is not None
    assert result.output.details["best_round"] == 2
    assert result.output.candidate == f"```cpp\n{sources[1]}\n```"
    assert result.output.candidate_ref == "ahc017:branch-0:revise:iteration-1"
    assert runtime.calls == 4
    assert private.candidates == [f"```cpp\n{sources[1]}\n```"]
    assert (workspace / "solution.cpp").read_text(encoding="utf-8").strip() == sources[3]
    assert all("Optimize the fixture." in task.prompt for task in runtime.tasks)
    assert all('"task_id": "ahc017"' in task.prompt for task in runtime.tasks)
    first, second, third, fourth = runtime.tasks
    assert first.system.startswith("You are the algorithm engineer")
    assert "Later rounds resume the same Codex conversation" in first.system
    assert all(task.tools == () for task in runtime.tasks)
    assert "Public optimization round 1." in first.prompt
    assert "ALE-Bench public evaluation round" not in first.prompt
    assert "ALE-Bench public evaluation round 1:" in second.prompt
    assert "Current official raw score: 100." in second.prompt
    assert "This candidate is the new retained champion." in second.prompt
    assert "ALE-Bench public evaluation round 2:" in third.prompt
    assert "Current official raw score: 80." in third.prompt
    assert "ALE-Bench public evaluation round 3:" in fourth.prompt
    assert "This candidate did not beat retained round 2" in fourth.prompt
    assert "ALE-Bench public evaluation round 1:" not in fourth.prompt
    assert all("Private evaluation of retained round" not in task.prompt for task in runtime.tasks)
    assert all(task.metadata["environment_user_prompt"] == task.prompt for task in runtime.tasks)
    assert all("int main()" not in task.prompt for task in runtime.tasks)
    assert (workspace / "best_solution.cpp").read_text(encoding="utf-8").strip() == sources[1]
    public_history = json.loads((workspace / "evaluation_history.json").read_text(encoding="utf-8"))
    assert public_history["best_round"] == 2
    assert len(public_history["rounds"]) == 4


def test_response_file_mismatch_is_rejected_without_calling_official_judge(
    tmp_path: Path,
) -> None:
    public = ScriptedVerifier([_details(100)])
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=None,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
    )
    file_source = "int main() { return 1; }"
    (workspace / "solution.cpp").write_text(file_source, encoding="utf-8")

    result = verifier.verify(_request(1, "int main() { return 2; }", step="evaluate"))

    assert result.verdict == "fail"
    assert result.details["response_matches_file"] is False
    assert public.candidates == []
    assert "does not match" in result.feedback


def test_feedback_wrapper_does_not_upgrade_official_trust(tmp_path: Path) -> None:
    public = ScriptedVerifier(
        [_details(100)],
        trust_level=0,
        false_positive_risk=1.0,
    )
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=None,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
    )
    source = "int main() { return 0; }"
    (workspace / "solution.cpp").write_text(source, encoding="utf-8")

    evaluated = verifier.verify(_request(1, source, step="evaluate"))
    final = verifier.verify(_request(2, source, step="finish", candidate_ref="agent-1"))

    assert (evaluated.trust_level, evaluated.false_positive_risk) == (0, 1.0)
    assert (final.trust_level, final.false_positive_risk) == (0, 1.0)


def test_finish_rejects_a_request_that_does_not_identify_the_champion(tmp_path: Path) -> None:
    public = ScriptedVerifier([_details(100)])
    private = ScriptedVerifier([_details(8000, private=True)])
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=private,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
    )
    champion = "int main() { return 1; }"
    (workspace / "solution.cpp").write_text(champion, encoding="utf-8")
    verifier.verify(_request(1, champion, step="evaluate"))

    result = verifier.verify(_request(2, "int main() { return 9; }", step="finish"))

    assert result.verdict == "fail"
    assert result.details["finalization_error"]
    assert private.candidates == []


def test_public_inconclusive_verdict_is_not_changed_to_candidate_failure(tmp_path: Path) -> None:
    interrupted = _details(0)
    interrupted.update(
        verdict="inconclusive",
        valid=False,
        benchmark_success=False,
        raw_score=None,
        score=None,
    )
    public = ScriptedVerifier([interrupted])
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=None,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
    )
    source = "int main() { return 0; }"
    (workspace / "solution.cpp").write_text(source, encoding="utf-8")

    result = verifier.verify(_request(1, source, step="evaluate"))
    final = verifier.verify(_request(2, source, step="finish", candidate_ref="agent-1"))

    assert result.verdict == "inconclusive"
    assert "inconclusive" in result.feedback
    assert final.verdict == "inconclusive"
    assert final.details["best_public"] is None
    assert final.details["final_evaluation"]["verdict"] == "inconclusive"
    assert final.details["final_evaluation"]["evaluation_mode"] == (
        "public_inconclusive_no_champion"
    )
    assert "every official public evaluation was inconclusive" in final.feedback


def test_private_inconclusive_verdict_is_preserved_at_finish(tmp_path: Path) -> None:
    interrupted = _details(0, private=True)
    interrupted.update(
        verdict="inconclusive",
        valid=False,
        benchmark_success=False,
        raw_score=None,
        score=None,
    )
    public = ScriptedVerifier([_details(100)])
    private = ScriptedVerifier([interrupted])
    workspace = tmp_path / "workspace"
    verifier = AleBenchFeedbackVerifier(
        public_verifier=public,
        private_verifier=private,
        workspace=workspace,
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
    )
    source = "int main() { return 0; }"
    (workspace / "solution.cpp").write_text(source, encoding="utf-8")
    verifier.verify(_request(1, source, step="evaluate"))

    result = verifier.verify(_request(2, source, step="finish", candidate_ref="agent-1"))

    assert result.verdict == "inconclusive"
    assert private.candidates == [f"```cpp\n{source}\n```"]


def test_iterative_recipe_is_a_bounded_native_workflow() -> None:
    workflow = load_workflow_config(PACKAGE_ROOT / "workflow_iterative.yaml")
    assert workflow.name == "ale_bench_public_feedback_loop"
    assert {step.id for step in workflow.steps} == {
        "propose",
        "evaluate",
        "revise",
        "finish",
    }
    revision = next(
        edge
        for edge in workflow.transitions
        if edge.source == "evaluate" and edge.target == "revise"
    )
    assert revision.max_iterations == 3
    finish_step = next(step for step in workflow.steps if step.id == "finish")
    assert finish_step.kind == "verifier"
    assert finish_step.output is True

    config = read_config_mapping(PACKAGE_ROOT / "config_iterative.yaml")
    runtime = config["runtimes"]["solver"]["options"]
    verifier = config["verifiers"]["ale_bench_feedback_verifier"]["options"]
    assert runtime["reuse_workspace"] is True
    assert runtime["reuse_session"] is True
    assert runtime["concurrency"] == 1
    assert verifier["name"] == "math.ale_bench"
    assert verifier["config"]["mode"] == "iterative"
    assert verifier["config"]["upstream_root"] == "examples/math/ale_bench/upstream"
    assert verifier["config"]["n_public_cases"] == 5
    assert verifier["config"]["private_final"] is True


def test_one_round_recipe_omits_the_revision_path(tmp_path: Path) -> None:
    config = configured_run(
        task_id="ahc017",
        upstream_root=tmp_path / "upstream",
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        model="model",
        round_budget=1,
        n_public_cases=1,
        lite_version=False,
        judge_version="202301",
        num_workers=1,
        reuse_containers=False,
        private_final=False,
        keep_workspace=True,
        agent_timeout_s=30.0,
    )

    assert [step.id for step in config.workflow.steps] == ["propose", "evaluate", "finish"]
    assert [(edge.source, edge.target) for edge in config.workflow.transitions] == [
        ("propose", "evaluate"),
        ("evaluate", "finish"),
    ]
