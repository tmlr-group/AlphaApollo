from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import alphaapollo.workflows.evaluation.batch as batch_module
import alphaapollo.workflows.evaluation.harness as harness_module
import alphaapollo.workflows.main as workflow_main
from alphaapollo.common.trajectory.schemas import TRAJECTORY_SCHEMA_VERSION
from alphaapollo.data_preprocess import read_records
from alphaapollo.data_preprocess.prepare_aime import prepare as prepare_aime
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.ensemble import select_result
from alphaapollo.workflows.evaluation.aime import AimeProblem
from alphaapollo.workflows.evaluation.batch import run_batch
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    parse_config,
)
from alphaapollo.workflows.evaluation.harness import run_aime2024
from alphaapollo.workflows.evaluation.main import _max_rounds
from alphaapollo.workflows.evaluation.main import main as run_eval_cli
from alphaapollo.workflows.evaluation.trajectory_metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_REDUCER_VERSION,
    materialize_trajectory_metrics,
)
from alphaapollo.workflows.workflow import StepResult, WorkflowResult


def test_eval_execution_modules_do_not_import_the_legacy_stack() -> None:
    package = Path(batch_module.__file__).parent
    forbidden = tuple(
        f"alphaapollo.reasoning.{name}"
        for name in ("workflows", "runtimes", "loop", "session", "solver", "verifier")
    )
    violations: list[str] = []
    for name in ("batch.py", "config.py", "harness.py", "main.py"):
        tree = ast.parse((package / name).read_text(encoding="utf-8"))
        imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports.extend(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )
        violations.extend(
            f"{name}: {module}"
            for module in imports
            if any(module == root or module.startswith(f"{root}.") for root in forbidden)
        )
    assert violations == []


def _problem(problem_id: str = "p", *, gold: str = "917") -> AimeProblem:
    return AimeProblem(
        id=problem_id,
        problem=f"Public problem {problem_id}: compute one plus one.",
        gold_answer=gold,
        year="2024",
        url="",
    )


def _mapping(tmp_path: Path, *, k: int = 1, concurrency: int = 1) -> dict:
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "eval_test",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Solve the public problem.",
                }
            ],
            "steps": [
                {
                    "id": "solve",
                    "kind": "agent",
                    "role": "solver",
                    "output": True,
                }
            ],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {"path": str(tmp_path / "unused.jsonl")},
        "runtimes": {
            "solver": {
                "type": "alphaapollo",
                "options": {
                    "backend": {
                        "type": "fake",
                        "options": {"text": "The final answer is 2"},
                    },
                    "model": "offline",
                    "sampling": {"temperature": 0.0, "max_tokens": 32},
                    "max_turns": 1,
                },
            }
        },
        "verifiers": {},
        "environment": {"type": "text_only", "options": {}},
        "output": {"directory": str(tmp_path / "configured")},
        "matrix": {
            "dataset": "aime2024_30",
            "conditions": ["no_tool"],
            "k": k,
            "concurrency": concurrency,
        },
    }


def test_canonical_batch_preserves_result_and_trajectory_metrics_contract(
    tmp_path: Path,
) -> None:
    config = parse_config(_mapping(tmp_path))
    records = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])

    assert len(records) == 1
    record = records[0]
    assert record.resumed is False
    assert record.prompt_tokens > 0
    assert record.completion_tokens > 0
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["result_schema_version"] == 1
    assert result["trajectory_schema_version"] == TRAJECTORY_SCHEMA_VERSION
    assert result["metrics_reducer_version"] == METRICS_REDUCER_VERSION
    assert result["metrics_evidence_status"] == "complete"
    assert result["prompt_tokens"] == record.prompt_tokens

    trajectory = Path(record.trajectory_location).read_text(encoding="utf-8")
    canonical = (result_path.parent / "canonical/workflow_results.jsonl").read_text(
        encoding="utf-8"
    )
    assert "917" not in trajectory
    assert "917" not in canonical
    assert result["gold_answer"] == "917"

    resumed = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    assert resumed[0].resumed is True


def test_fresh_batch_returns_partial_usage_evidence_in_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = workflow_main._FakeBackend._generate_one

    def without_usage(self, request):  # noqa: ANN001, ANN202 - private test seam
        return replace(original(self, request), usage={})

    monkeypatch.setattr(workflow_main._FakeBackend, "_generate_one", without_usage)
    config = parse_config(_mapping(tmp_path))

    record = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])[0]
    persisted = json.loads(
        (tmp_path / "run/no_tool/p0000/sample-000/result.json").read_text(encoding="utf-8")
    )

    assert record.prompt_tokens == record.completion_tokens == 0
    assert record.metrics_evidence_status == "partial"
    assert record.metrics_evidence_gaps
    assert persisted["metrics_evidence_status"] == record.metrics_evidence_status
    assert persisted["metrics_evidence_gaps"] == list(record.metrics_evidence_gaps)


@pytest.mark.parametrize(
    ("usage", "expected_status", "expected_prompt", "has_gap"),
    [
        (
            {"prompt_tokens": 0, "completion_tokens": 0},
            "complete",
            0,
            False,
        ),
        ({}, "partial", 0, True),
        (
            {"prompt_tokens": "unknown", "completion_tokens": 2},
            "partial",
            0,
            True,
        ),
    ],
)
def test_canonical_usage_projection_distinguishes_zero_from_missing_or_invalid(
    tmp_path: Path,
    usage: dict[str, object],
    expected_status: str,
    expected_prompt: int,
    has_gap: bool,
) -> None:
    transition = SimpleNamespace(
        observation="",
        reward=0.0,
        done=True,
        termination_reason="model_output",
        metadata={},
    )
    turn = AgentTurn(
        index=0,
        generation_request=object(),
        generation_response=SimpleNamespace(usage=usage),
        environment_transition=transition,
    )
    agent = AgentResult(
        task_id="usage:solve:1:0",
        final_text="The final answer is 2",
        turns=(turn,),
    )
    outcome = WorkflowResult(
        input_id="usage",
        workflow_name="usage-evidence",
        steps=(
            StepResult(
                input_id="usage",
                step_id="solve",
                role="solver",
                iteration=1,
                branch_index=0,
                output=agent,
            ),
        ),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )
    trajectory = tmp_path / "usage.jsonl"

    batch_module._write_trajectory_projection(outcome, trajectory, session_id="usage")
    materialized = materialize_trajectory_metrics({}, trajectory, status=METRICS_EVIDENCE_COMPLETE)

    assert materialized["prompt_tokens"] == expected_prompt
    assert materialized["metrics_evidence_status"] == expected_status
    assert ("metrics_evidence_gaps" in materialized) is has_gap


@pytest.mark.parametrize(
    "agent_result",
    [
        None,
        AgentResult(
            task_id="verifier-agent",
            final_text='{"verdict":"pass","feedback":"accepted"}',
        ),
    ],
)
def test_eval_scores_bound_candidate_from_any_terminal_verifier(
    agent_result: AgentResult | None,
) -> None:
    result = VerificationResult(
        request_id="verify",
        verdict="pass",
        candidate="Reasoning. The final answer is 42",
        agent_result=agent_result,
    )

    assert batch_module._output_text(result) == result.candidate
    assert harness_module._output_text(result) == result.candidate


def test_batch_propagates_only_verdict_bound_to_final_agent_output(tmp_path: Path) -> None:
    config = parse_config(_mapping(tmp_path))
    verified = AgentResult(task_id="draft", final_text="The final answer is 42")
    verification = VerificationResult(
        request_id="verify",
        verdict="pass",
        candidate=verified.final_text,
        candidate_ref=verified.task_id,
    )
    finalizer = AgentResult(task_id="final", final_text="The final answer is 917")
    copied_finalizer = AgentResult(task_id="final-copy", final_text=verified.final_text)
    rewritten_source = AgentResult(task_id=verified.task_id, final_text=finalizer.final_text)

    def outcome(output: AgentResult) -> WorkflowResult:
        return WorkflowResult(
            input_id="p0000",
            workflow_name="binding-test",
            steps=(
                StepResult("p0000", "draft", "solver", 1, 0, verified),
                StepResult("p0000", "verify", "verifier", 1, 0, verification),
                StepResult("p0000", "final", "finalizer", 1, 0, output),
            ),
            output=output,
            selected_step_id="final",
            selected_branch_index=0,
            status="completed",
        )

    rewritten = batch_module._metrics(outcome(finalizer), config)
    copied = batch_module._metrics(outcome(copied_finalizer), config)
    changed_candidate = batch_module._metrics(outcome(rewritten_source), config)
    bound = batch_module._metrics(
        WorkflowResult(
            input_id="p0000",
            workflow_name="binding-test",
            steps=(
                StepResult("p0000", "draft", "solver", 1, 0, verified),
                StepResult("p0000", "verify", "verifier", 1, 0, verification),
            ),
            output=verified,
            selected_step_id="draft",
            selected_branch_index=0,
            status="completed",
        ),
        config,
    )

    assert rewritten.final_answer == "917"
    assert rewritten.verdict == "inconclusive"
    assert copied.final_answer == "42"
    assert copied.verdict == "inconclusive"
    assert changed_candidate.final_answer == "917"
    assert changed_candidate.verdict == "inconclusive"
    assert bound.final_answer == "42"
    assert bound.verdict == "pass"


def test_eval_declared_answer_vote_groups_equivalent_answers_and_abstains_empty() -> None:
    outputs = (
        AgentResult(task_id="branch-0", final_text="Reasoning A. The final answer is 42"),
        AgentResult(task_id="branch-1", final_text=r"Reasoning B. \boxed{\frac{84}{2}}"),
        AgentResult(task_id="branch-2", final_text="  "),
    )
    outcome = WorkflowResult(
        input_id="vote",
        workflow_name="ensemble",
        steps=tuple(
            StepResult(
                input_id="vote",
                step_id="solve",
                role="solver",
                iteration=1,
                branch_index=index,
                output=output,
            )
            for index, output in enumerate(outputs)
        ),
        output=outputs[0],
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )

    vote = batch_module._ensemble_vote(outcome, selection_key="declared_answer")

    assert vote["winner"] == "42"
    assert vote["groups"] == [{"answer": "42", "count": 2, "branches": [0, 1]}]
    assert vote["abstained"] == [2]


def test_terminal_verifier_vote_audit_matches_candidate_selection() -> None:
    outputs = (
        VerificationResult("verify-0", "pass", "Final answer: A"),
        VerificationResult("verify-1", "pass", "Reasoning B1. Final answer: B"),
        VerificationResult("verify-2", "fail", "Reasoning B2. Final answer: B"),
    )
    selected = select_result(
        outputs,
        strategy="majority_vote",
        selection_key="declared_answer",
    )
    outcome = WorkflowResult(
        input_id="verifier-vote",
        workflow_name="ensemble",
        steps=tuple(
            StepResult(
                input_id="verifier-vote",
                step_id="verify",
                role="verifier",
                iteration=1,
                branch_index=index,
                output=output,
            )
            for index, output in enumerate(outputs)
        ),
        output=selected,
        selected_step_id="verify",
        selected_branch_index=outputs.index(selected),
        status="completed",
    )

    vote = batch_module._ensemble_vote(outcome, selection_key="declared_answer")

    assert selected is outputs[0]
    assert vote == {
        "winner": "A",
        "groups": [
            {"answer": "A", "count": 1, "branches": [0]},
            {"answer": "B", "count": 1, "branches": [1]},
        ],
        "abstained": [2],
    }


def test_eval_uses_declared_public_dataset_and_binds_private_gold(tmp_path: Path) -> None:
    source = tmp_path / "aime.jsonl"
    source.write_text(
        json.dumps({"problem_idx": 6, "problem": "What is 1 + 1?", "answer": 2}) + "\n",
        encoding="utf-8",
    )
    dataset_root = tmp_path / "prepared"
    prepared = prepare_aime(
        data_source=str(source),
        output_root=dataset_root,
        dataset_name="aime_test",
        revision=None,
        splits=("test",),
        output_format="jsonl",
    )
    public_path = prepared.public_splits["test"]
    private = read_records(prepared.private_splits["test"])[0]
    task_uid = private["task_uid"]

    raw = _mapping(tmp_path)
    raw["dataset"] = {
        "path": str(public_path),
        "format": "jsonl",
        "split": "test",
        "input_key": "statement",
        "id_key": "task_uid",
        "metadata_keys": [],
    }
    raw["evaluation"] = {
        "dataset_root": str(dataset_root),
        "source_id": "aime_test",
        "version": "v1",
    }
    config = parse_config(raw)

    records = run_batch(config, workdir=tmp_path / "declared")

    assert len(records) == 1
    assert records[0].problem_id == task_uid
    canonical = (
        tmp_path / "declared/no_tool/p0000/sample-000/canonical/workflow_results.jsonl"
    ).read_text(encoding="utf-8")
    assert task_uid in canonical

    # A public file that keeps the task_uid but carries a different statement must
    # never be scored against the prepared gold. Tampering with the prepared file
    # itself is caught earlier by the manifest digest, so the substituted file is
    # written outside the prepared build.
    substituted = tmp_path / "substituted.jsonl"
    substituted.write_text(
        json.dumps({"task_uid": task_uid, "split": "test", "statement": "a different problem"})
        + "\n",
        encoding="utf-8",
    )
    raw["dataset"]["path"] = str(substituted)
    with pytest.raises(EvaluationConfigError, match="does not match private evaluation statement"):
        run_batch(parse_config(raw), workdir=tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()


def test_resume_repairs_tampered_metrics_without_model_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))
    run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    expected = result["prompt_tokens"]
    result["prompt_tokens"] = 999_999
    result_path.write_text(json.dumps(result), encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("resume unexpectedly reran the model")

    monkeypatch.setattr(batch_module, "run_workflow", forbidden)
    resumed = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    assert resumed[0].resumed is True
    assert resumed[0].prompt_tokens == expected
    assert json.loads(result_path.read_text(encoding="utf-8"))["prompt_tokens"] == expected


@pytest.mark.parametrize(
    "legacy",
    [
        {"version": 1, "workflow": {"mode": "custom"}},
        {"version": 1, "workflow": {"preset": "ensemble", "ensemble": {"n": 5}}},
        {"version": 1, "tools": {"solver": ["python_code"]}},
        {"version": 1, "verifier": {"kind": "lean4", "lean4": {}}},
    ],
)
def test_legacy_evaluation_recipes_fail_loud(legacy: dict) -> None:
    with pytest.raises(EvaluationConfigError, match="legacy.*unsupported"):
        parse_config(legacy)


def test_legacy_mapping_is_rejected_before_workdir_or_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = {
        "version": 1,
        "solver": {"backend": "fake"},
        "verifier": {"kind": "llm_as_judge", "backend": "fake"},
        "matrix": {"conditions": ["no_tool"]},
    }
    workdir = tmp_path / "must-not-exist"

    def forbidden(*_args, **_kwargs):
        raise AssertionError("legacy config reached canonical resource composition")

    monkeypatch.setattr(batch_module, "run_workflow", forbidden)
    with pytest.raises(EvaluationConfigError, match="legacy.*unsupported"):
        run_batch(legacy, workdir=workdir, problems=[_problem()])
    assert not workdir.exists()


def test_condition_must_match_configured_workflow_resources(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["matrix"]["conditions"] = ["python_code"]
    config = parse_config(raw)
    workdir = tmp_path / "must-not-exist"
    with pytest.raises(EvaluationConfigError, match="does not match the configured Workflow"):
        run_batch(config, workdir=workdir, problems=[_problem()])
    assert not workdir.exists()


def test_shards_and_reverse_preserve_the_same_matrix(tmp_path: Path) -> None:
    config = parse_config(_mapping(tmp_path, k=2, concurrency=2))
    problems = [_problem("a"), _problem("b")]

    def cells(records):
        return {(record.problem_index, record.condition, record.seed) for record in records}

    forward = run_batch(config, workdir=tmp_path / "forward", problems=problems)
    reverse = run_batch(config, workdir=tmp_path / "reverse", problems=problems, reverse=True)
    shard_zero = run_batch(config, workdir=tmp_path / "shards", problems=problems, shard=(0, 2))
    shard_one = run_batch(config, workdir=tmp_path / "shards", problems=problems, shard=(1, 2))
    assert cells(forward) == cells(reverse)
    assert cells(shard_zero).isdisjoint(cells(shard_one))
    assert cells(shard_zero) | cells(shard_one) == cells(forward)


def test_harness_uses_canonical_batch_and_allocates_disjoint_runs(tmp_path: Path) -> None:
    config = parse_config(_mapping(tmp_path))
    first = run_aime2024(config, workdir=tmp_path / "harness", problems=[_problem()])
    second = run_aime2024(config, workdir=tmp_path / "harness", problems=[_problem()])

    assert first.n == second.n == 1
    assert first.n_certified == second.n_certified == 0
    assert (tmp_path / "harness/run-0000/p0000.jsonl").is_file()
    assert (tmp_path / "harness/run-0001/p0000.jsonl").is_file()


def test_failure_after_provider_work_is_not_materialized_as_complete_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))

    class FailedAfterOneTurn(RuntimeError):
        turns_completed = 1

    def fail_after_one_turn(*_args, **_kwargs):
        raise FailedAfterOneTurn("provider failed after one completed turn")

    monkeypatch.setattr(batch_module, "run_workflow", fail_after_one_turn)
    records = run_batch(config, workdir=tmp_path / "partial", problems=[_problem()])

    assert records[0].termination_reason == "error"
    result = json.loads(
        (tmp_path / "partial/no_tool/p0000/sample-000/result.json").read_text(encoding="utf-8")
    )
    assert result["metrics_evidence_status"] == "unavailable"
    assert result["prompt_tokens"] == result["completion_tokens"] == 0
    assert result["metrics_evidence_status"] != "complete"
    assert "FailedAfterOneTurn" in result["error"]


def test_max_rounds_uses_transition_iteration_bound(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["workflow"] = {
        "version": 1,
        "name": "bounded_transition",
        "roles": [
            {"id": "solver", "target": "solver", "system_prompt": "Solve."},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "Check.",
            },
        ],
        "steps": [
            {"id": "draft", "kind": "agent", "role": "solver"},
            {
                "id": "verify",
                "kind": "verifier",
                "role": "judge",
            },
            {
                "id": "revise",
                "kind": "agent",
                "role": "solver",
            },
            {
                "id": "final",
                "kind": "agent",
                "role": "solver",
                "output": True,
            },
        ],
        "entry_step": "draft",
        "transitions": [
            {"source": "draft", "target": "verify"},
            {"source": "verify", "target": "final", "condition": "passed"},
            {
                "source": "verify",
                "target": "revise",
                "condition": "not_passed",
                "max_iterations": 2,
            },
            {"source": "verify", "target": "final", "condition": "not_passed"},
            {"source": "revise", "target": "verify"},
        ],
    }
    raw["verifiers"] = {"judge": {"type": "lean4", "options": {}}}
    config = parse_config(raw)
    assert _max_rounds(config) == 3


def test_harness_does_not_transfer_intermediate_certificate_to_finalizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))
    certified_intermediate = VerificationResult(
        request_id="verify",
        verdict="pass",
        candidate="The final answer is 42",
        trust_level=2,
        false_positive_risk=0.0,
        witness=object(),
        certified=True,
    )
    final = AgentResult(task_id="final", final_text="The final answer is 917")
    workflow_result = WorkflowResult(
        input_id="p0000",
        workflow_name="binding-test",
        steps=(
            StepResult(
                input_id="p0000",
                step_id="verify",
                role="verifier",
                iteration=1,
                branch_index=0,
                output=certified_intermediate,
            ),
            StepResult(
                input_id="p0000",
                step_id="final",
                role="finalizer",
                iteration=1,
                branch_index=0,
                output=final,
            ),
        ),
        output=final,
        selected_step_id="final",
        selected_branch_index=0,
        status="completed",
    )
    monkeypatch.setattr(harness_module, "run_workflow", lambda *_args, **_kwargs: [workflow_result])
    monkeypatch.setattr(
        harness_module, "_write_trajectory_projection", lambda *_args, **_kwargs: None
    )

    report = run_aime2024(config, workdir=tmp_path / "binding", problems=[_problem()])

    assert report.n_correct == 1
    assert report.n_certified == 0
    assert report.false_positive_certifications == 0


def test_harness_preserves_terminal_verifier_answer_and_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))
    terminal = VerificationResult(
        request_id="verify",
        verdict="pass",
        candidate="The final answer is 917",
        candidate_ref="draft",
        trust_level=2,
        false_positive_risk=0.0,
        witness=object(),
        certified=True,
    )
    workflow_result = WorkflowResult(
        input_id="p0000",
        workflow_name="terminal-verifier",
        steps=(
            StepResult(
                input_id="p0000",
                step_id="verify",
                role="verifier",
                iteration=1,
                branch_index=0,
                output=terminal,
            ),
        ),
        output=terminal,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )
    monkeypatch.setattr(harness_module, "run_workflow", lambda *_args, **_kwargs: [workflow_result])
    monkeypatch.setattr(
        harness_module, "_write_trajectory_projection", lambda *_args, **_kwargs: None
    )

    report = run_aime2024(config, workdir=tmp_path / "terminal", problems=[_problem()])
    metrics = batch_module._metrics(workflow_result, config)

    assert report.n_correct == 1
    assert report.n_certified == 1
    assert report.n_certified_correct == 1
    assert report.results[0].outcome.final_answer == "917"
    assert metrics.final_answer == "917"
    assert metrics.verdict == "pass"


def test_eval_cli_reports_missing_prepared_dataset_as_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _mapping(tmp_path)
    config_path = tmp_path / "eval.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    assert run_eval_cli(["--config", str(config_path), "--quiet"]) == 2
    captured = capsys.readouterr()
    assert "config error:" in captured.err
    assert "requires a prepared dataset" in captured.err
    assert "Traceback" not in captured.err


def test_evaluation_block_reaches_the_run_config_through_the_eval_cli_parser() -> None:
    """Both CLIs must read one recipe the same way.

    ``evaluation`` names the prepared build that owns the private gold, and
    ``matrix`` names this runner's sweep. They previously shared one key, which
    left ``RunConfig.evaluation`` unset here and rejected the shipped examples.
    """

    config_dir = Path(__file__).parents[3] / "examples/workflows/configs"
    for name in ("vanilla", "tool", "cli"):
        path = config_dir / f"aime26_{name}.yaml"
        config = parse_config(compose_config_mapping(path), base_dir=path.parent)

        assert config.run.evaluation is not None, name
        assert config.run.evaluation.source_id == "aime2026_30"
        assert config.evaluation.conditions == ("no_tool",)


def test_matrix_keys_left_under_evaluation_name_their_new_home(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["evaluation"] = {"conditions": ["no_tool"], "k": 2}

    with pytest.raises(EvaluationConfigError, match=r"belong under a top-level 'matrix' block"):
        parse_config(raw)
