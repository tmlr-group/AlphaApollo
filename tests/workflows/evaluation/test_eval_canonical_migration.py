from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import alphaapollo.workflows.evaluation.run.cell as cell_module
import alphaapollo.workflows.evaluation.run.projection as projection_module
import alphaapollo.workflows.main as workflow_main
from alphaapollo.common.grader import get_grader
from alphaapollo.common.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_REDUCER_VERSION,
    materialize_trajectory_metrics,
)
from alphaapollo.common.trajectory.schemas import TRAJECTORY_SCHEMA_VERSION
from alphaapollo.data_preprocess import read_records
from alphaapollo.data_preprocess.prepare_aime import prepare as prepare_aime
from alphaapollo.reasoning.runtime import AgentResult, AgentTurn
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.ensemble import select_result
from alphaapollo.workflows.evaluation.cli import main as run_eval_cli
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    parse_config,
)
from alphaapollo.workflows.evaluation.report import build_report
from alphaapollo.workflows.evaluation.report.context import _max_rounds
from alphaapollo.workflows.evaluation.run.record import RunRecord
from alphaapollo.workflows.evaluation.run.runner import run_batch
from alphaapollo.workflows.evaluation.task import AimeProblem
from alphaapollo.workflows.workflow import StepResult, WorkflowResult


def test_eval_execution_modules_do_not_import_the_legacy_stack() -> None:
    package = Path(cell_module.__file__).parents[1]
    forbidden = tuple(
        f"alphaapollo.reasoning.{name}"
        for name in ("workflows", "runtimes", "loop", "session", "solver", "verifier")
    )
    violations: list[str] = []
    modules = ("plan.py", "config.py", "cli.py", "run/cell.py", "run/record.py", "run/runner.py")
    for name in modules:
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

    projection_module.write_trajectory_projection(outcome, trajectory, session_id="usage")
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

    assert cell_module._output_text(result) == result.candidate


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

    rewritten = cell_module._metrics(outcome(finalizer), config)
    copied = cell_module._metrics(outcome(copied_finalizer), config)
    changed_candidate = cell_module._metrics(outcome(rewritten_source), config)
    bound = cell_module._metrics(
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

    vote = cell_module._ensemble_vote(
        outcome,
        selection_key="declared_answer",
        extract=get_grader("integer_answer").extract,
    )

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

    vote = cell_module._ensemble_vote(
        outcome,
        selection_key="declared_answer",
        extract=get_grader("integer_answer").extract,
    )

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

    monkeypatch.setattr(cell_module, "run_workflow", forbidden)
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

    monkeypatch.setattr(cell_module, "run_workflow", forbidden)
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


def test_failure_after_provider_work_is_not_materialized_as_complete_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))

    class FailedAfterOneTurn(RuntimeError):
        turns_completed = 1

    def fail_after_one_turn(*_args, **_kwargs):
        raise FailedAfterOneTurn("provider failed after one completed turn")

    monkeypatch.setattr(cell_module, "run_workflow", fail_after_one_turn)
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

    config_dir = Path(__file__).parents[3] / "examples/aime/configs"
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


def test_certification_is_recorded_separately_from_the_verdict(tmp_path: Path) -> None:
    """A passing verdict is weaker than a certification.

    Only certification claims the answer was proven, so the two are recorded as
    distinct fields; collapsing them would hide verifier false positives.
    """

    config = parse_config(_mapping(tmp_path))
    answer = AgentResult(task_id="draft", final_text="The final answer is 42")

    def outcome(certified: bool) -> WorkflowResult:
        # Certification is contract-guarded: it needs a passing verdict, a
        # trusted checker, zero false-positive risk, and a witness.
        verification = VerificationResult(
            request_id="verify",
            verdict="pass",
            candidate=answer.final_text,
            candidate_ref=answer.task_id,
            trust_level=2 if certified else 0,
            false_positive_risk=0.0 if certified else 1.0,
            witness=object() if certified else None,
            certified=certified,
        )
        return WorkflowResult(
            input_id="p0000",
            workflow_name="certification-test",
            steps=(
                StepResult("p0000", "draft", "solver", 1, 0, answer),
                StepResult("p0000", "verify", "verifier", 1, 0, verification),
            ),
            output=answer,
            selected_step_id="draft",
            selected_branch_index=0,
            status="completed",
        )

    uncertified = cell_module._metrics(outcome(False), config)
    certified = cell_module._metrics(outcome(True), config)

    assert uncertified.verdict == certified.verdict == "pass"
    assert uncertified.certified is False
    assert certified.certified is True


def test_report_counts_certified_answers_that_score_wrong() -> None:
    """A verifier that certifies a wrong answer must be visible in the report.

    This is the failure the benchmark most needs to surface; without its own
    counter it reads as ordinary model error.
    """

    def record(problem_id: str, *, certified: bool, correct: bool | None) -> RunRecord:
        return RunRecord(
            problem_id=problem_id,
            problem_index=0,
            condition="no_tool",
            seed=0,
            final_answer="42",
            correct=correct,
            verdict="pass",
            certified=certified,
            rounds=1,
            termination_reason="model_output",
            solver_tool_calls=0,
            verifier_tool_calls=0,
            solver_tool_failures=0,
            verifier_tool_failures=0,
            prompt_tokens=1,
            completion_tokens=1,
            wall_seconds=0.0,
            trajectory_location="traj.jsonl",
            resumed=False,
        )

    report = build_report(
        [
            record("p0", certified=True, correct=True),
            record("p1", certified=True, correct=False),
            record("p2", certified=True, correct=None),
            record("p3", certified=False, correct=False),
        ],
        model="m",
        config_digest="d",
        seed_base=0,
        k=1,
        code_sha="sha",
        decoding={},
    )
    summary = report["conditions"]["no_tool"]

    assert summary["n_certified"] == 3
    assert summary["n_certified_correct"] == 1
    # Unscoreable-but-certified counts too: it was claimed proven and was not.
    assert summary["n_false_positive_certifications"] == 2


def test_evaluation_refuses_an_environment_that_grades_in_loop(tmp_path: Path) -> None:
    """Gold must never reach the process running the model during evaluation.

    Accepting the option and quietly withholding gold would be worse: the config
    would read as honoured while doing nothing.
    """

    raw = _mapping(tmp_path)
    raw["environment"] = {"type": "default", "options": {"grader_id": "integer_answer"}}

    with pytest.raises(EvaluationConfigError, match="grades inside the episode"):
        parse_config(raw)


def test_evaluation_accepts_an_environment_without_in_loop_grading(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["environment"] = {"type": "default", "options": {"max_steps": 4}}

    assert parse_config(raw).run.environment.options["max_steps"] == 4


def test_the_eval_cli_composes_the_same_recipes_as_the_workflow_cli() -> None:
    """Both CLIs must accept the shipped examples.

    The examples are built from packaged Hydra groups via `defaults:`. Reading
    the file raw leaves that key in place and `parse_run_config` rejects it, so
    the evaluation CLI silently could not run any example config while the
    workflow CLI could.
    """

    import inspect

    from alphaapollo.workflows.evaluation import cli

    source = inspect.getsource(cli.main)
    assert "compose_config_mapping" in source
    assert "read_config_mapping(" not in source

    config_dir = Path(__file__).parents[3] / "examples/aime/configs"
    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(config_dir / f"aime26_{name}.yaml")
        assert "defaults" not in raw, name
        parse_config(raw, base_dir=config_dir)
