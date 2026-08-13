from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

import alphaapollo.reasoning.eval.batch as batch_module
import alphaapollo.reasoning.eval.harness as harness_module
from alphaapollo.reasoning.eval.aime import AimeProblem, load_aime2024
from alphaapollo.reasoning.eval.batch import run_batch
from alphaapollo.reasoning.eval.config import (
    EvaluationConfigError,
    parse_config,
)
from alphaapollo.reasoning.eval.harness import run_aime2024
from alphaapollo.reasoning.eval.main import _max_rounds
from alphaapollo.reasoning.eval.main import main as run_eval_cli
from alphaapollo.reasoning.eval.trajectory_metrics import METRICS_REDUCER_VERSION
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.schema import TRAJECTORY_SCHEMA_VERSION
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
        "evaluation": {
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


def test_eval_uses_declared_public_dataset_and_binds_private_gold(tmp_path: Path) -> None:
    private = load_aime2024()[5]
    task_uid = hashlib.sha256(f"aime2024_30\0{private.id}".encode()).hexdigest()[:32]
    public_path = tmp_path / "public.jsonl"
    public_path.write_text(
        json.dumps(
            {
                "task_uid": task_uid,
                "split": "test",
                "statement": private.problem,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    raw = _mapping(tmp_path)
    raw["dataset"] = {
        "path": str(public_path),
        "format": "jsonl",
        "split": "test",
        "input_key": "statement",
        "id_key": "task_uid",
        "metadata_keys": [],
    }
    config = parse_config(raw)

    records = run_batch(config, workdir=tmp_path / "declared")

    assert len(records) == 1
    assert records[0].problem_id == private.id
    canonical = (
        tmp_path / "declared/no_tool/p0000/sample-000/canonical/workflow_results.jsonl"
    ).read_text(encoding="utf-8")
    assert task_uid in canonical
    assert private.gold_answer not in canonical

    public_path.write_text(
        json.dumps(
            {
                "task_uid": task_uid,
                "split": "test",
                "statement": "tampered public statement",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EvaluationConfigError, match="does not match private evaluation statement"):
        run_batch(config, workdir=tmp_path / "mismatch")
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
        "evaluation": {"conditions": ["no_tool"]},
    }
    workdir = tmp_path / "must-not-exist"

    def forbidden(*_args, **_kwargs):
        raise AssertionError("legacy config reached canonical resource composition")

    monkeypatch.setattr(batch_module, "run_workflow", forbidden)
    with pytest.raises(EvaluationConfigError, match="legacy.*unsupported"):
        run_batch(legacy, workdir=workdir, problems=[_problem()])
    assert not workdir.exists()


def test_tool_condition_fails_before_creating_matrix(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["evaluation"]["conditions"] = ["python_code"]
    config = parse_config(raw)
    workdir = tmp_path / "must-not-exist"
    with pytest.raises(EvaluationConfigError, match="#186"):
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


def test_static_dag_retry_exhaustion_is_preserved_in_eval_metrics(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["workflow"] = {
        "version": 1,
        "name": "bounded_retry",
        "roles": [
            {"id": "solver", "target": "solver", "system_prompt": "Solve."},
            {
                "id": "judge",
                "target": "judge",
                "system_prompt": "Check.",
                "verifier_type": "lean4",
            },
        ],
        "steps": [
            {"id": "draft", "kind": "agent", "role": "solver"},
            {
                "id": "verify",
                "kind": "verifier",
                "role": "judge",
                "depends_on": ["draft"],
                "candidate_from": "draft",
                "retry": {"steps": ["draft"], "max_iterations": 2},
                "output": True,
            },
        ],
        "entry_step": "draft",
        "transitions": [],
    }
    raw["verifiers"] = {"judge": {"type": "lean4", "options": {}}}
    config = parse_config(raw)
    history: list[StepResult] = []
    for iteration in range(1, 4):
        history.extend(
            (
                StepResult(
                    input_id="p0000",
                    step_id="draft",
                    role="solver",
                    iteration=iteration,
                    branch_index=0,
                    output=AgentResult(
                        task_id=f"draft-{iteration}",
                        final_text=f"candidate {iteration}",
                    ),
                ),
                StepResult(
                    input_id="p0000",
                    step_id="verify",
                    role="judge",
                    iteration=iteration,
                    branch_index=0,
                    output=VerificationResult(
                        request_id=f"verify-{iteration}",
                        verdict="fail",
                        feedback="still invalid",
                    ),
                ),
            )
        )
    final = history[-1].output
    result = WorkflowResult(
        input_id="p0000",
        workflow_name="bounded_retry",
        steps=tuple(history),
        output=final,
        selected_step_id="verify",
        selected_branch_index=0,
        status="completed",
    )

    metrics = batch_module._metrics(result, config)

    assert metrics.rounds == 3
    assert metrics.plan_mode == "graph"
    assert metrics.retries_exhausted == ("verify",)
    assert _max_rounds(config) == 3


def test_harness_does_not_transfer_intermediate_certificate_to_finalizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_config(_mapping(tmp_path))
    certified_intermediate = VerificationResult(
        request_id="verify",
        verdict="pass",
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


def test_eval_cli_reports_unknown_dataset_as_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _mapping(tmp_path)
    raw["evaluation"]["dataset"] = "unknown_benchmark"
    config_path = tmp_path / "eval.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    assert run_eval_cli(["--config", str(config_path), "--quiet"]) == 2
    captured = capsys.readouterr()
    assert "config error:" in captured.err
    assert "unknown dataset" in captured.err
    assert "Traceback" not in captured.err
