from __future__ import annotations

import ast
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphadiana.data_preprocess import read_records
from alphadiana.data_preprocess.prepare_aime import prepare as prepare_aime

import alphaapollo.records.workflow as records_module
import alphaapollo.workflows.data as projection_module
import alphaapollo.workflows.scoring as cell_module
import alphaapollo.workflows.setup.composition as workflow_resources
import alphaapollo.workflows.setup.runtime as runtime_resources
from alphaapollo.reasoning.agents import AgentResult, AgentTurn
from alphaapollo.reasoning.agents.model import ToolCall
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.reasoning.verification.answers import get_grader
from alphaapollo.records.trajectory.events import TRAJECTORY_SCHEMA_VERSION
from alphaapollo.records.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_REDUCER_VERSION,
    materialize_trajectory_metrics,
    reduce_trajectory_evidence,
)
from alphaapollo.records.workflow import (
    RunRecord,
    ScoredTask,
    StepResult,
    WorkflowInput,
    WorkflowResult,
    load_run_record,
)
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    compose_config_mapping,
    execution_label,
    load_workflow_config,
    parse_run_config,
)
from alphaapollo.workflows.main import main as run_cli
from alphaapollo.workflows.report import _max_rounds, build_report, format_report_markdown
from alphaapollo.workflows.run import run, run_batch
from alphaapollo.workflows.selection import select_result


def test_repeated_run_modules_do_not_import_the_legacy_stack() -> None:
    package = Path(cell_module.__file__).parent
    forbidden = tuple(
        f"alphaapollo.reasoning.{name}"
        for name in ("workflows", "runtimes", "loop", "session", "solver", "verifier")
    )
    violations: list[str] = []
    modules = [
        package / name for name in ("config.py", "data.py", "main.py", "run.py", "scoring.py")
    ]
    modules.extend(Path(records_module.__file__).parent.rglob("*.py"))
    for path in modules:
        name = path.name
        tree = ast.parse(path.read_text(encoding="utf-8"))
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


def _problem(problem_id: str = "p", *, gold: str = "917") -> ScoredTask:
    return ScoredTask(
        id=problem_id,
        problem=f"Public problem {problem_id}: compute one plus one.",
        gold_answer=gold,
        metadata={"year": "2024"},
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
        "execution": {
            "samples": k,
            "seed": 0,
            "concurrency": concurrency,
        },
    }


def _two_step_mapping(tmp_path: Path) -> dict:
    raw = _mapping(tmp_path)
    raw["workflow"]["steps"] = [
        {"id": "draft", "kind": "agent", "role": "solver"},
        {"id": "finish", "kind": "agent", "role": "solver", "output": True},
    ]
    raw["workflow"]["entry_step"] = "draft"
    raw["workflow"]["transitions"] = [{"source": "draft", "target": "finish"}]
    return raw


def test_repeated_run_does_not_require_private_scoring_data(tmp_path: Path) -> None:
    public = tmp_path / "public.jsonl"
    public.write_text(
        json.dumps({"id": "p", "problem": "What is one plus one?"}) + "\n",
        encoding="utf-8",
    )
    raw = _mapping(tmp_path, k=2)
    raw["dataset"]["path"] = str(public)
    raw["output"]["directory"] = str(tmp_path / "run")

    report = run(parse_run_config(raw))

    summary = report["conditions"]["no_tool"]
    assert summary["n_runs"] == 2
    assert summary["n_unscoreable"] == 2
    assert summary["n_correct"] == 0


@pytest.mark.parametrize(
    "grader_id,answer,message",
    [
        ("missing_grader", "2", "unknown grader_id"),
        ("environment_success", "environment", "execution backend's success"),
    ],
)
def test_scoring_rejects_unusable_graders_before_execution(
    tmp_path, monkeypatch, grader_id, answer, message
):
    raw = _mapping(tmp_path)
    raw["scoring"] = {"dataset_root": str(tmp_path), "source_id": "private_data", "version": "v1"}
    task = SimpleNamespace(
        task_uid="p",
        statement="problem",
        answer=answer,
        extra={},
        source_uri="local",
        grader_id=grader_id,
    )
    monkeypatch.setattr(
        "alphadiana.data_preprocess.io.read_prepared", lambda *_args, **_kwargs: [task]
    )
    with pytest.raises(ConfigError, match=message):
        projection_module.align_public_inputs_with_private_gold(
            parse_run_config(raw), [WorkflowInput("p", "problem")]
        )


def test_canonical_batch_preserves_result_and_trajectory_metrics_contract(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_mapping(tmp_path))
    records = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])

    assert len(records) == 1
    record = records[0]
    assert record.resumed is False
    assert record.prompt_tokens > 0
    assert record.completion_tokens > 0
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["result_schema_version"] == 8
    assert result["trajectory_schema_version"] == TRAJECTORY_SCHEMA_VERSION
    assert result["metrics_reducer_version"] == METRICS_REDUCER_VERSION
    assert result["metrics_evidence_status"] == "complete"
    assert result["prompt_tokens"] == record.prompt_tokens

    trajectory = Path(record.trajectory_location).read_text(encoding="utf-8")
    canonical = (result_path.parent / "canonical/workflow_results.jsonl").read_text(
        encoding="utf-8"
    )
    # The gold answer must not leak into recorded text — but only as a value
    # standing on its own: timestamps, durations, token counts, and hex
    # digests routinely contain the digits as a substring, which made a plain
    # substring check flaky across runs.
    gold_leak = re.compile(r"(?<![0-9a-fA-F.])917(?![0-9a-fA-F])")
    assert not gold_leak.search(trajectory)
    assert not gold_leak.search(canonical)
    assert result["gold_answer"] == "917"

    resumed = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    assert resumed[0].resumed is True


@pytest.mark.parametrize("schema_version", [5, 7, 8])
def test_record_readers_preserve_official_verification_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema_version: int
) -> None:
    config = parse_run_config(_mapping(tmp_path))
    run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evidence = {"benchmark": "horizon_math", "score": 12, "valid": True}
    # Construct historical rows for both independently versioned branches.
    result.update(
        result_schema_version=schema_version, verification=evidence, rounds=1, verdict="pass"
    )
    result_path.write_text(json.dumps(result), encoding="utf-8")

    def unexpected_model(*args, **kwargs):
        pytest.fail("a compatible record with verification evidence must resume")

    monkeypatch.setattr(runtime_resources, "_build_runtime", unexpected_model)
    resumed = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])[0]
    loaded = load_run_record(
        result_path,
        problem_id=result["problem_id"],
        identity_digest=result["config_digest"],
        fingerprint=result["problem_fingerprint"],
    )

    assert loaded is not None
    assert resumed.resumed and loaded.resumed
    assert resumed.verification == loaded.verification == evidence
    assert resumed.to_json()["verification"] == evidence
    report = build_report([resumed], model="fake", config_digest="test", seed_base=0, k=1)
    assert report["official_summary"]["no_tool/horizon_math/p"]["best_score"] == 12


@pytest.mark.parametrize("schema_version", [4, 5, 6, 7])
def test_historical_verifier_rows_without_selected_evidence_keep_scores_unknown(
    tmp_path: Path, schema_version: int
) -> None:
    config = parse_run_config(_mapping(tmp_path))
    run_batch(config, workdir=tmp_path / "run", problems=[_problem()])
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result.update(result_schema_version=schema_version, rounds=1)
    result.pop("verification", None)
    result_path.write_text(json.dumps(result), encoding="utf-8")

    resumed = run_batch(config, workdir=tmp_path / "run", problems=[_problem()])[0]

    assert resumed.resumed is True
    assert resumed.verification is None
    report = build_report([resumed], model="fake", config_digest="test", seed_base=0, k=1)
    assert "official_verification" not in report
    assert "official_summary" not in report


def test_fresh_batch_returns_partial_usage_evidence_in_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = runtime_resources._FakeBackend._generate_one

    def without_usage(self, request):  # noqa: ANN001, ANN202 - private test seam
        return replace(original(self, request), usage={})

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", without_usage)
    config = parse_run_config(_mapping(tmp_path))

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
        (
            {"input_tokens": 11, "output_tokens": 3},
            "complete",
            11,
            False,
        ),
        (
            {"input": 13, "output": 5},
            "complete",
            13,
            False,
        ),
        (
            {"prompt_tokens": 7, "input_tokens": 8, "completion_tokens": 2},
            "partial",
            0,
            True,
        ),
        (
            {
                "input_tokens": 4,
                "cache_creation_input_tokens": 3245,
                "cache_read_input_tokens": 55095,
                "output_tokens": 145,
            },
            "complete",
            58344,
            False,
        ),
        ({"input": 4, "cacheWrite": 5, "cacheRead": 6, "output": 2}, "complete", 15, False),
        (
            {"prompt_tokens": 15, "input": 4, "cacheWrite": 5, "cacheRead": 6, "output": 2},
            "complete",
            15,
            False,
        ),
        (
            {"prompt_tokens": 4, "input": 4, "cacheWrite": 5, "cacheRead": 6, "output": 2},
            "partial",
            0,
            True,
        ),
        (
            {
                "input_tokens": 4,
                "cache_creation_input_tokens": -1,
                "cache_read_input_tokens": 5,
                "output_tokens": 2,
            },
            "partial",
            0,
            True,
        ),
        ({"input": 4, "cacheWrite": True, "cacheRead": 5, "output": 2}, "partial", 0, True),
        ({"input": 4, "cacheRead": 5, "output": 2}, "partial", 0, True),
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


def test_direct_external_tool_calls_enter_the_durable_metrics_projection(tmp_path: Path) -> None:
    failed_payload = {
        "ok": False,
        "status": "rejected",
        "tool_id": "python_execute",
        "error": {
            "stage": "catalog",
            "code": "invalid_arguments",
            "attempted": False,
        },
    }
    success_payload = {
        "ok": True,
        "tool_id": "python_execute",
        "stdout": "42925\n",
        "stderr": "",
        "exit_code": 0,
        "artifacts": [],
    }

    def external_turn(
        index: int, *, payload: dict, failed: bool, usage: dict[str, int]
    ) -> AgentTurn:
        call_id = f"item-{index}"
        return AgentTurn(
            index=index,
            generation_request=object(),
            generation_response=SimpleNamespace(
                usage=usage,
                tool_calls=(
                    ToolCall(
                        id=call_id,
                        name="alphaapollo.python_execute",
                        arguments='{"code":""}',
                    ),
                ),
            ),
            environment_transition=SimpleNamespace(
                observation="",
                reward=0.0,
                done=False,
                termination_reason=None,
                metadata={
                    "external": {
                        "synthesized": True,
                        "tool_results": 1,
                        "tool_result_events": [
                            {
                                "kind": "tool_result",
                                "content": json.dumps(payload),
                                "call_id": call_id,
                                "tool_id": "alphaapollo.python_execute",
                                "failed": failed,
                            }
                        ],
                    }
                },
            ),
        )

    agent = AgentResult(
        task_id="external-tools",
        final_text="Final answer: 42925",
        turns=(
            external_turn(0, payload=failed_payload, failed=True, usage={}),
            external_turn(
                1,
                payload=success_payload,
                failed=False,
                usage={"input_tokens": 17, "output_tokens": 3},
            ),
        ),
        metadata={"policy_source": "external_agent"},
    )
    outcome = WorkflowResult(
        input_id="external-tools",
        workflow_name="external-tool-evidence",
        steps=(StepResult("external-tools", "solve", "solver", 1, 0, agent),),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )
    trajectory = tmp_path / "external-tools.jsonl"

    projection_module.write_trajectory_projection(outcome, trajectory, session_id="external-tools")
    materialized = materialize_trajectory_metrics({}, trajectory)

    assert materialized["solver_tool_calls"] == 2
    assert materialized["solver_tool_failures"] == 1
    assert materialized["solver_python_tool_failures"] == 1
    assert materialized["solver_python_tool_repairs"] == 1
    assert materialized["prompt_tokens"] == 17
    assert materialized["completion_tokens"] == 3
    assert materialized["metrics_evidence_status"] == "complete"
    events = [json.loads(line) for line in trajectory.read_text().splitlines()]
    tool_events = [event for event in events if event["type"].startswith("Tool")]
    assert [event["type"] for event in tool_events] == ["ToolFailed", "ToolCalled"]
    assert all(event["payload"]["tool_id"] == "python_execute" for event in tool_events)


@pytest.mark.parametrize(
    ("reported", "canonical"),
    (
        ("alphaapollo.python_execute", "python_execute"),
        ("mcp__alphaapollo__python_execute", "python_execute"),
        ("python_execute", "python_execute"),
        ("reference.lookup", "reference.lookup"),
    ),
)
def test_external_tool_id_strips_only_the_alphaapollo_server_prefix(
    reported: str, canonical: str
) -> None:
    assert projection_module._external_tool_id(reported) == canonical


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
    config = parse_run_config(_mapping(tmp_path))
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


@pytest.mark.parametrize(
    ("producer_reason", "expected"),
    [("final", "verified"), ("max_turns", "max_turns")],
)
def test_a_terminal_verifier_does_not_relabel_how_the_solution_ended(
    tmp_path: Path, producer_reason: str, expected: str
) -> None:
    """`verified` describes the verifier, and the report asks about the solver.

    With a terminal verifier the last thing that runs is always a clean verifier
    call, so reading its status alone would retire the report's `max_turns` and
    `error` counters: a finalizer that exhausted its turn budget and one that
    finished cleanly would both read as `verified`.
    """

    config = parse_run_config(_mapping(tmp_path))
    finalizer = AgentResult(
        task_id="final",
        final_text="The final answer is 42",
        termination_reason=producer_reason,
    )
    certification = VerificationResult(
        request_id="certify",
        verdict="pass",
        candidate=finalizer.final_text,
        candidate_ref=finalizer.task_id,
    )

    metrics = cell_module._metrics(
        WorkflowResult(
            input_id="p0000",
            workflow_name="terminal-verifier",
            steps=(
                StepResult("p0000", "final", "finalizer", 1, 0, finalizer),
                StepResult("p0000", "certify", "verifier", 1, 0, certification),
            ),
            output=certification,
            selected_step_id="certify",
            selected_branch_index=0,
            status="completed",
        ),
        config,
    )

    assert metrics.verdict == "pass"
    assert metrics.final_answer == "42"
    assert metrics.termination_reason == expected


# A chain of thought cut off by ``max_tokens``: no ``\boxed{}``, no "the answer
# is", no trailing standalone integer. Captured shape of the live 8000-token run
# that motivated the contract below; shortened here, since only the absence of an
# answer matters, not the length.
_NO_ANSWER_OUTPUT = (
    "Let me work through this carefully. If n is even the parity argument gives a "
    "contradiction, so n must be odd. Write n = 2k + 1 and substitute back into the "
    "original relation; that yields a quadratic in k whose discriminant I still have "
    "to evaluate, and before that I should redo the case analysis, because the second "
    "branch may have been dropped prematurely. Let me redo the substitution"
)


def _clipped_turn(finish_reason: str) -> AgentTurn:
    return AgentTurn(
        index=0,
        generation_request=object(),
        generation_response=SimpleNamespace(finish_reason=finish_reason, usage={}),
        environment_transition=SimpleNamespace(
            observation="",
            reward=0.0,
            done=True,
            termination_reason="model_output",
            metadata={},
        ),
    )


def test_a_terminal_verifier_does_not_hide_that_the_scored_answer_was_cut_off(
    tmp_path: Path,
) -> None:
    """The fact belongs to the answer's producer, not to whatever ran last.

    With a terminal verifier the last thing that runs is a short, clean verifier
    reply, so reading truncation off the run's output would report ``False`` for
    a run whose finalizer was clipped mid-sentence. That is the same resolution
    ``termination_reason`` already needed, which is why both facts are read from
    one ``_scored_agent_result``.
    """

    config = parse_run_config(_mapping(tmp_path))
    clipped_finalizer = AgentResult(
        task_id="final",
        final_text="The final answer is 42, and the remaining case to check is",
        turns=(_clipped_turn("length"),),
    )
    certification = VerificationResult(
        request_id="certify",
        verdict="pass",
        candidate=clipped_finalizer.final_text,
        candidate_ref=clipped_finalizer.task_id,
        agent_result=AgentResult(
            task_id="certify-agent",
            final_text="VERDICT: PASS",
            turns=(_clipped_turn("stop"),),
        ),
    )

    metrics = cell_module._metrics(
        WorkflowResult(
            input_id="p0000",
            workflow_name="terminal-verifier",
            steps=(
                StepResult("p0000", "final", "finalizer", 1, 0, clipped_finalizer),
                StepResult("p0000", "certify", "verifier", 1, 0, certification),
            ),
            output=certification,
            selected_step_id="certify",
            selected_branch_index=0,
            status="completed",
        ),
        config,
    )

    assert metrics.output_truncated is True
    # The Environment's own verdict is untouched: it still describes a finalizer
    # that ended cleanly as far as the Environment could tell.
    assert metrics.termination_reason == "verified"
    # And the answer stated before the cut is still the scored one.
    assert metrics.final_answer == "42"


def _shipped_preset_mapping(tmp_path: Path, preset: str, *, verdict: str) -> dict:
    """Run a packaged solver preset end to end against the offline fake backend."""

    raw = _mapping(tmp_path)
    raw["workflow"] = str(
        Path(cell_module.__file__).parents[1] / "configs" / "shared" / "preset" / f"{preset}.yaml"
    )
    raw["runtimes"]["solver"]["options"]["backend"]["options"]["text"] = (
        "Reasoning complete. Final answer: <answer>\\boxed{917}</answer>"
    )
    raw["runtimes"]["verifier_runtime"] = {
        "type": "alphaapollo",
        "options": {
            "backend": {
                "type": "fake",
                "options": {"verdict": verdict, "feedback": "checked $\\sqrt{2} \\le 2$"},
            },
            "model": "offline-verifier",
            "sampling": {"temperature": 0.0, "max_tokens": 64},
            "max_turns": 1,
        },
    }
    raw["verifiers"] = {"verifier": {"type": "agent", "options": {"runtime": "verifier_runtime"}}}
    return raw


@pytest.mark.parametrize("preset", ["vanilla_reasoning", "bash_reasoning", "python_code_reasoning"])
@pytest.mark.parametrize("verdict", ["pass", "fail"])
def test_the_recorded_verdict_is_the_one_the_verifier_gave(
    tmp_path: Path, preset: str, verdict: str
) -> None:
    """Measured on `main`: 11 verifier judgments, 0 of them reached `result.json`.

    Every shipped solver preset ended on an agent finalizer, and
    `_final_output_verification` only returns a judgment bound to the selected
    output -- so the finalizer's rewrite made the binding unreachable and every
    row recorded `inconclusive`. The terminal certification step judges the
    finalizer's own text, so the binding holds by construction.

    `certified` stays `False` on purpose: `VerificationResult` only accepts a
    certificate with `trust_level >= 2`, zero false-positive risk, and a
    witness, and `AgentVerifier` supplies none of them. Passing is not
    certifying, and that invariant is what keeps the difference.
    """

    raw = _shipped_preset_mapping(tmp_path, preset, verdict=verdict)

    record = run_batch(
        parse_run_config(raw),
        workdir=tmp_path / "run",
        problems=[_problem(gold="917")],
    )[0]

    assert record.verdict == verdict
    assert record.certified is False
    assert record.unreadable_verifier_outputs == 0
    assert record.termination_reason == "verified"
    # The judged text is still the scoreable one: scoring reads the bound
    # candidate, not the verifier's own prose.
    assert record.final_answer == "917"
    assert record.correct is True
    # `pass` goes straight to the finalizer; `fail` spends both revision edges,
    # re-running `revise` once and `verify` twice.
    assert record.repeated_steps == (0 if verdict == "pass" else 3)
    assert record.rounds == (2 if verdict == "pass" else 4)


def test_an_unreadable_verifier_reply_is_recorded_apart_from_an_unsure_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`inconclusive` must not mean both "unsure" and "we could not read it".

    Six of the eleven measured judgments were discarded at parse. The record was
    honest at the data layer -- `feedback` and `details.parse_error` said so --
    but nothing a reader sees distinguished them from a model that deliberated
    and declined to decide.
    """

    raw = _shipped_preset_mapping(tmp_path, "vanilla_reasoning", verdict="pass")
    unreadable = "The verifier's considered opinion is that $\\sqrt{2} \\le 2$."
    # Answer the verifier prompt with prose instead of the format it demanded.
    original_generate_one = runtime_resources._FakeBackend._generate_one

    def unparseable_verifier_reply(backend: object, request: object):  # noqa: ANN001, ANN202
        response = original_generate_one(backend, request)
        if "VERDICT:" not in response.content:
            return response
        return replace(response, content=unreadable)

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", unparseable_verifier_reply)
    record = run_batch(
        parse_run_config(raw),
        workdir=tmp_path / "run",
        problems=[_problem(gold="917")],
    )[0]

    assert record.verdict == "inconclusive"
    assert record.unreadable_verifier_outputs == record.rounds > 0

    report = build_report(
        [record],
        model="offline",
        config_digest="digest",
        seed_base=0,
        k=1,
    )
    verifier_summary = report["conditions"][record.condition]["verifier"]

    assert verifier_summary["verdict_counts"] == {"INCONCLUSIVE": 1}
    assert verifier_summary["n_unreadable_verifier_outputs"] == record.rounds
    assert verifier_summary["n_runs_with_unreadable_verifier_output"] == 1
    assert "unreadable verifier outputs" in format_report_markdown(report)


def _no_answer_config(tmp_path: Path) -> RunConfig:
    raw = _mapping(tmp_path)
    raw["runtimes"]["solver"]["options"]["backend"]["options"]["text"] = _NO_ANSWER_OUTPUT
    return parse_run_config(raw)


@pytest.mark.parametrize(
    ("grader_id", "gold"),
    [
        ("integer_answer", "204"),
        ("math_expression", r"\frac{3}{4}"),
        ("exact_match", "204"),
    ],
)
def test_output_with_no_extractable_answer_is_unscoreable_under_every_grader(
    tmp_path: Path,
    grader_id: str,
    gold: str,
) -> None:
    """ "No answer" must not be recorded as "wrong answer" under any grader.

    ``final_answer`` used to fall back to the entire model output when extraction
    found nothing, and the graders then split on it: ``exact_match`` and
    ``math_expression`` returned ``False`` for a whole transcript while
    ``integer_answer`` returned ``None``. One failure was therefore classified two
    ways according to the dataset's ``grader_id``, which does not carry that
    distinction. ``None`` reaches every shipped grader's unscoreable branch.
    """

    config = _no_answer_config(tmp_path)
    task = ScoredTask(id="p", problem="Find n.", gold_answer=gold, grader_id=grader_id)

    record = run_batch(config, workdir=tmp_path / "run", problems=[task])[0]
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))

    assert record.final_answer is None
    assert record.correct is None
    assert result["final_answer"] is None
    assert result["correct"] is None
    # The transcript is the evidence for why extraction found nothing, so removing
    # it from the graded field must not remove it from the run. ``traj.jsonl`` is a
    # token/tool ledger and has never carried the text; the canonical projection
    # written beside ``result.json`` does, and stays the one place it lives.
    assert _NO_ANSWER_OUTPUT not in Path(record.trajectory_location).read_text(encoding="utf-8")
    canonical = result_path.parent / "canonical/workflow_results.jsonl"
    assert _NO_ANSWER_OUTPUT in canonical.read_text(encoding="utf-8")


def test_report_counts_an_unextractable_answer_as_unscoreable_not_incorrect(
    tmp_path: Path,
) -> None:
    # ``exact_match`` is one of the two graders that used to score the transcript
    # ``False``, so this cell landed in neither the unscoreable column nor the
    # typed-failure column -- it silently depressed pass@1 as a wrong answer.
    config = _no_answer_config(tmp_path)
    task = ScoredTask(id="p", problem="Find n.", gold_answer="204", grader_id="exact_match")

    records = run_batch(config, workdir=tmp_path / "run", problems=[task])
    report = build_report(records, model="offline", config_digest="d", seed_base=0, k=1)
    summary = report["conditions"]["no_tool"]

    assert summary["n_runs"] == 1
    assert summary["n_correct"] == 0
    assert summary["n_unscoreable"] == 1
    # Not a typed failure either: the cell ran to completion and produced output.
    assert summary["n_error_runs"] == 0
    # First ``| no_tool`` row is the per-condition table:
    # condition | pass@1 | pass@k | problems | correct | unscoreable | ...
    row = next(
        line
        for line in format_report_markdown(report).splitlines()
        if line.startswith("| no_tool ")
    ).split("|")
    assert row[5].strip() == "0"
    assert row[6].strip() == "1"


def _clip_every_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the offline fake backend answer with ``finish_reason: length``.

    The fake backend has no knob for this and must not grow one: a decoding
    detail that only tests set would read as configuration while changing
    nothing in any shipped run. Patching the one response it builds keeps the
    rest of the run -- content, usage, identity checks -- exactly as it is.
    """

    generate_one = runtime_resources._FakeBackend._generate_one

    def clipped(self: object, request: object) -> object:
        return replace(generate_one(self, request), finish_reason="length")

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", clipped)


def test_a_cut_off_reply_is_recorded_as_cut_off_without_changing_its_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record the truncation; do not let it touch extraction, grading, or the verdict.

    A model may state its answer and then ramble until the sampler clips it. That
    answer is valid, so the clipped run must differ from the clean one in exactly
    one field. ``termination_reason`` in particular keeps reporting what the
    Environment decided, which never saw the ``finish_reason`` at all.
    """

    config = parse_run_config(_mapping(tmp_path))
    task = ScoredTask(id="p", problem="1+1?", gold_answer="2")

    clean = run_batch(config, workdir=tmp_path / "clean", problems=[task])[0]

    _clip_every_reply(monkeypatch)
    clipped = run_batch(config, workdir=tmp_path / "clipped", problems=[task])[0]
    ledger = json.loads(
        (tmp_path / "clipped/no_tool/p0000/sample-000/result.json").read_text(encoding="utf-8")
    )

    assert clean.output_truncated is False
    assert clipped.output_truncated is True
    assert ledger["output_truncated"] is True
    assert (clipped.final_answer, clipped.correct) == (clean.final_answer, clean.correct)
    assert (clipped.final_answer, clipped.correct) == ("2", True)
    assert clipped.termination_reason == clean.termination_reason
    assert clipped.verdict == clean.verdict

    report = build_report([clipped], model="offline", config_digest="d", seed_base=0, k=1)
    summary = report["conditions"]["no_tool"]

    assert summary["n_truncated_runs"] == 1
    # No existing column absorbed it: this cell ran, answered, and scored right.
    assert summary["n_error_runs"] == 0
    assert summary["n_max_turns_runs"] == 0
    assert summary["n_unscoreable"] == 0
    assert summary["n_correct"] == 1
    # condition | pass@1 | pass@k | problems | correct | unscoreable |
    #   typed-fail (err) | max-turns | cut-off | revised | ...
    row = next(
        line
        for line in format_report_markdown(report).splitlines()
        if line.startswith("| no_tool ")
    ).split("|")
    assert row[9].strip() == "1"


def test_an_output_that_states_an_answer_is_scored_from_that_answer(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["runtimes"]["solver"]["options"]["backend"]["options"]["text"] = (
        f"{_NO_ANSWER_OUTPUT}\nOn reflection, the final answer is 204."
    )
    task = ScoredTask(id="p", problem="Find n.", gold_answer="204")

    record = run_batch(parse_run_config(raw), workdir=tmp_path / "run", problems=[task])[0]

    assert record.final_answer == "204"
    assert record.correct is True


@pytest.mark.parametrize("stale_version", [1, 2, 3])
def test_a_pre_bump_result_ledger_is_rerun_rather_than_resumed(
    tmp_path: Path, stale_version: int
) -> None:
    """A pre-bump ledger states a claim the current shape forbids.

    A v1 ``result.json`` could hold the whole model output in ``final_answer``
    with a ``correct`` graded from it. Resuming one would keep publishing
    "answered wrongly" for a run that answered nothing. A v2 ledger predates the
    terminal certification step, so its ``rounds`` counts a different set of
    steps and it carries neither ``unreadable_verifier_outputs`` nor
    ``revisions``; reading it back would publish 0 for measurements it never took.
    A v3 ledger carries no ``output_truncated``, and defaulting it would claim
    "this reply was not cut off" about a run that never looked -- the one thing
    that separates a model which stated no answer from one the sampler clipped.
    """

    config = _no_answer_config(tmp_path)
    task = ScoredTask(id="p", problem="Find n.", gold_answer="204", grader_id="exact_match")
    run_batch(config, workdir=tmp_path / "run", problems=[task])
    result_path = tmp_path / "run/no_tool/p0000/sample-000/result.json"
    stale = json.loads(result_path.read_text(encoding="utf-8"))
    stale.update(result_schema_version=stale_version, final_answer=_NO_ANSWER_OUTPUT, correct=False)
    if stale_version == 2:
        stale.pop("unreadable_verifier_outputs", None)
        stale.pop("revisions", None)
    if stale_version == 3:
        stale.pop("output_truncated", None)
    result_path.write_text(json.dumps(stale), encoding="utf-8")

    resumed = run_batch(config, workdir=tmp_path / "run", problems=[task])[0]

    assert resumed.resumed is False
    assert resumed.correct is None
    assert json.loads(result_path.read_text(encoding="utf-8"))["correct"] is None


def _ensemble_outcome(outputs, selected, *, step_id="solve", role="solver"):
    return WorkflowResult(
        input_id="vote",
        workflow_name="ensemble",
        steps=tuple(
            StepResult(
                input_id="vote",
                step_id=step_id,
                role=role,
                iteration=1,
                branch_index=index,
                output=output,
            )
            for index, output in enumerate(outputs)
        ),
        output=selected,
        selected_step_id=step_id,
        selected_branch_index=outputs.index(selected),
        status="completed",
    )


def test_exact_text_vote_keeps_grouping_branches_with_no_extractable_answer() -> None:
    """The vote audit mirrors ``selection._output_key``, not scoring's rule.

    Under ``exact_text`` the stripped output text *is* the declared selection key,
    so branches with no extractable answer still vote and still elect a winner.
    Dropping the fallback here as ``_metrics`` does would file those branches under
    ``abstained`` and make the report's ``n_no_winner`` claim every branch declined
    -- describing a different election from the one that chose ``outcome.output``.
    """

    outputs = (
        AgentResult(task_id="branch-0", final_text=_NO_ANSWER_OUTPUT),
        AgentResult(task_id="branch-1", final_text=_NO_ANSWER_OUTPUT),
        AgentResult(task_id="branch-2", final_text="  "),
    )
    selected = select_result(outputs, strategy="majority_vote", selection_key="exact_text")
    outcome = _ensemble_outcome(outputs, selected)

    vote = cell_module._ensemble_vote(
        outcome,
        selection_key="exact_text",
        extract=get_grader("integer_answer").extract,
    )

    assert selected is outputs[0]
    assert vote["winner"] == _NO_ANSWER_OUTPUT
    assert vote["groups"] == [
        {"answer": _NO_ANSWER_OUTPUT, "count": 2, "branches": [0, 1]},
    ]
    assert vote["abstained"] == [2]


def test_eval_declared_answer_vote_groups_equivalent_answers_and_abstains_empty() -> None:
    outputs = (
        AgentResult(task_id="branch-0", final_text="Reasoning A. The final answer is 42"),
        AgentResult(task_id="branch-1", final_text=r"Reasoning B. \boxed{\frac{84}{2}}"),
        AgentResult(task_id="branch-2", final_text="  "),
    )
    outcome = _ensemble_outcome(outputs, outputs[0])

    vote = cell_module._ensemble_vote(
        outcome,
        selection_key="declared_answer",
        extract=get_grader("integer_answer").extract,
    )

    assert vote["winner"] == "42"
    assert vote["groups"] == [{"answer": "42", "count": 2, "branches": [0, 1]}]
    assert vote["abstained"] == [2]


def test_shipped_ensemble_separates_a_comma_answer_from_a_scalar_vote() -> None:
    from importlib.resources import as_file, files

    recipe = files("alphaapollo").joinpath("configs/shared/preset/vanilla_ensemble.yaml")
    with as_file(recipe) as path:
        ensemble = load_workflow_config(path).ensemble
    assert ensemble is not None
    answers = ("1,2", "12", "13", "13", "14")
    assert len(answers) == ensemble.replicas
    outputs = tuple(
        AgentResult(task_id=f"branch-{index}", final_text=rf"<answer>\boxed{{{answer}}}</answer>")
        for index, answer in enumerate(answers)
    )
    selected = select_result(
        outputs,
        strategy=ensemble.strategy,
        selection_key=ensemble.selection_key,
    )
    outcome = _ensemble_outcome(outputs, selected)
    grader = get_grader("integer_answer")
    vote = cell_module._ensemble_vote(
        outcome, selection_key=ensemble.selection_key, extract=grader.extract
    )

    assert selected is outputs[2]
    assert vote == {
        "winner": "13",
        "groups": [
            {"answer": "1,2", "count": 1, "branches": [0]},
            {"answer": "12", "count": 1, "branches": [1]},
            {"answer": "13", "count": 2, "branches": [2, 3]},
            {"answer": "14", "count": 1, "branches": [4]},
        ],
        "abstained": [],
    }
    assert grader.grade(grader.extract(selected.final_text), "13") is True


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
    outcome = _ensemble_outcome(outputs, selected, step_id="verify", role="verifier")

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
    raw["scoring"] = {
        "dataset_root": str(dataset_root),
        "source_id": "aime_test",
        "version": "v1",
    }
    config = parse_run_config(raw)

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
    with pytest.raises(ConfigError, match="does not match private scoring statement"):
        run_batch(parse_run_config(raw), workdir=tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()


@pytest.mark.parametrize("selected_split", [None, "train", "test"])
def test_eval_aligns_private_gold_with_declared_public_split(tmp_path, selected_split):
    source = tmp_path / "source"
    source.mkdir()
    for index, split in enumerate(("train", "test")):
        (source / f"{split}.jsonl").write_text(
            json.dumps(
                {
                    "problem_idx": index + 6,
                    "problem": f"What is 1 + 1? ({split} fixture)",
                    "answer": 2,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    dataset_root = tmp_path / "prepared"
    prepared = prepare_aime(
        data_source=str(source),
        output_root=dataset_root,
        dataset_name="aime_multi_split",
        revision=None,
        splits=("train", "test"),
        output_format="jsonl",
    )
    public = tmp_path / "public.jsonl"
    public.write_bytes(
        b"".join(prepared.public_splits[split].read_bytes() for split in ("test", "train"))
    )
    expected_ids = [
        row["task_uid"]
        for row in read_records(public)
        if selected_split is None or row["split"] == selected_split
    ]
    raw = _mapping(tmp_path)
    raw["dataset"] = {
        "path": str(public),
        "format": "jsonl",
        "split": selected_split,
        "input_key": "statement",
        "id_key": "task_uid",
        "metadata_keys": [],
    }
    raw["scoring"] = {
        "dataset_root": str(dataset_root),
        "source_id": "aime_multi_split",
        "version": "v1",
    }

    records = run_batch(parse_run_config(raw), workdir=tmp_path / "run")

    assert [record.problem_id for record in records] == expected_ids
    assert all(record.correct is True for record in records)

    if selected_split is not None:
        foreign = next(row for row in read_records(public) if row["split"] != selected_split)
        substituted = tmp_path / "wrong-split.jsonl"
        substituted.write_text(
            json.dumps({**foreign, "split": selected_split}) + "\n", encoding="utf-8"
        )
        raw["dataset"]["path"] = str(substituted)
        with pytest.raises(ConfigError, match="public/private task_uid mismatch"):
            run_batch(parse_run_config(raw), workdir=tmp_path / "wrong-split")
        assert not (tmp_path / "wrong-split").exists()


def test_resume_repairs_tampered_metrics_without_model_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_run_config(_mapping(tmp_path))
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
def test_legacy_run_recipes_fail_loud(legacy: dict) -> None:
    with pytest.raises(ConfigError):
        parse_run_config(legacy)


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
    with pytest.raises(ConfigError):
        run_batch(legacy, workdir=workdir, problems=[_problem()])
    assert not workdir.exists()


def test_execution_does_not_accept_a_redundant_condition_label(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["execution"]["conditions"] = ["python_code"]

    with pytest.raises(ConfigError, match="unknown run.execution keys"):
        parse_run_config(raw)


def test_shards_and_reverse_preserve_the_same_matrix(tmp_path: Path) -> None:
    config = parse_run_config(_mapping(tmp_path, k=2, concurrency=2))
    problems = [_problem("a"), _problem("b")]

    def cells(records):
        return {(record.problem_index, record.condition, record.seed) for record in records}

    forward = run_batch(config, workdir=tmp_path / "forward", problems=problems)
    reverse = run_batch(config, workdir=tmp_path / "reverse", problems=problems, reverse=True)
    shard_zero = run_batch(config, workdir=tmp_path / "shards", problems=problems, shard=(0, 2))
    shard_one = run_batch(
        config, workdir=tmp_path / "shards", problems=problems, shard=(1, 2), reverse=True
    )
    assert cells(forward) == cells(reverse)
    assert cells(shard_zero).isdisjoint(cells(shard_one))
    assert cells(shard_zero) | cells(shard_one) == cells(forward)
    assert [(row.problem_id, row.seed) for row in shard_one] == [
        (row.problem_id, row.seed) for row in reversed(forward[1::2])
    ]


def test_failure_after_provider_work_is_not_materialized_as_complete_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = parse_run_config(_mapping(tmp_path))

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


def test_later_step_failure_recovers_completed_checkpoint_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _two_step_mapping(tmp_path)
    original = runtime_resources._FakeBackend._generate_one
    calls = 0

    def fail_after_completed_step(self, request):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("later step failed")
        return replace(original(self, request), usage={"prompt_tokens": 16, "completion_tokens": 5})

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", fail_after_completed_step)
    record = run_batch(parse_run_config(raw), workdir=tmp_path / "partial", problems=[_problem()])[
        0
    ]

    assert record.termination_reason == "error"
    assert record.correct is None
    assert (record.prompt_tokens, record.completion_tokens) == (16, 5)
    assert record.metrics_evidence_status == "partial"
    assert any("in-flight" in gap for gap in record.metrics_evidence_gaps)
    result = json.loads((tmp_path / "partial/no_tool/p0000/sample-000/result.json").read_text())
    assert result["prompt_tokens"] == 16
    assert result["completion_tokens"] == 5
    assert result["metrics_evidence_status"] == "partial"
    assert "later step failed" in result["error"]


@pytest.mark.parametrize("resume", [False, True])
def test_failed_checkpoint_usage_is_isolated_from_retry_and_successful_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    config = parse_run_config(_two_step_mapping(tmp_path))
    original = runtime_resources._FakeBackend._generate_one
    calls = 0
    fail_on = 2

    def generate(self, request):
        nonlocal calls
        calls += 1
        if calls == fail_on:
            raise RuntimeError("attempt failed")
        return replace(original(self, request), usage={"prompt_tokens": 16, "completion_tokens": 5})

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    root = tmp_path / "run"
    first = run_batch(config, workdir=root, problems=[_problem()])[0]
    assert first.metrics_evidence_status == "partial"
    assert first.prompt_tokens == 16

    fail_on = 3  # The retry fails before completing any step.
    second = run_batch(config, workdir=root, problems=[_problem()], resume=resume)[0]
    assert second.termination_reason == "error" and not second.resumed
    assert second.metrics_evidence_status == "unavailable"
    assert second.prompt_tokens == second.completion_tokens == 0
    archived = root / "no_tool/p0000/sample-000/attempts/attempt-000"
    assert json.loads((archived / "result.json").read_text())["prompt_tokens"] == 16
    assert (archived / "canonical/workflow-step-000001.json").is_file()

    fail_on = -1
    third = run_batch(config, workdir=root, problems=[_problem()], resume=resume)[0]
    assert third.metrics_evidence_status == "complete"
    assert (third.prompt_tokens, third.completion_tokens) == (32, 10)
    assert not third.resumed and calls == 5
    cached = run_batch(config, workdir=root, problems=[_problem()], resume=True)[0]
    assert cached.resumed and calls == 5
    assert (cached.prompt_tokens, cached.completion_tokens) == (32, 10)


def test_later_failure_recovers_agent_verifier_checkpoint_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _two_step_mapping(tmp_path)
    raw["workflow"]["roles"].append(
        {
            "id": "judge",
            "target": "judge",
            "system_prompt": "Check the candidate.",
            "input_template": "{problem}\n{candidate}",
            "output_format": "json",
        }
    )
    raw["workflow"]["steps"].insert(1, {"id": "review", "kind": "verifier", "role": "judge"})
    raw["workflow"]["transitions"] = [
        {"source": "draft", "target": "review"},
        {"source": "review", "target": "finish"},
    ]
    raw["verifiers"] = {"judge": {"type": "agent", "options": {"runtime": "solver"}}}
    original = runtime_resources._FakeBackend._generate_one
    calls = 0

    def generate(self, request):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("failure after review")
        return replace(original(self, request), usage={"prompt_tokens": 16, "completion_tokens": 5})

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    record = run_batch(parse_run_config(raw), workdir=tmp_path / "run", problems=[_problem()])[0]
    assert record.termination_reason == "error"
    assert record.metrics_evidence_status == "partial"
    assert (record.prompt_tokens, record.completion_tokens) == (32, 10)
    events = [
        json.loads(line) for line in Path(record.trajectory_location).read_text().splitlines()
    ]
    assert [event["payload"].get("role") for event in events[:-1]] == ["solver", "verifier"]


@pytest.mark.parametrize("provider", ["pi", "claude_code", "native_shape"])
def test_checkpoint_projection_matches_successful_token_and_tool_accounting(
    tmp_path: Path, provider: str
) -> None:
    from alphaapollo.reasoning.agents import AgentTask
    from alphaapollo.reasoning.agents.external.agents.claude_code import parse_stream_json
    from alphaapollo.reasoning.agents.external.agents.pi import parse_mode_json
    from alphaapollo.reasoning.agents.external_agent_runtime import project_outcome
    from alphaapollo.reasoning.agents.model import SamplingOptions
    from alphaapollo.tool_execution.environments.base import EnvironmentTransition

    config = parse_run_config(_two_step_mapping(tmp_path))
    selected = "pi" if provider == "native_shape" else provider
    fixture = (
        Path(__file__).parents[2] / f"unit/reasoning/runtime/fixtures/{selected}_bash_stream.jsonl"
    )
    parser = parse_mode_json if selected == "pi" else parse_stream_json
    agent = project_outcome(
        AgentTask(task_id="capture:branch-0:draft:iteration-1", system="system", prompt="problem"),
        parser(fixture.read_text()),
        agent=selected,
        model="fixture",
        sampling=SamplingOptions(temperature=1.0, max_tokens=4096),
    )
    if provider == "native_shape":
        # Construct the native Environment-owned tool shape over a captured turn.
        # Environment tool evidence takes priority over external tool events.
        turns = tuple(
            replace(
                turn,
                environment_transition=EnvironmentTransition(
                    observation="rejected",
                    reward=0.0,
                    done=False,
                    metadata={
                        "tool_request": {"tool_id": "python_execute", "arguments": {}},
                        "tool_error": {
                            "stage": "catalog",
                            "code": "invalid_arguments",
                            "attempted": False,
                        },
                    },
                ),
            )
            for turn in agent.turns
        )
        agent = replace(agent, turns=turns)
    step = StepResult("capture", "draft", "solver", 1, 0, agent)
    projection_module.IncrementalWorkflowRecorder(config.output.directory).record(step)
    outcome = WorkflowResult(
        input_id="capture",
        workflow_name=config.workflow.name,
        steps=(step,),
        output=agent,
        selected_step_id="draft",
        selected_branch_index=0,
        status="completed",
    )
    success_path = tmp_path / "success.jsonl"
    partial_path = tmp_path / "partial.jsonl"
    projection_module.write_trajectory_projection(outcome, success_path, session_id="capture")
    assert projection_module.write_checkpoint_trajectory_projection(
        config, partial_path, input_id="capture", session_id="capture"
    )
    expected, _ = reduce_trajectory_evidence(success_path)
    actual, gaps = reduce_trajectory_evidence(partial_path)
    assert actual == expected
    assert actual.prompt_tokens > 0 and actual.completion_tokens > 0
    assert actual.solver_tool_calls > 0
    if provider == "native_shape":
        assert actual.solver_python_tool_failures == actual.solver_tool_calls
    assert any("in-flight" in gap for gap in gaps)


@pytest.mark.parametrize(
    "damage",
    [
        "json",
        "input",
        "step",
        "role",
        "branch",
        "iteration",
        "identity",
        "schema",
        "sequence",
        "turn",
        "marker",
        "duplicate",
        "extra_corrupt",
    ],
)
def test_checkpoint_recovery_rejects_damaged_or_foreign_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    config = parse_run_config(_two_step_mapping(tmp_path))
    root = tmp_path / "run"
    directory = root / "no_tool/p0000/sample-000/canonical"
    original = runtime_resources._FakeBackend._generate_one
    calls = 0

    def generate(self, request):
        nonlocal calls
        calls += 1
        if calls == 2:
            path = directory / "workflow-step-000001.json"
            payload = json.loads(path.read_text())
            if damage == "json":
                path.write_text("{")
            elif damage == "marker":
                (directory / ".alphaapollo-workflow-run").unlink()
            elif damage == "extra_corrupt":
                (directory / "workflow-step-000002.json").write_text("{")
            else:
                if damage in {"input", "step", "role", "branch", "iteration"}:
                    key = {"input": "input_id", "step": "step_id", "branch": "branch_index"}.get(
                        damage, damage
                    )
                    payload["step"][key] = 100 if damage in {"branch", "iteration"} else "foreign"
                elif damage == "identity":
                    payload["agent_trajectory"]["task_id"] = "foreign"
                elif damage == "schema":
                    payload["incremental_step_schema_version"] = True
                elif damage == "sequence":
                    payload["sequence"] = 99
                elif damage == "turn":
                    payload["agent_trajectory"]["turns"][0]["index"] = 2
                elif damage == "duplicate":
                    payload["sequence"] = 2
                    path = directory / "workflow-step-000002.json"
                path.write_text(json.dumps(payload))
            raise RuntimeError("original execution failure")
        return replace(original(self, request), usage={"prompt_tokens": 16, "completion_tokens": 5})

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", generate)
    record = run_batch(config, workdir=root, problems=[_problem()])[0]
    assert record.termination_reason == "error"
    assert not record.resumed and record.correct is None
    result = json.loads((directory.parent / "result.json").read_text())
    assert "original execution failure" in result["error"]
    if damage in {"duplicate", "extra_corrupt"}:
        assert (record.prompt_tokens, record.completion_tokens) == (16, 5)
        assert record.metrics_evidence_status == "partial"
        assert any("checkpoint" in gap for gap in record.metrics_evidence_gaps)
    else:
        assert record.prompt_tokens == record.completion_tokens == 0
        assert record.metrics_evidence_status == "unavailable"
        assert "checkpoint recovery" in result["error"]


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
    config = parse_run_config(raw)
    assert _max_rounds(config) == 3


def test_unified_cli_reports_missing_public_dataset_as_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _mapping(tmp_path)
    config_path = tmp_path / "eval.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    assert run_cli(["--config", str(config_path), "--quiet"]) == 2
    captured = capsys.readouterr()
    assert "configuration error:" in captured.err
    assert "could not read prepared JSONL dataset" in captured.err
    assert "Traceback" not in captured.err


def test_scoring_and_execution_use_the_same_unified_run_config() -> None:
    config_dir = Path(__file__).parents[3] / "examples/math/aime/configs"
    for name in ("vanilla", "tool", "cli"):
        path = config_dir / f"aime26_{name}.yaml"
        config = parse_run_config(compose_config_mapping(path), base_dir=path.parent)

        assert config.scoring is not None, name
        assert config.scoring.source_id == "aime2026_30"
        expected = {"vanilla": "no_tool", "tool": "python_code", "cli": "bash"}[name]
        assert execution_label(config) == expected


def test_scoring_rejects_execution_fields(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["scoring"] = {"conditions": ["no_tool"], "samples": 2}

    with pytest.raises(ConfigError, match="unknown run.scoring keys"):
        parse_run_config(raw)


def test_certification_is_recorded_separately_from_the_verdict(tmp_path: Path) -> None:
    """A passing verdict is weaker than a certification.

    Only certification claims the answer was proven, so the two are recorded as
    distinct fields; collapsing them would hide verifier false positives.
    """

    config = parse_run_config(_mapping(tmp_path))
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


def test_scored_run_refuses_an_environment_that_grades_in_loop(tmp_path: Path) -> None:
    """Gold must never reach the process running the model during scoring.

    Accepting the option and quietly withholding gold would be worse: the config
    would read as honoured while doing nothing.
    """

    raw = _mapping(tmp_path)
    raw["environment"] = {"type": "default", "options": {"grader_id": "integer_answer"}}

    with pytest.raises(ConfigError, match="environment.options contains unknown keys"):
        workflow_resources.validate_composition_config(parse_run_config(raw))


def test_scored_run_accepts_an_environment_without_in_loop_grading(tmp_path: Path) -> None:
    raw = _mapping(tmp_path)
    raw["environment"] = {"type": "default", "options": {"max_steps": 4}}

    config = parse_run_config(raw)
    workflow_resources.validate_composition_config(config)
    assert config.environment.options["max_steps"] == 4


@pytest.mark.parametrize(
    ("provider", "fixture_name", "expected_prompt", "expected_completion"),
    [
        ("pi", "pi_bash_stream.jsonl", 1500, 128),
        ("claude_code", "claude_code_bash_stream.jsonl", 58344, 145),
    ],
)
def test_recorded_external_usage_projects_every_message_and_cached_input(
    tmp_path: Path, provider: str, fixture_name: str, expected_prompt: int, expected_completion: int
) -> None:
    from alphaapollo.reasoning.agents.agent_runtime import AgentTask
    from alphaapollo.reasoning.agents.external.agents.claude_code import parse_stream_json
    from alphaapollo.reasoning.agents.external.agents.pi import parse_mode_json
    from alphaapollo.reasoning.agents.external_agent_runtime import project_outcome
    from alphaapollo.reasoning.agents.model import SamplingOptions

    fixture = Path(__file__).parents[2] / "unit/reasoning/runtime/fixtures" / fixture_name
    parser = parse_mode_json if provider == "pi" else parse_stream_json
    agent = project_outcome(
        AgentTask(task_id="native-usage", system="system", prompt="problem"),
        parser(fixture.read_text()),
        agent=provider,
        model="fixture",
        sampling=SamplingOptions(temperature=1.0, max_tokens=4096),
    )
    outcome = WorkflowResult(
        input_id="native-usage",
        workflow_name="usage",
        steps=(StepResult("native-usage", "solve", "solver", 1, 0, agent),),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )
    path = tmp_path / "trajectory.jsonl"
    projection_module.write_trajectory_projection(outcome, path, session_id="native-usage")
    metrics = materialize_trajectory_metrics({}, path)
    assert metrics["prompt_tokens"] == expected_prompt
    assert metrics["completion_tokens"] == expected_completion
    assert metrics["metrics_evidence_status"] == "complete"
    assert metrics["solver_tool_calls"] == 1


@pytest.mark.parametrize(
    ("message_usages", "expected_prompt", "expected_completion"),
    [
        ([None, {"input": 10, "output": 2}], 10, 2),
        ([{"input": 1, "output": 1}, {"output": 2}], 1, 3),
        ([{"input": True, "output": -1}, {"input": 10, "output": 2}], 10, 2),
        (
            [
                {"input": 1, "prompt_tokens": 2, "output": 3},
                {"input": 2, "prompt_tokens": 1, "output": 4},
            ],
            0,
            7,
        ),
    ],
)
def test_external_per_message_usage_gaps_survive_aggregation(
    tmp_path: Path, message_usages: list, expected_prompt: int, expected_completion: int
) -> None:
    from alphaapollo.reasoning.agents.agent_runtime import AgentTask
    from alphaapollo.reasoning.agents.external.agents.pi import parse_mode_json
    from alphaapollo.reasoning.agents.external_agent_runtime import project_outcome
    from alphaapollo.reasoning.agents.model import SamplingOptions

    rows = [
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": f"message {index}", "usage": usage},
        }
        for index, usage in enumerate(message_usages)
    ] + [{"type": "agent_settled"}]
    agent = project_outcome(
        AgentTask(task_id="usage-gaps", system="system", prompt="problem"),
        parse_mode_json("\n".join(json.dumps(row) for row in rows)),
        agent="pi",
        model="fixture",
        sampling=SamplingOptions(temperature=1.0, max_tokens=4096),
    )
    outcome = WorkflowResult(
        input_id="usage-gaps",
        workflow_name="usage",
        steps=(StepResult("usage-gaps", "solve", "solver", 1, 0, agent),),
        output=agent,
        selected_step_id="solve",
        selected_branch_index=0,
        status="completed",
    )
    path = tmp_path / "trajectory.jsonl"
    projection_module.write_trajectory_projection(outcome, path, session_id="usage-gaps")
    metrics = materialize_trajectory_metrics({}, path)
    assert metrics["prompt_tokens"] == expected_prompt
    assert metrics["completion_tokens"] == expected_completion
    assert metrics["metrics_evidence_status"] == "partial"
    assert metrics["metrics_evidence_gaps"]
