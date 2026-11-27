"""Native Math integration: constructed judges, no model/network calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from alphadiana.data_preprocess.math import prepare as math_data

from alphaapollo.domains.math.verification import ale_bench, horizon_math
from alphaapollo.reasoning.verification import VerificationResult, Verifier
from alphaapollo.records.workflow import WorkflowInput
from alphaapollo.workflows import prepare_math as prepare
from alphaapollo.workflows.config import execution_label, load_run_config, run_config_for_cell
from alphaapollo.workflows.main import main


def _run_mapping(
    tmp_path: Path,
    *,
    verifier_name: str = "math.fixture",
    runtime_type: str = "external",
    external_agent: str = "fake",
) -> dict[str, Any]:
    runtime_options: dict[str, Any]
    if runtime_type == "external":
        runtime_options = {
            "agent": external_agent,
            "model": "recipe-model",
            "session": (
                {"answer": "candidate"}
                if external_agent == "fake"
                else {"sandbox": "workspace-write", "timeout_s": 30}
            ),
        }
    else:
        runtime_options = {
            "backend": {"type": "fake", "options": {"text": "candidate"}},
            "model": "recipe-model",
            "sampling": {"temperature": 0.0, "max_tokens": 32},
            "max_turns": 1,
        }
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "unified-evaluation-fixture",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Return a candidate.",
                },
                {"id": "judge", "target": "benchmark_verifier"},
            ],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {
                    "id": "verify",
                    "kind": "verifier",
                    "role": "judge",
                    "output": True,
                },
            ],
            "entry_step": "solve",
            "transitions": [{"source": "solve", "target": "verify"}],
        },
        "dataset": {
            "path": str(tmp_path / "injected-inputs.jsonl"),
            "format": "jsonl",
            "input_key": "problem",
            "id_key": "id",
        },
        "runtimes": {"solver": {"type": runtime_type, "options": runtime_options}},
        "verifiers": {
            "benchmark_verifier": {
                "type": "custom",
                "options": {
                    "name": verifier_name,
                    "config": {
                        "upstream_root": "upstream",
                        "timeout_s": 10,
                    },
                },
            }
        },
        "environment": {"type": "text_only"},
        "output": {"directory": str(tmp_path / "native-output"), "format": "jsonl"},
    }


def setup_run(
    tmp_path,
    monkeypatch,
    benchmark,
    *,
    iterative=False,
    repeats=2,
    fail=False,
    rounds=None,
    indices=None,
):
    tasks = tuple(
        WorkflowInput(
            input_id=f"task-{i}",
            problem=f"Problem {i}",
            metadata={"benchmark": benchmark, "task_id": f"task-{i}"},
        )
        for i in range(2)
    )
    monkeypatch.setattr(math_data, "load_catalog", lambda *args: tasks)
    events = []

    class Judge(Verifier):
        def __init__(self):
            self.count = 0

        def preflight(self, task_id):
            events.append(("preflight", task_id))
            if fail is True or fail == task_id:
                raise RuntimeError("judge dependency unavailable")

        def verify_batch(self, requests):
            result = []
            for req in requests:
                self.count += 1
                events.append(("verify", req.metadata["task_id"]))
                score = [10, 4, 12, 8][(self.count - 1) % 4]
                result.append(
                    VerificationResult(
                        request_id=req.request_id,
                        candidate=req.candidate,
                        candidate_ref=req.candidate_ref,
                        verdict="pass",
                        feedback=f"score={score}",
                        details={
                            "benchmark": benchmark,
                            "valid": True,
                            "benchmark_success": False,
                            "score": score,
                            "raw_score": score,
                            "metrics": {"official": score},
                        },
                    )
                )
            return result

        def close(self):
            events.append(("close", None))

    module = ale_bench if benchmark == "ale_bench" else horizon_math
    monkeypatch.setattr(module, "create_verifier", lambda opts: Judge())
    raw = _run_mapping(tmp_path, verifier_name="math." + benchmark, runtime_type="alphaapollo")
    raw["execution"] = {"samples": repeats, "resume": False}
    if iterative:
        raw["verifiers"]["benchmark_verifier"]["options"]["config"].update(
            mode="iterative", revision_budget=3
        )
        raw["workflow"]["steps"] = [
            {"id": "solve", "kind": "agent", "role": "solver"},
            {"id": "verify", "kind": "verifier", "role": "judge"},
            {
                "id": "revise",
                "kind": "agent",
                "role": "solver",
                "input_template": "{problem}\n{candidate}\n{feedback}",
            },
            {"id": "finish", "kind": "verifier", "role": "judge", "output": True},
        ]
        raw["workflow"]["transitions"] = [
            {"source": "solve", "target": "verify"},
            {"source": "verify", "target": "revise", "max_iterations": 3},
            {"source": "verify", "target": "finish"},
            {"source": "revise", "target": "verify"},
        ]
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw))
    result = prepare.prepare(
        path, tmp_path / "prepared", indices=[1] if indices is None else indices, rounds=rounds
    )
    return Path(result["config"]), events


@pytest.mark.parametrize("benchmark", ["ale_bench", "horizon_math"])
@pytest.mark.parametrize("iterative", [False, True])
def test_native_entry_runs_selected_task_independent_repeats(
    tmp_path, monkeypatch, benchmark, iterative
):
    config, events = setup_run(tmp_path, monkeypatch, benchmark, iterative=iterative)
    assert main(["--config", str(config), "--quiet"]) == 0
    results = list((config.parent / "runs").rglob("result.json"))
    assert len(results) == 2
    assert all(json.loads(p.read_text())["problem_id"] == "task-1" for p in results)
    assert len([e for e in events if e[0] == "verify"]) == (8 if iterative else 2)
    canonical = list((config.parent / "runs").rglob("workflow_results.jsonl"))
    assert len(canonical) == 2
    for path in canonical:
        data = json.loads(path.read_text().splitlines()[0])
        assert data["output"]["details"]["score"] == (12 if iterative else 10)


def test_preflight_blocks_before_candidate_execution(tmp_path, monkeypatch):
    config, events = setup_run(tmp_path, monkeypatch, "horizon_math", fail=True)
    assert main(["--config", str(config), "--quiet"]) == 1
    assert not any(event[0] == "verify" for event in events)
    for p in (config.parent / "runs").rglob("result.json"):
        row = json.loads(p.read_text())
        assert row["termination_reason"] == "error"
        assert "judge dependency unavailable" in row["error"]


def test_changed_prepared_data_is_rejected(tmp_path, monkeypatch):
    config, events = setup_run(tmp_path, monkeypatch, "horizon_math")
    data = config.parent / "tasks.jsonl"
    data.write_text(data.read_text().replace("Problem 1", "Changed statement"))
    assert main(["--config", str(config), "--quiet"]) == 1
    assert not any(event[0] == "verify" for event in events)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"indices": []},
        {"indices": [-1]},
        {"indices": [2]},
        {"indices": [0, 0]},
        {"official_ids": ["missing"]},
        {"indices": [0], "all_tasks": True},
    ],
)
def test_selection_rejects_ambiguous_or_invalid_ids(kwargs):
    task = WorkflowInput(input_id="official", problem="P")
    with pytest.raises(ValueError):
        math_data.select_tasks((task,), **kwargs)


def test_output_is_not_overwritten(tmp_path, monkeypatch):
    config, _ = setup_run(tmp_path, monkeypatch, "horizon_math")
    original = config.read_bytes()
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path / "recipe.yaml", config.parent, indices=[1])
    assert config.read_bytes() == original


def test_repeated_external_workspaces_are_isolated(tmp_path, monkeypatch):
    config, _ = setup_run(tmp_path, monkeypatch, "horizon_math")
    raw = yaml.safe_load(config.read_text())
    raw["runtimes"]["solver"] = {
        "type": "external",
        "options": {
            "agent": "codex",
            "model": "test",
            "reuse_workspace": True,
            "workspace_root": str(tmp_path / "shared"),
            "session": {},
        },
    }
    config.write_text(yaml.safe_dump(raw))
    parsed = load_run_config(config)
    first = run_config_for_cell(
        parsed, run_dir=tmp_path / "first", condition=execution_label(parsed), seed=0
    )
    second = run_config_for_cell(
        parsed, run_dir=tmp_path / "second", condition=execution_label(parsed), seed=1
    )
    assert (
        first.runtimes["solver"].options["workspace_root"]
        != second.runtimes["solver"].options["workspace_root"]
    )


def test_one_round_uses_native_terminal_selection(tmp_path, monkeypatch):
    config, events = setup_run(tmp_path, monkeypatch, "ale_bench", iterative=True, rounds=1)
    assert main(["--config", str(config), "--quiet"]) == 0
    assert len([e for e in events if e[0] == "verify"]) == 2
    parsed = load_run_config(config)
    assert "revise" not in {step.id for step in parsed.workflow.steps}


@pytest.mark.parametrize("reason", ["external_error", "timeout", "cancelled", "final", "truncated"])
def test_ale_checks_solver_termination_before_judging(tmp_path, monkeypatch, reason):
    config, events = setup_run(tmp_path, monkeypatch, "ale_bench", repeats=1)
    raw = yaml.safe_load(config.read_text())
    raw["environment"] = {"type": "none"}
    raw["runtimes"]["solver"] = {
        "type": "external",
        "options": {
            "agent": "fake",
            "model": "fixture",
            "session": {"answer": "int main() {}", "termination_reason": reason},
        },
    }
    config.write_text(yaml.safe_dump(raw))

    status = main(["--config", str(config), "--quiet"])
    if reason in {"final", "truncated"}:
        assert status == 0
        assert events.count(("verify", "task-1")) == 1
    else:
        assert status == 1
        (path,) = (config.parent / "runs").rglob("result.json")
        assert f"solver ended with {reason}" in json.loads(path.read_text())["error"]
        assert ("verify", "task-1") not in events


def test_official_evidence_survives_repeated_run_reporting(tmp_path, monkeypatch):
    config, _ = setup_run(tmp_path, monkeypatch, "horizon_math", iterative=True)
    assert main(["--config", str(config), "--quiet"]) == 0
    rows = [json.loads(p.read_text()) for p in (config.parent / "runs").rglob("result.json")]
    assert len(rows) == 2
    assert all(row["verification"]["score"] == 12 for row in rows)
    assert all(row["verification"]["benchmark_success"] is False for row in rows)
    reports = list((config.parent / "runs").rglob("report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    evidence = report["official_verification"]["no_tool/horizon_math/task-1"]
    assert [row["score"] for row in evidence] == [12, 12]
    summary = report["official_summary"]["no_tool/horizon_math/task-1"]
    assert summary["best_score"] == summary["mean_score"] == 12
    assert summary["successes"] == 0
    assert summary["success_known"] == 2


def test_private_final_scores_selected_public_incumbent_once_per_repeat(tmp_path, monkeypatch):
    config, events = setup_run(tmp_path, monkeypatch, "ale_bench", iterative=True)
    raw = yaml.safe_load(config.read_text())
    raw["verifiers"]["benchmark_verifier"]["options"]["config"]["private_final"] = True
    config.write_text(yaml.safe_dump(raw))
    factory = ale_bench.create_verifier
    private_refs = []

    def tracked_factory(options):
        judge = factory(options)
        if options.get("evaluation_split") == "private":
            verify = judge.verify_batch

            def private_verify(requests):
                private_refs.extend(req.candidate_ref for req in requests)
                return verify(requests)

            judge.verify_batch = private_verify
        return judge

    monkeypatch.setattr(ale_bench, "create_verifier", tracked_factory)
    assert main(["--config", str(config), "--quiet"]) == 0
    assert len(private_refs) == 2
    assert len([e for e in events if e[0] == "verify"]) == 10
    for path in (config.parent / "runs").rglob("result.json"):
        detail = json.loads(path.read_text())["verification"]
        assert detail["public_selection"]["score"] == 12
        assert detail["public_rounds"] == 4
        assert detail["score"] == 10


def test_private_verifier_setup_error_survives_failed_public_cleanup(tmp_path, monkeypatch, caplog):
    from alphaapollo.domains.math.verification.native import PreparedMathVerifier

    config, _ = setup_run(tmp_path, monkeypatch, "ale_bench", iterative=True)
    parsed = load_run_config(config)
    options = {**parsed.verifiers["benchmark_verifier"].options["config"], "private_final": True}
    factory = ale_bench.create_verifier
    startup_error = RuntimeError("private judge dependency unavailable")
    closed = []

    def create_verifier(options):
        if options.get("evaluation_split") == "private":
            raise startup_error
        judge = factory(options)

        def close():
            closed.append(judge)
            raise OSError("public judge cleanup failed")

        judge.close = close
        return judge

    monkeypatch.setattr(ale_bench, "create_verifier", create_verifier)
    with pytest.raises(RuntimeError) as error:
        PreparedMathVerifier("ale_bench", options)

    assert error.value is startup_error
    assert len(closed) == 1
    assert "Public Math verifier cleanup after private setup failure raised OSError" in caplog.text


def test_prepared_provenance_rechecked_even_with_new_digest(tmp_path, monkeypatch):
    import hashlib

    config, events = setup_run(tmp_path, monkeypatch, "horizon_math")
    data = config.parent / "tasks.jsonl"
    row = json.loads(data.read_text())
    row["unapproved_metadata"] = "changed"
    data.write_text(json.dumps(row) + "\n")
    raw = yaml.safe_load(config.read_text())
    raw["verifiers"]["benchmark_verifier"]["options"]["config"]["prepared_sha256"] = hashlib.sha256(
        data.read_bytes()
    ).hexdigest()
    config.write_text(yaml.safe_dump(raw))
    assert main(["--config", str(config), "--quiet"]) == 1
    assert not any(e[0] == "verify" for e in events)


def test_ale_preparation_copies_only_public_images(tmp_path):
    from tests.unit.reasoning.verification.math.test_ale_bench import _write_dataset

    data = tmp_path / "official"
    data.mkdir()
    _write_dataset(data, ("ahc017", "minimize"))
    raw = _run_mapping(tmp_path, verifier_name="math.ale_bench")
    raw["verifiers"]["benchmark_verifier"]["options"]["config"]["data_dir"] = str(data)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    result = prepare.prepare(recipe, tmp_path / "prepared", indices=[0])
    output = Path(result["config"]).parent
    row = json.loads((output / "tasks.jsonl").read_text())
    assets = Path(row["public_asset_directory"])
    assert assets.is_dir()
    assert [p.relative_to(assets).as_posix() for p in assets.rglob("*") if p.is_file()] == [
        "images/diagram.png"
    ]
    assert (assets / "images/diagram.png").read_bytes() == b"fixture-png"
    assert "must-not-enter-workflow-input" not in (output / "tasks.jsonl").read_text()
    assert "99991" not in (output / "tasks.jsonl").read_text()
    assert not list(output.rglob("*.zip"))
    assert not list(output.rglob("data.json"))


@pytest.mark.parametrize(
    "candidate_metadata", [{}, {"candidate_termination_reason": "workspace_submission"}]
)
def test_native_final_selection_enforces_source_budget_and_terminal_boundary(
    tmp_path, monkeypatch, candidate_metadata
):
    from dataclasses import replace

    from alphaapollo.domains.math.verification.native import PreparedMathVerifier
    from alphaapollo.reasoning.verification import VerificationRequest

    config, _ = setup_run(tmp_path, monkeypatch, "ale_bench", iterative=True, repeats=1, rounds=1)
    parsed = load_run_config(config)
    verifier = PreparedMathVerifier(
        "ale_bench", parsed.verifiers["benchmark_verifier"].options["config"]
    )
    request = VerificationRequest(
        request_id="public",
        candidate="source",
        candidate_ref="agent-1",
        problem="Problem 1",
        metadata={"task_id": "task-1", "workflow_step_id": "verify", **candidate_metadata},
    )
    interrupted = replace(
        request,
        request_id="interrupted",
        metadata={**request.metadata, "candidate_termination_reason": "timeout"},
    )
    with pytest.raises(RuntimeError, match="solver ended with timeout"):
        verifier.verify_batch([request, interrupted])
    public = verifier.verify(request)
    with pytest.raises(ValueError, match="budget"):
        verifier.verify(replace(request, request_id="extra"))
    final = replace(
        request, request_id="final", metadata={"task_id": "task-1", "workflow_step_id": "finish"}
    )
    with pytest.raises(ValueError, match="source differs"):
        verifier.verify(replace(final, candidate="changed"))
    result = verifier.verify(final)
    assert result.details == public.details
    assert result.trust_level == public.trust_level
    assert result.false_positive_risk == public.false_positive_risk
    with pytest.raises(ValueError, match="after final"):
        verifier.verify(replace(final, request_id="second-final"))
    verifier.close()


@pytest.mark.parametrize("benchmark", ["ale_bench", "horizon_math"])
@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_iteration_is_unscored_and_retains_valid_candidate(
    tmp_path, monkeypatch, benchmark, empty_first
):
    from dataclasses import replace

    from alphaapollo.domains.math.verification.native import PreparedMathVerifier
    from alphaapollo.reasoning.verification import VerificationRequest

    config, events = setup_run(
        tmp_path, monkeypatch, benchmark, iterative=True, repeats=1, rounds=2
    )
    parsed = load_run_config(config)
    verifier = PreparedMathVerifier(
        benchmark, parsed.verifiers["benchmark_verifier"].options["config"]
    )
    request = VerificationRequest(
        request_id="valid",
        candidate="source",
        candidate_ref="agent-valid",
        problem="Problem 1",
        metadata={"task_id": "task-1", "workflow_step_id": "evaluate"},
    )
    empty = replace(request, request_id="empty", candidate="  \n", candidate_ref="agent-empty")
    try:
        ordered = (empty, request) if empty_first else (request, empty)
        results = {r.request_id: verifier.verify(r) for r in ordered}
        skipped = results["empty"]
        assert skipped.verdict == "inconclusive"
        assert skipped.candidate_ref == "agent-empty"
        assert skipped.details["official_evaluation"] is False
        assert skipped.details["raw_score"] is None
        assert len([e for e in events if e[0] == "verify"]) == 1
        with pytest.raises(ValueError, match="budget"):
            verifier.verify(replace(empty, request_id="extra"))
        final = replace(
            request,
            request_id="final",
            metadata={"task_id": "task-1", "workflow_step_id": "finish"},
        )
        assert (
            verifier.select_candidate_ref(replace(final, candidate_ref="agent-empty"))
            == "agent-valid"
        )
        retained = verifier.verify(final)
        assert retained.candidate_ref == "agent-valid"
        assert retained.details == results["valid"].details
    finally:
        verifier.close()


@pytest.mark.parametrize("benchmark", ["ale_bench", "horizon_math"])
def test_preflight_failure_is_isolated_to_current_task(tmp_path, monkeypatch, benchmark):
    config, events = setup_run(
        tmp_path, monkeypatch, benchmark, fail="task-1", indices=[0, 1], repeats=2
    )
    main(["--config", str(config), "--quiet"])
    records = [json.loads(p.read_text()) for p in (config.parent / "runs").rglob("result.json")]
    ready = [r for r in records if r["problem_id"] == "task-0"]
    blocked = [r for r in records if r["problem_id"] == "task-1"]
    assert len(ready) == len(blocked) == 2
    assert all(r["termination_reason"] == "verified" for r in ready)
    assert all("judge dependency unavailable" in r["error"] for r in blocked)
    assert events.count(("preflight", "task-0")) == 2
    assert events.count(("preflight", "task-1")) == 2
    assert events.count(("verify", "task-0")) == 2
    assert ("verify", "task-1") not in events
    blocked_steps = [
        p for p in (config.parent / "runs").rglob("workflow-step-*.json") if "p0001" in p.parts
    ]
    assert not blocked_steps


@pytest.mark.parametrize("benchmark", ["ale_bench", "horizon_math"])
def test_checked_in_iterative_recipe_lists_and_prepares_default_rounds(
    tmp_path, monkeypatch, benchmark, capsys
):
    recipe = (
        Path(__file__).resolve().parents[3] / "examples/math" / benchmark / "config_iterative.yaml"
    )
    task = WorkflowInput(
        input_id="task", problem="P", metadata={"benchmark": benchmark, "task_id": "task"}
    )
    monkeypatch.setattr(math_data, "load_catalog", lambda *args: (task,))
    assert prepare.main(["--config", str(recipe), "--list-tasks"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["official_task_id"] == "task"
    result = prepare.prepare(recipe, tmp_path / "prepared", indices=[0])
    config = load_run_config(result["config"])
    budget = config.verifiers["benchmark"].options["config"]["revision_budget"]
    revision = next(edge for edge in config.workflow.transitions if edge.target == "revise")
    assert budget == revision.max_iterations == 3


@pytest.mark.parametrize("at_preparation", [True, False])
def test_private_final_rejects_a_following_agent(tmp_path, monkeypatch, at_preparation):
    config, events = setup_run(tmp_path, monkeypatch, "ale_bench", iterative=True)
    path = tmp_path / "recipe.yaml" if at_preparation else config
    raw = yaml.safe_load(path.read_text())
    raw["verifiers"]["benchmark_verifier"]["options"]["config"]["private_final"] = True
    next(step for step in raw["workflow"]["steps"] if step["id"] == "finish")["output"] = False
    raw["workflow"]["steps"].append(
        {
            "id": "finalizer",
            "kind": "agent",
            "role": "solver",
            "input_template": "{feedback}",
            "output": True,
        }
    )
    raw["workflow"]["transitions"].append({"source": "finish", "target": "finalizer"})
    path.write_text(yaml.safe_dump(raw))
    if at_preparation:
        with pytest.raises(ValueError, match="private_final requires a terminal"):
            prepare.prepare(path, tmp_path / "rejected", indices=[1])
        assert not (tmp_path / "rejected").exists()
    else:
        assert main(["--config", str(config), "--quiet"]) == 2
    assert not any(e[0] == "verify" for e in events)
