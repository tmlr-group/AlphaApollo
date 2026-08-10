# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resumable batch runner and the paired aggregation report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.reasoning.eval.aime import AimeProblem
from alphaapollo.reasoning.eval.batch import RunRecord, run_batch
from alphaapollo.reasoning.eval.report import build_report, mcnemar_exact_p
from alphaapollo.reasoning.workflows.config import (
    EvaluationConfig,
    RoleConfig,
    ToolConfig,
    WorkflowConfig,
)


def _config(k: int, limit: int) -> WorkflowConfig:
    return WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=()),
        evaluation=EvaluationConfig(
            conditions=("no_tool", "python_code"), k=k, limit=limit, concurrency=1
        ),
        max_rounds=2,
    )


def _problems() -> list[AimeProblem]:
    return [
        AimeProblem(id="a", problem="1+1?", gold_answer="2", year="2024", url=""),
        AimeProblem(id="b", problem="2+2?", gold_answer="4", year="2024", url=""),
    ]


def test_matrix_size_and_resume(tmp_path: Path) -> None:
    config = _config(k=2, limit=2)
    records = run_batch(config, workdir=tmp_path, problems=_problems())
    assert len(records) == 2 * 2 * 2  # problems x conditions x k
    assert all(not r.resumed for r in records)

    again = run_batch(config, workdir=tmp_path, problems=_problems())
    assert all(r.resumed for r in again)  # every cell reused from disk


def test_pre_repair_schema_cache_is_explicitly_rerun(tmp_path: Path) -> None:
    config = _config(k=1, limit=1)
    run_batch(config, workdir=tmp_path, problems=_problems()[:1])
    legacy_path = tmp_path / "no_tool" / "p0000" / "sample-000" / "result.json"
    legacy = json.loads(legacy_path.read_text())
    assert legacy["result_schema_version"] == 1
    legacy.pop("result_schema_version")
    for field in (
        "solver_python_tool_failures",
        "verifier_python_tool_failures",
        "solver_python_tool_repairs",
        "verifier_python_tool_repairs",
    ):
        legacy.pop(field)
    legacy_path.write_text(json.dumps(legacy))

    again = run_batch(config, workdir=tmp_path, problems=_problems()[:1])
    by_condition = {record.condition: record for record in again}
    assert by_condition["no_tool"].resumed is False
    assert by_condition["python_code"].resumed is True
    assert json.loads(legacy_path.read_text())["result_schema_version"] == 1


def test_shards_partition_the_matrix_and_union_covers_it(tmp_path: Path) -> None:
    config = _config(k=2, limit=2)  # 2 x 2 x 2 = 8 cells
    n = 3

    def cellset(records):
        return {(r.problem_id, r.condition, r.seed) for r in records}

    shards = [
        run_batch(config, workdir=tmp_path, problems=_problems(), shard=(i, n)) for i in range(n)
    ]
    sizes = [len(s) for s in shards]
    assert sum(sizes) == 8  # every cell assigned exactly once
    union: set = set()
    for s in shards:
        cs = cellset(s)
        assert union.isdisjoint(cs)  # shards do not overlap
        union |= cs
    # Union equals the full matrix run in one shot.
    full = cellset(run_batch(config, workdir=tmp_path / "full", problems=_problems()))
    assert union == full


def test_reverse_runs_the_same_cells(tmp_path: Path) -> None:
    config = _config(k=1, limit=2)

    def cellset(records):
        return {(r.problem_id, r.condition, r.seed) for r in records}

    fwd = run_batch(config, workdir=tmp_path / "f", problems=_problems())
    rev = run_batch(config, workdir=tmp_path / "r", problems=_problems(), reverse=True)
    # Reverse only reorders scheduling: same matrix of cells.
    assert cellset(rev) == cellset(fwd)
    assert len(rev) == len(fwd)


def test_no_resume_reruns(tmp_path: Path) -> None:
    config = _config(k=1, limit=1)
    run_batch(config, workdir=tmp_path, problems=_problems()[:1])
    again = run_batch(config, workdir=tmp_path, problems=_problems()[:1], resume=False)
    assert all(not r.resumed for r in again)


def test_one_failing_cell_does_not_sink_the_batch(tmp_path: Path) -> None:
    # A tool executor that fails on construction makes every python_code cell raise;
    # the batch must record a typed-failure and keep the completed no_tool cells.
    def broken_factory():
        raise RuntimeError("simulated vLLM drop")

    config = _config(k=1, limit=1)
    records = run_batch(
        config,
        workdir=tmp_path,
        problems=_problems()[:1],
        tool_executor_factory=broken_factory,
    )
    assert len(records) == 2  # 1 problem x 2 conditions
    by_condition = {r.condition: r for r in records}
    assert by_condition["no_tool"].termination_reason != "error"
    err = by_condition["python_code"]
    assert err.termination_reason == "error"
    assert err.verdict == "error"
    assert err.correct is None
    # The typed-failure result is persisted, so resume does not re-run it blindly.
    result_json = tmp_path / "python_code" / "p0000" / "sample-000" / "result.json"
    assert result_json.exists()
    assert "error" in json.loads(result_json.read_text())


def test_error_records_are_not_resumed(tmp_path: Path) -> None:
    # A typed-failure record means "not completed yet": a rerun must retry it, not
    # treat it as done forever (a single server hiccup must not become permanent).
    def broken_factory():
        raise RuntimeError("simulated vLLM drop")

    config = _config(k=1, limit=1)
    first = run_batch(
        config, workdir=tmp_path, problems=_problems()[:1], tool_executor_factory=broken_factory
    )
    assert {r.condition: r.termination_reason for r in first}["python_code"] == "error"

    again = run_batch(
        config, workdir=tmp_path, problems=_problems()[:1], tool_executor_factory=broken_factory
    )
    by_condition = {r.condition: r for r in again}
    assert by_condition["python_code"].resumed is False  # retried, not cached as done
    assert by_condition["no_tool"].resumed is True  # the good cell is still reused


def test_build_errors_are_loud_not_swallowed() -> None:
    # The batch builds the workflow OUTSIDE its typed-failure try (N3): a deterministic
    # setup error must surface immediately, not become a plausible "error" record. An
    # unknown condition is one such build-time error.
    import tempfile

    from alphaapollo.reasoning.session import build_store
    from alphaapollo.reasoning.workflows.build import build_vanilla_workflow

    with tempfile.TemporaryDirectory() as d:
        store = build_store(Path(d) / "t.jsonl", Path(d) / "art")
        with pytest.raises(ValueError):
            build_vanilla_workflow(
                _config(k=1, limit=1),
                condition="telepathy",  # not in evaluation.conditions
                session_id="p0",
                store=store,
            )
        store.close()


def test_resume_reruns_on_config_change(tmp_path: Path) -> None:
    run_batch(_config(k=1, limit=1), workdir=tmp_path, problems=_problems()[:1])
    # Same workdir, different config (max_rounds) => different digest => must rerun,
    # not report the stale results as the new experiment.
    changed = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1, limit=1),
        max_rounds=1,
    )
    again = run_batch(changed, workdir=tmp_path, problems=_problems()[:1])
    assert all(not r.resumed for r in again)


def test_rerun_does_not_duplicate_trajectory(tmp_path: Path) -> None:
    config = _config(k=1, limit=1)
    run_batch(config, workdir=tmp_path, problems=_problems()[:1])
    run_batch(config, workdir=tmp_path, problems=_problems()[:1], resume=False)
    traj = tmp_path / "no_tool" / "p0000" / "sample-000" / "traj.jsonl"
    types = [json.loads(line)["type"] for line in traj.read_text().splitlines()]
    assert types.count("ProblemUnderstood") == 1  # one episode, not appended


def _rec(
    pid: str,
    condition: str,
    seed: int,
    correct: bool | None,
    *,
    tool_failures: int = 0,
    python_failures: int = 0,
    python_repairs: int = 0,
) -> RunRecord:
    return RunRecord(
        problem_id=pid,
        problem_index=0,
        condition=condition,
        seed=seed,
        final_answer="x",
        correct=correct,
        verdict="pass",
        rounds=1,
        termination_reason="verifier_pass",
        solver_tool_calls=1 if condition.startswith("python_code") else 0,
        verifier_tool_calls=0,
        solver_tool_failures=tool_failures,
        verifier_tool_failures=0,
        solver_python_tool_failures=python_failures,
        verifier_python_tool_failures=0,
        solver_python_tool_repairs=python_repairs,
        verifier_python_tool_repairs=0,
        prompt_tokens=10,
        completion_tokens=5,
        wall_seconds=0.1,
        trajectory_location="loc",
        resumed=False,
    )


def test_report_pass_rates_and_paired_delta() -> None:
    # problem "1": python correct on both seeds, no_tool wrong on both -> b=2.
    # problem "2": both conditions correct on seed 0, both wrong on seed 1 -> concordant.
    records = [
        _rec("1", "python_code", 0, True),
        _rec("1", "python_code", 1, True),
        _rec("1", "no_tool", 0, False),
        _rec("1", "no_tool", 1, False),
        _rec("2", "python_code", 0, True),
        _rec("2", "python_code", 1, False),
        _rec("2", "no_tool", 0, True),
        _rec("2", "no_tool", 1, False),
    ]
    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=2)

    py = report["conditions"]["python_code"]
    no = report["conditions"]["no_tool"]
    assert py["pass_at_1"] == pytest.approx(3 / 4)
    assert no["pass_at_1"] == pytest.approx(1 / 4)
    assert py["pass_at_k"] == pytest.approx(1.0)  # both problems solved at least once
    assert no["pass_at_k"] == pytest.approx(0.5)  # only problem "2"

    paired = report["paired"]
    assert paired["mcnemar"]["b_python_only_correct"] == 2
    assert paired["mcnemar"]["c_no_tool_only_correct"] == 0
    assert paired["aggregate_pass_at_1_delta"] == pytest.approx(0.5)  # (+0.5 + +0.5)/2


def test_unscoreable_counts_against_pass_at_1() -> None:
    # pass@1 is plain sample accuracy: an unscoreable run counts against it (single
    # denominator over all runs), but is still reported separately.
    records = [
        _rec("1", "no_tool", 0, None),
        _rec("1", "no_tool", 1, True),
    ]
    summary = build_report(records, model="fake", config_digest="d", seed_base=0, k=2)[
        "conditions"
    ]["no_tool"]
    assert summary["n_unscoreable"] == 1
    assert summary["pass_at_1"] == pytest.approx(0.5)  # 1 correct / 2 runs
    assert summary["per_problem"]["1"]["pass_at_1"] == pytest.approx(0.5)  # same denominator


def test_feedback_ablation_reports_repair_success_rate() -> None:
    records = [
        _rec("1", "python_code", 0, True, python_failures=1, python_repairs=1),
        _rec("2", "python_code", 0, False, python_failures=1),
        _rec("1", "python_code_generic_feedback", 0, False, python_failures=1),
        _rec("2", "python_code_generic_feedback", 0, False, python_failures=1),
        _rec("1", "python_code_missing_feedback", 0, False, python_failures=1),
        _rec("2", "python_code_missing_feedback", 0, None, python_failures=1),
    ]

    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)

    assert report["feedback_ablation"] == {
        "primary_metric": "repair_success_rate",
        "definition": "failed Python calls whose next Python attempt succeeds",
        "differentiated": pytest.approx(0.5),
        "generic": pytest.approx(0.0),
        "missing": pytest.approx(0.0),
    }


def test_feedback_ablation_ignores_non_python_failures() -> None:
    records = [
        _rec("1", "python_code", 0, False, tool_failures=1),
        _rec("1", "python_code_generic_feedback", 0, False, tool_failures=1),
        _rec("1", "python_code_missing_feedback", 0, False, tool_failures=1),
    ]

    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)

    for condition in (
        "python_code",
        "python_code_generic_feedback",
        "python_code_missing_feedback",
    ):
        tool = report["conditions"][condition]["tool"]
        assert tool["solver_failures"] == 1
        assert tool["solver_python_failures"] == 0
        assert tool["repair_opportunities"] == 0
        assert tool["repair_successes"] == 0


def test_mcnemar_exact_values() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(3, 0) == pytest.approx(0.25)
    assert mcnemar_exact_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact_p(2, 2) == 1.0  # clamped
