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

"""Plan modes through the resumable batch runner, the report, and the CLI (#160 A3).

The properties under test are the ones a mislabeled or half-resumed experiment
would violate: vanilla stays byte-identical, a plan-mode cell keeps the same run
id and per-run layout, resume never reruns a completed plan-mode sample, the vote
reaches the report, and a mode with no runner fails loud instead of degrading to
vanilla under a non-vanilla label.
"""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.eval.aime import AimeProblem
from alphaapollo.reasoning.eval.batch import RunRecord, run_batch, supported_plan_modes
from alphaapollo.reasoning.eval.report import build_report, format_report_markdown
from alphaapollo.reasoning.workflows.config import (
    PLAN_MODES,
    AgentSpec,
    EvaluationConfig,
    RetryPolicy,
    RoleConfig,
    ToolConfig,
    WorkflowConfig,
)

_CLI_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_vanilla_workflow.py"


def _config(
    *,
    plan_mode: str = "vanilla",
    consensus_n: int = 3,
    template_angles: tuple[str, ...] = ("direct computation", "algebraic manipulation"),
    k: int = 1,
    limit: int = 2,
    conditions: tuple[str, ...] = ("no_tool", "python_code"),
) -> WorkflowConfig:
    return WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=()),
        evaluation=EvaluationConfig(conditions=conditions, k=k, limit=limit, concurrency=1),
        max_rounds=2,
        plan_mode=plan_mode,
        consensus_n=consensus_n,
        template_angles=template_angles,
    )


def _problems() -> list[AimeProblem]:
    return [
        AimeProblem(id="a", problem="1+1?", gold_answer="2", year="2024", url=""),
        AimeProblem(id="b", problem="2+2?", gold_answer="4", year="2024", url=""),
    ]


def _load_cli() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_run_vanilla_workflow_cli_a3", _CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result_paths(root: Path) -> list[Path]:
    return sorted(root.glob("*/p*/sample-*/result.json"))


# --------------------------------------------------------------------------------
# vanilla non-regression: plan_mode unset must change nothing at all
# --------------------------------------------------------------------------------

_PRE_PLAN_MODE_KEYS = {
    "problem_id",
    "problem_index",
    "condition",
    "seed",
    "final_answer",
    "correct",
    "verdict",
    "rounds",
    "termination_reason",
    "solver_tool_calls",
    "verifier_tool_calls",
    "solver_tool_failures",
    "verifier_tool_failures",
    "prompt_tokens",
    "completion_tokens",
    "wall_seconds",
    "trajectory_location",
    "gold_answer",
    "config_digest",
    "problem_fingerprint",
}


def test_vanilla_ledger_and_report_carry_no_plan_mode_keys(tmp_path: Path) -> None:
    records = run_batch(_config(), workdir=tmp_path, problems=_problems())
    assert len(records) == 2 * 2 * 1
    assert all(r.plan_mode is None and r.n_branches is None and r.vote is None for r in records)

    for path in _result_paths(tmp_path):
        # The eval ledger of a vanilla run must be exactly the pre-#160 key set --
        # not even a null plan_mode -- or an existing workdir stops resuming.
        assert set(json.loads(path.read_text(encoding="utf-8"))) == _PRE_PLAN_MODE_KEYS

    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)
    assert "plan_mode" not in report
    assert "Plan mode" not in format_report_markdown(report)


def test_vanilla_run_ids_are_unchanged_and_resume(tmp_path: Path) -> None:
    config = _config()
    run_batch(config, workdir=tmp_path, problems=_problems())
    assert [p.relative_to(tmp_path).as_posix() for p in _result_paths(tmp_path)] == [
        "no_tool/p0000/sample-000/result.json",
        "no_tool/p0001/sample-000/result.json",
        "python_code/p0000/sample-000/result.json",
        "python_code/p0001/sample-000/result.json",
    ]
    again = run_batch(config, workdir=tmp_path, problems=_problems())
    assert all(r.resumed for r in again)


# --------------------------------------------------------------------------------
# consensus and template through the matrix
# --------------------------------------------------------------------------------


def test_consensus_batch_produces_one_voted_record_per_cell(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=3)
    records = run_batch(config, workdir=tmp_path, problems=_problems())

    assert len(records) == 4  # 2 problems x 2 conditions x k=1: matrix size is unchanged
    for record in records:
        assert record.plan_mode == "consensus"
        assert record.n_branches == 3
        assert record.vote is not None
        assert record.vote["total"] == 3
        # The offline fake answers identically on every branch: one unanimous class.
        assert record.vote["winner"] == record.final_answer
        assert [g["count"] for g in record.vote["groups"]] == [3]
        assert record.vote["groups"][0]["branches"] == [0, 1, 2]

    # Same per-run layout and run ids as vanilla: one run dir per cell, one traj.
    assert [p.relative_to(tmp_path).as_posix() for p in _result_paths(tmp_path)] == [
        "no_tool/p0000/sample-000/result.json",
        "no_tool/p0001/sample-000/result.json",
        "python_code/p0000/sample-000/result.json",
        "python_code/p0001/sample-000/result.json",
    ]
    payload = json.loads((tmp_path / "no_tool/p0000/sample-000/result.json").read_text())
    assert payload["plan_mode"] == "consensus"
    assert payload["vote"]["winner"] == payload["final_answer"]
    assert payload["n_branches"] == 3


def test_template_batch_produces_branch_and_synthesis_artifacts(tmp_path: Path) -> None:
    config = _config(plan_mode="template", template_angles=("angle one", "angle two"))
    records = run_batch(config, workdir=tmp_path, problems=_problems()[:1])

    assert len(records) == 2  # 1 problem x 2 conditions
    for record in records:
        assert record.plan_mode == "template"
        assert record.n_branches == 2
        assert record.vote is None  # template combines by synthesis, not by vote
        assert record.final_answer is not None

    run_dir = tmp_path / "no_tool" / "p0000" / "sample-000"
    assert (run_dir / "result.json").exists()
    events = [json.loads(line) for line in (run_dir / "traj.jsonl").read_text().splitlines()]
    # Every branch AND the synthesis step wrote into this cell's single trajectory,
    # alongside the "plan" record carrying the code-owned structural decision.
    branches = {e.get("branch_id") for e in events}
    assert branches == {"plan", "branch-0", "branch-1", "synthesis"}
    assert sum(1 for e in events if e["type"] == "ProblemUnderstood") == 3
    # The topology is reconstructible from the trajectory alone, not just from the
    # in-memory outcome: a reader can tell a template branch from a vanilla run.
    decomposed = [e for e in events if e["type"] == "ProblemDecomposed"]
    assert len(decomposed) == 1
    assert decomposed[0]["payload"]["plan_mode"] == "template"
    assert decomposed[0]["payload"]["n_branches"] == 2


# --------------------------------------------------------------------------------
# resume under a plan mode
# --------------------------------------------------------------------------------


def test_resume_does_not_rerun_completed_plan_mode_samples(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=2)
    first = run_batch(config, workdir=tmp_path, problems=_problems())
    assert all(not r.resumed for r in first)

    before = {p: p.read_bytes() for p in tmp_path.glob("*/p*/sample-*/traj.jsonl")}
    again = run_batch(config, workdir=tmp_path, problems=_problems())

    assert all(r.resumed for r in again)
    # Resume means "did not run", not "ran again and agreed": the trajectories of the
    # completed cells must be untouched byte-for-byte.
    assert {p: p.read_bytes() for p in tmp_path.glob("*/p*/sample-*/traj.jsonl")} == before
    # The resumed rows still carry their plan-mode evidence (read back from disk).
    assert all(r.plan_mode == "consensus" and r.n_branches == 2 for r in again)
    assert all(r.vote is not None for r in again)


def test_interrupted_plan_mode_run_only_reruns_the_lost_cell(tmp_path: Path) -> None:
    config = _config(plan_mode="template", template_angles=("angle one",))
    run_batch(config, workdir=tmp_path, problems=_problems())

    # Simulate an interruption: one cell never got its result.json written.
    lost = tmp_path / "python_code" / "p0001" / "sample-000"
    (lost / "result.json").unlink()

    again = run_batch(config, workdir=tmp_path, problems=_problems())
    reran = {(r.problem_id, r.condition) for r in again if not r.resumed}
    assert reran == {("b", "python_code")}
    assert sum(1 for r in again if r.resumed) == 3


def test_a_plan_mode_run_does_not_resume_a_vanilla_result(tmp_path: Path) -> None:
    # The same cell path under a different mode is a different experiment: reusing the
    # vanilla row would report a consensus number that no vote ever produced.
    run_batch(_config(), workdir=tmp_path, problems=_problems())
    switched = run_batch(
        _config(plan_mode="consensus", consensus_n=2), workdir=tmp_path, problems=_problems()
    )
    assert all(not r.resumed for r in switched)
    assert all(r.plan_mode == "consensus" for r in switched)

    # ...and back the other way: a consensus row must not be resumed as vanilla.
    back = run_batch(_config(), workdir=tmp_path, problems=_problems())
    assert all(not r.resumed and r.plan_mode is None for r in back)


def test_switching_between_plan_modes_reruns(tmp_path: Path) -> None:
    run_batch(
        _config(plan_mode="template", template_angles=("angle one",)),
        workdir=tmp_path,
        problems=_problems()[:1],
    )
    consensus = run_batch(
        _config(plan_mode="consensus", consensus_n=2), workdir=tmp_path, problems=_problems()[:1]
    )
    assert all(not r.resumed for r in consensus)


def test_plan_mode_shards_partition_the_matrix(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=2)
    shards = [
        run_batch(config, workdir=tmp_path, problems=_problems(), shard=(i, 2)) for i in range(2)
    ]
    cells = [{(r.problem_id, r.condition, r.seed) for r in s} for s in shards]
    assert cells[0].isdisjoint(cells[1])
    assert len(cells[0] | cells[1]) == 4


# --------------------------------------------------------------------------------
# unwired modes fail loud
# --------------------------------------------------------------------------------


def test_supported_plan_modes_is_the_single_seam() -> None:
    # Every mode the config accepts must have a runner: a mode that parses but cannot
    # run is the failure this seam exists to prevent, and it would otherwise surface
    # only when a batch is launched. Pinned against PLAN_MODES rather than a literal
    # so adding a mode to the config enum without wiring it fails here.
    assert supported_plan_modes() == set(PLAN_MODES)
    assert supported_plan_modes() == {"vanilla", "template", "consensus", "dynamic", "static"}


def test_batch_refuses_an_unwired_plan_mode(tmp_path: Path) -> None:
    config = _config()
    # A mode that parses but has no runner entry (what a config would look like the
    # moment a new mode is added to the config enum but not to the runner table).
    object.__setattr__(config, "plan_mode", "not_wired_yet")
    with pytest.raises(ValueError, match="not_wired_yet"):
        run_batch(config, workdir=tmp_path, problems=_problems())
    assert not _result_paths(tmp_path)  # refused before doing any work


def test_build_errors_stay_loud_under_a_plan_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A deterministic setup mistake must crash the batch, not become one plausible
    # "error" record per cell across the whole matrix -- also under a plan mode, where
    # the per-branch builds happen inside the (workflows-owned) runner.
    import alphaapollo.reasoning.eval.batch as batch_module

    def exploding_build(*args: Any, **kwargs: Any):
        raise ValueError("condition 'telepathy' not in config conditions")

    monkeypatch.setattr(batch_module, "build_vanilla_workflow", exploding_build)
    with pytest.raises(ValueError, match="telepathy"):
        run_batch(
            _config(plan_mode="consensus", consensus_n=2),
            workdir=tmp_path,
            problems=_problems()[:1],
        )


def test_cli_refuses_an_unwired_plan_mode(tmp_path: Path, capsys: Any) -> None:
    cli = _load_cli()
    config = _config(conditions=("no_tool",))
    object.__setattr__(config, "plan_mode", "not_wired_yet")
    cli.parse_config = lambda _raw: config  # the config layer may accept it; the CLI must not

    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    workdir = tmp_path / "workdir"
    code = cli.main(["--config", str(config_path), "--workdir", str(workdir)])

    assert code == 2
    err = capsys.readouterr().err
    assert "config error" in err and "not_wired_yet" in err
    assert not workdir.exists()  # refused before doing any work


# --------------------------------------------------------------------------------
# the report surfaces the mode and the votes
# --------------------------------------------------------------------------------


def _rec(
    pid: str,
    seed: int,
    *,
    correct: bool | None,
    plan_mode: str | None = None,
    n_branches: int | None = None,
    vote: dict[str, Any] | None = None,
    final_answer: str | None = "x",
) -> RunRecord:
    return RunRecord(
        problem_id=pid,
        problem_index=0,
        condition="no_tool",
        seed=seed,
        final_answer=final_answer,
        correct=correct,
        verdict="pass",
        rounds=1,
        termination_reason="verifier_pass",
        solver_tool_calls=0,
        verifier_tool_calls=0,
        solver_tool_failures=0,
        verifier_tool_failures=0,
        prompt_tokens=10,
        completion_tokens=5,
        wall_seconds=0.1,
        trajectory_location="loc",
        resumed=False,
        plan_mode=plan_mode,
        n_branches=n_branches,
        vote=vote,
    )


def _vote(groups: list[tuple[str, list[int]]], abstained: list[int], winner: str | None) -> dict:
    return {
        "groups": [
            {"answer": answer, "normalized": answer, "count": len(branches), "branches": branches}
            for answer, branches in groups
        ],
        "abstained": abstained,
        "total": sum(len(b) for _a, b in groups) + len(abstained),
        "winner": winner,
    }


def test_report_surfaces_mode_and_per_run_vote_outcomes() -> None:
    records = [
        _rec(
            "1",
            0,
            correct=True,
            plan_mode="consensus",
            n_branches=3,
            vote=_vote([("4", [0, 1, 2])], [], "4"),
            final_answer="4",
        ),
        _rec(
            "2",
            0,
            correct=False,
            plan_mode="consensus",
            n_branches=3,
            vote=_vote([("5", [0, 2]), ("6", [1])], [], "5"),
            final_answer="5",
        ),
        _rec(
            "3",
            0,
            correct=None,
            plan_mode="consensus",
            n_branches=3,
            vote=_vote([], [0, 1, 2], None),
            final_answer=None,
        ),
    ]
    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)

    plan = report["plan_mode"]
    assert plan["modes"] == {"consensus": 3}
    assert plan["n_plan_mode_runs"] == 3
    assert plan["n_vanilla_runs"] == 0
    assert plan["branches_per_run"] == [3]
    assert plan["total_branches"] == 9

    consensus = plan["consensus"]
    assert consensus["n_votes"] == 3
    assert consensus["n_unanimous"] == 1
    assert consensus["n_split"] == 1
    assert consensus["n_no_winner"] == 1
    assert consensus["n_with_abstentions"] == 1

    by_problem = {row["problem_id"]: row for row in consensus["runs"]}
    assert by_problem["1"]["winner"] == "4"
    assert by_problem["1"]["groups"] == [{"answer": "4", "count": 3, "branches": [0, 1, 2]}]
    assert by_problem["2"]["groups"] == [
        {"answer": "5", "count": 2, "branches": [0, 2]},
        {"answer": "6", "count": 1, "branches": [1]},
    ]
    assert by_problem["3"]["winner"] is None
    assert by_problem["3"]["abstained"] == [0, 1, 2]

    # The existing per-condition shape is untouched by the new block.
    assert report["conditions"]["no_tool"]["n_runs"] == 3
    assert report["conditions"]["no_tool"]["n_unscoreable"] == 1

    markdown = format_report_markdown(report)
    assert "## Plan mode" in markdown
    assert "consensus=3" in markdown
    assert "5 x2, 6 x1" in markdown
    assert "none" in markdown  # the winner-less run is shown, not dropped


def test_report_plan_mode_block_for_template_has_no_vote_section() -> None:
    records = [_rec("1", 0, correct=True, plan_mode="template", n_branches=2)]
    plan = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)["plan_mode"]
    assert plan["modes"] == {"template": 1}
    assert "consensus" not in plan
    assert "Consensus votes" not in format_report_markdown(
        build_report(records, model="fake", config_digest="d", seed_base=0, k=1)
    )


def test_end_to_end_cli_consensus_run(tmp_path: Path) -> None:
    cli = _load_cli()
    config_path = tmp_path / "config.json"
    workdir = tmp_path / "workdir"
    config_path.write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "vanilla",
                "max_rounds": 1,
                "plan_mode": "consensus",
                "consensus_n": 2,
                "solver": {"backend": "fake"},
                "verifier": {"backend": "fake"},
                "tools": {"solver": ["python_code"], "verifier": []},
                "evaluation": {"conditions": ["no_tool"], "k": 1, "limit": 2, "concurrency": 1},
            }
        ),
        encoding="utf-8",
    )

    assert cli.main(["--config", str(config_path), "--workdir", str(workdir), "--quiet"]) == 0

    report = json.loads((workdir / "report.json").read_text(encoding="utf-8"))
    assert report["plan_mode"]["modes"] == {"consensus": 2}
    assert report["plan_mode"]["consensus"]["n_votes"] == 2
    assert "## Plan mode" in (workdir / "report.md").read_text(encoding="utf-8")
    assert len(_result_paths(workdir)) == 2

    # Re-running the same command resumes: no completed sample is run twice.
    before = {p: p.read_bytes() for p in workdir.glob("*/p*/sample-*/traj.jsonl")}
    assert cli.main(["--config", str(config_path), "--workdir", str(workdir), "--quiet"]) == 0
    assert {p: p.read_bytes() for p in workdir.glob("*/p*/sample-*/traj.jsonl")} == before


def test_a_batch_row_carries_an_exhausted_retry_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The middle of the chain, which the unit tests on either side do not cover.

    A verifier that never passes still yields an answer -- the documented degrade --
    so the cell's row has to say so, or a solve-rate over static graphs counts four
    failed attempts as a clean solve. Exercises run_batch itself: outcome ->
    _metrics -> RunRecord -> result.json -> report.
    """

    from alphaapollo.common.generation.types import GenerationCandidate, GenerationResponse
    from alphaapollo.reasoning.eval import batch as batch_module

    class _AlwaysFail:
        def generate(self, request):
            return GenerationResponse(
                candidates=(GenerationCandidate(content="VERDICT: FAIL\nFEEDBACK: never"),)
            )

    original = batch_module._run_static

    def failing_static(config, problem, **kwargs):
        # The offline fake verifier passes, so the failing path needs a scripted one.
        kwargs["verifier_backend_factory"] = lambda _i: _AlwaysFail()
        return original(config, problem, **kwargs)

    monkeypatch.setitem(batch_module._PLAN_MODE_RUNNERS, "static", failing_static)

    config = WorkflowConfig(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=(), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool",), k=1, limit=1, concurrency=1),
        max_rounds=1,
        plan_mode="static",
        agents=(
            AgentSpec(id="attempt", role="solver"),
            AgentSpec(
                id="audit",
                role="verifier",
                depends_on=("attempt",),
                on_fail=RetryPolicy(retry=("attempt",), max_iterations=1),
            ),
            AgentSpec(id="final", role="synthesis", depends_on=("attempt", "audit")),
        ),
    )
    records = run_batch(config, workdir=tmp_path, problems=_problems()[:1])

    assert len(records) == 1
    record = records[0]
    assert record.final_answer is not None  # it still answered
    assert record.retries_exhausted == ("audit",)

    written = json.loads(_result_paths(tmp_path)[0].read_text())
    assert written["retries_exhausted"] == ["audit"]

    report = build_report(records, model="fake", config_digest="d", seed_base=0, k=1)
    assert report["plan_mode"]["retries_exhausted"]["n_runs"] == 1
    assert "retries exhausted: 1 run(s)" in format_report_markdown(report)
