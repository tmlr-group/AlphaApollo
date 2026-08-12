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

"""``on_fail``: a verifier sends work back, and code holds the budget.

A DAG cannot contain a cycle, and the cycle check is the ground every other safety
property in this layer stands on. So a retry is deliberately NOT a graph edge -- it
is a bounded replay the executor performs. What these tests pin is that the bound is
real (the cap decides, not the verdict), that the replay covers exactly the work the
verdict actually saw, and that every attempt survives in the trajectory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.execution import ToolResponse
from alphaapollo.reasoning.eval.batch import _metrics
from alphaapollo.reasoning.eval.trajectory_metrics import reduce_trajectory
from alphaapollo.reasoning.workflows.config import (
    AgentSpec,
    RetryPolicy,
    WorkflowConfigError,
    parse_config,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor
from alphaapollo.reasoning.workflows.graph import AgentNode, run_agent_graph, validate_graph
from tests.reasoning.workflow_test_support import ScriptedBackend, _config, _view, build_store

_MINIMAL = {"version": 1, "kind": "vanilla"}


def _pipeline(max_iterations: int = 2) -> list[AgentNode]:
    return [
        AgentNode(id="draft", role="solver", task="solve"),
        AgentNode(id="polish", role="solver", depends_on=("draft",), task="tidy"),
        AgentNode(
            id="check",
            role="verifier",
            depends_on=("polish",),
            on_fail=RetryPolicy(retry=("draft",), max_iterations=max_iterations),
        ),
        AgentNode(id="final", role="synthesis", depends_on=("polish", "check")),
    ]


def _run(tmp_path: Path, nodes, verdicts: list[str]):
    stream = iter(verdicts)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        outcome = run_agent_graph(
            _config(plan_mode="static", agents=(AgentSpec(id="p", role="solver"),)),
            _view(),
            nodes=nodes,
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=0,
            max_agents=32,
            max_depth=8,
            solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
            verifier_backend_factory=lambda _i: ScriptedBackend(
                lambda _m: next(stream, "VERDICT: PASS")
            ),
        )
    finally:
        store.close()
    events = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    return outcome, events


def _starts(events) -> list[str]:
    return [e["branch_id"] for e in events if e["type"] == "ProblemUnderstood"]


# ------------------------------------------------------------------- the happy path


def test_a_passing_verifier_never_replays(tmp_path: Path) -> None:
    """A graph that does not retry must be byte-identical to one written before
    ``on_fail`` existed -- same branch ids, no suffixes, no extra events."""

    outcome, events = _run(tmp_path, _pipeline(), ["VERDICT: PASS"])
    assert _starts(events) == ["node-0", "node-1", "node-2", "node-3"]
    assert not any(e["payload"].get("step") == "retry" for e in events)
    assert outcome.superseded_results == ()


def test_graph_persists_completed_turn_before_later_backend_error(tmp_path: Path) -> None:
    turns = iter(["<python_code>print(2 + 2)</python_code>"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        with pytest.raises(StopIteration):
            run_agent_graph(
                _config(plan_mode="static", agents=(AgentSpec(id="p", role="solver"),)),
                _view(),
                nodes=[AgentNode(id="draft", role="solver", tools=("python_code",))],
                condition="python_code",
                session_id="p0",
                store=store,
                seed=0,
                max_agents=32,
                max_depth=8,
                solver_backend_factory=lambda _i: ScriptedBackend(lambda _messages: next(turns)),
                verifier_backend_factory=lambda _i: ScriptedBackend("VERDICT: PASS"),
                tool_executor_factory=FakeToolExecutor,
            )
    finally:
        store.close()

    reduced = reduce_trajectory(tmp_path / "t.jsonl")
    assert reduced.solver_tool_calls == 1
    assert reduced.prompt_tokens > 0
    assert reduced.completion_tokens > 0


def test_a_failing_verifier_replays_and_then_stops_on_pass(tmp_path: Path) -> None:
    outcome, events = _run(tmp_path, _pipeline(), ["VERDICT: FAIL no units", "VERDICT: PASS"])
    # draft/polish/check again, then the sink once.
    assert _starts(events) == [
        "node-0",
        "node-1",
        "node-2",
        "node-0~1",
        "node-1~1",
        "node-2~1",
        "node-3",
    ]
    assert len(outcome.plan_audit["retries"]) == 1


def test_retry_metrics_include_superseded_python_attempts(tmp_path: Path) -> None:
    calls = 0

    def execute(request):
        nonlocal calls
        calls += 1
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout="4\n" if calls > 1 else "",
            stderr="" if calls > 1 else "NameError",
            exit_code=0 if calls > 1 else 1,
        )

    def solver_backend(_position):
        outputs = iter(
            [
                "<python_code>print(2+2)</python_code>",
                "done \\boxed{4}",
            ]
        )
        return ScriptedBackend(lambda _messages: next(outputs))

    verdicts = iter(["VERDICT: FAIL\nFEEDBACK: retry", "VERDICT: PASS"])
    nodes = [
        AgentNode(id="solve", role="solver", tools=("python_code",)),
        AgentNode(
            id="check",
            role="verifier",
            depends_on=("solve",),
            on_fail=RetryPolicy(retry=("solve",), max_iterations=1),
        ),
    ]
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        outcome = run_agent_graph(
            _config(plan_mode="static", agents=(AgentSpec(id="p", role="solver"),)),
            _view(),
            nodes=nodes,
            condition="python_code",
            session_id="retry-python",
            store=store,
            seed=0,
            solver_backend_factory=solver_backend,
            verifier_backend_factory=lambda _i: ScriptedBackend(lambda _messages: next(verdicts)),
            tool_executor_factory=lambda: FakeToolExecutor(execute),
        )
    finally:
        store.close()

    metrics = _metrics(outcome)
    persisted_metrics = reduce_trajectory(tmp_path / "t.jsonl")
    assert calls == 2
    assert len(outcome.branch_results) == 2
    assert len(outcome.superseded_results) == 2  # original solver + failing verifier
    assert metrics.solver_tool_calls == 2
    assert metrics.solver_tool_failures == 1
    assert metrics.solver_python_tool_failures == 1
    assert persisted_metrics.solver_tool_calls == 2
    assert persisted_metrics.solver_python_tool_failures == 1
    assert persisted_metrics.solver_python_tool_repairs == 0
    retained = (*outcome.superseded_results, *outcome.branch_results)
    assert metrics.prompt_tokens == sum(step.usage.prompt_tokens for step in retained)
    assert metrics.completion_tokens == sum(step.usage.completion_tokens for step in retained)
    assert metrics.prompt_tokens > sum(step.usage.prompt_tokens for step in outcome.branch_results)
    # A success in another graph invocation is not silently redefined as an
    # intra-agent Python repair; that metric-definition decision remains separate.
    assert metrics.solver_python_tool_repairs == 0
    summary = next(
        json.loads(line)["payload"]
        for line in (tmp_path / "t.jsonl").read_text().splitlines()
        if json.loads(line)["type"] == "SolutionPackaged"
    )
    assert summary["answer_branch_id"] == "node-0~1"
    assert summary["final_answer"] == "4"


def test_superseded_projection_does_not_read_a_future_verifier(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="solve", role="solver"),
        AgentNode(
            id="retry_check",
            role="verifier",
            depends_on=("solve",),
            on_fail=RetryPolicy(retry=("solve",), max_iterations=1),
        ),
        AgentNode(id="later_check", role="verifier", depends_on=("solve",)),
        AgentNode(
            id="final",
            role="synthesis",
            depends_on=("solve", "retry_check", "later_check"),
        ),
    ]

    outcome, _ = _run(
        tmp_path,
        nodes,
        ["VERDICT: FAIL\nFEEDBACK: retry", "VERDICT: PASS", "VERDICT: PASS"],
    )

    assert len(outcome.superseded_results) == 2
    assert outcome.final_answer == "4"


# ------------------------------------------------------------------------ the bound


def test_the_cap_decides_not_the_verdict(tmp_path: Path) -> None:
    """A verifier that never passes must not run forever: ``max_iterations`` is the
    budget, and it is spent whatever the verdict keeps saying."""

    outcome, events = _run(tmp_path, _pipeline(max_iterations=2), ["VERDICT: FAIL"] * 10)
    assert len(outcome.plan_audit["retries"]) == 2
    # draft + polish + check are replaced once per retry; the final projection keeps
    # the last version of each node and the metric-only history keeps both old waves.
    assert len(outcome.superseded_results) == 6
    assert _starts(events).count("node-0") == 1  # the first attempt...
    assert "node-0~1" in _starts(events) and "node-0~2" in _starts(events)
    assert "node-0~3" not in _starts(events)  # ...and exactly two replays


def test_the_run_still_answers_after_exhausting_its_retries(tmp_path: Path) -> None:
    """A run whose verifier never passes is a result, not a crash."""

    outcome, _ = _run(tmp_path, _pipeline(max_iterations=1), ["VERDICT: FAIL"] * 5)
    assert outcome.final_answer == "4"


# ------------------------------------------------------------- what gets replayed


def test_the_replay_covers_the_work_the_verdict_actually_saw(tmp_path: Path) -> None:
    """``polish`` sits between the retry target and the verifier, so it re-runs too:
    checking a fresh draft against a stale polish would compare mismatched work."""

    outcome, _ = _run(tmp_path, _pipeline(), ["VERDICT: FAIL", "VERDICT: PASS"])
    assert outcome.plan_audit["retries"][0]["replayed"] == ["draft", "polish", "check"]


def test_nodes_downstream_of_the_verifier_are_not_replayed(tmp_path: Path) -> None:
    """``final`` depends on ``polish`` but sits after the verifier: it has not run
    yet, so the outer pass reaches it once, with the surviving version."""

    outcome, events = _run(tmp_path, _pipeline(), ["VERDICT: FAIL", "VERDICT: PASS"])
    assert "final" not in outcome.plan_audit["retries"][0]["replayed"]
    assert _starts(events).count("node-3") == 1


def test_a_replayed_node_is_told_why(tmp_path: Path) -> None:
    """A node re-run without the reason would just re-roll the same work."""

    prompts: list[str] = []

    class Recorder(ScriptedBackend):
        def generate(self, request):  # type: ignore[override]
            prompts.append("\n".join(str(m.get("content", "")) for m in request.messages))
            return super().generate(request)

    # parse_verdict reads the reason from a FEEDBACK: line; a bare FAIL yields a generic
    # placeholder, which would make this test pass for the wrong reason.
    stream = iter(["VERDICT: FAIL\nFEEDBACK: the units are missing", "VERDICT: PASS"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        run_agent_graph(
            _config(plan_mode="static", agents=(AgentSpec(id="p", role="solver"),)),
            _view(),
            nodes=_pipeline(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=0,
            max_agents=32,
            max_depth=8,
            solver_backend_factory=lambda _i: Recorder("\\boxed{4}"),
            verifier_backend_factory=lambda _i: ScriptedBackend(
                lambda _m: next(stream, "VERDICT: PASS")
            ),
        )
    finally:
        store.close()
    replayed_prompt = prompts[2]  # draft's second attempt
    assert "REJECTED" in replayed_prompt
    assert "units are missing" in replayed_prompt
    assert "REJECTED" not in prompts[0]  # the first attempt is unchanged


def test_each_attempt_keeps_its_own_branch(tmp_path: Path) -> None:
    """Superseded work stays in the trajectory: an overwrite would erase the very
    thing a retry is worth recording."""

    _, events = _run(tmp_path, _pipeline(), ["VERDICT: FAIL", "VERDICT: PASS"])
    drafts = [e for e in events if e["branch_id"].startswith("node-0")]
    assert {e["branch_id"] for e in drafts} == {"node-0", "node-0~1"}


def test_a_replay_is_sampled_independently(tmp_path: Path) -> None:
    """Replaying with the identical seed would re-roll the same transcript against a
    sampling backend, and the retry would be theatre."""

    seeds: list[int | None] = []

    class SeedSpy(ScriptedBackend):
        def generate(self, request):  # type: ignore[override]
            seeds.append(request.provider_options.get("seed"))
            return super().generate(request)

    stream = iter(["VERDICT: FAIL", "VERDICT: PASS"])
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        run_agent_graph(
            _config(plan_mode="static", agents=(AgentSpec(id="p", role="solver"),)),
            _view(),
            nodes=_pipeline(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=100,
            max_agents=32,
            max_depth=8,
            solver_backend_factory=lambda _i: SeedSpy("\\boxed{4}"),
            verifier_backend_factory=lambda _i: ScriptedBackend(
                lambda _m: next(stream, "VERDICT: PASS")
            ),
        )
    finally:
        store.close()
    assert len(seeds) == len(set(seeds))


# ----------------------------------------------------------------- the audit trail


def test_every_replay_is_on_the_record_before_it_runs(tmp_path: Path) -> None:
    _, events = _run(tmp_path, _pipeline(), ["VERDICT: FAIL\nFEEDBACK: bad units", "VERDICT: PASS"])
    retries = [e for e in events if e["payload"].get("step") == "retry"]
    assert len(retries) == 1
    payload = retries[0]["payload"]
    assert payload["verifier"] == "check"
    assert payload["attempt"] == 1
    assert payload["max_iterations"] == 2
    assert payload["replayed"] == ["draft", "polish", "check"]
    assert any("bad units" in reason for reason in payload["feedback"])
    # Recorded before the replayed node's own first event.
    order = [e["branch_id"] for e in events]
    assert order.index("plan") < order.index("node-0~1")


def test_the_policy_is_in_the_topology_record(tmp_path: Path) -> None:
    """So a reader can see a graph could retry even on a run where it never did."""

    outcome, _ = _run(tmp_path, _pipeline(), ["VERDICT: PASS"])
    assert outcome.plan_audit["retry_policies"] == [
        {"verifier": "check", "retry": ["draft"], "max_iterations": 2}
    ]


# ------------------------------------------------------------------- config rules


def test_only_a_verifier_may_retry() -> None:
    """Only a verdict can fail; a solver has nothing to send back from."""

    with pytest.raises(WorkflowConfigError, match="only meaningful on a verifier"):
        parse_config(
            {
                **_MINIMAL,
                "workflow": {
                    "mode": "custom",
                    "agents": [{"id": "a", "role": "solver", "on_fail": {"retry": ["a"]}}],
                },
            }
        )


@pytest.mark.parametrize("value", [0, 6, 2.5, True, "2"])
def test_max_iterations_is_bounded_and_typed(value) -> None:
    with pytest.raises(WorkflowConfigError):
        parse_config(
            {
                **_MINIMAL,
                "plan_mode": "static",
                "agents": [
                    {"id": "d", "role": "solver"},
                    {
                        "id": "c",
                        "role": "verifier",
                        "depends_on": ["d"],
                        "on_fail": {"retry": ["d"], "max_iterations": value},
                    },
                ],
            }
        )


def test_a_verifier_may_only_replay_its_own_upstream() -> None:
    """Replaying a node this verdict never saw is a back-edge to somewhere it was
    never: the re-run work would be judged by a verdict about something else."""

    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver"),
        AgentNode(id="c", role="verifier", depends_on=("a",), on_fail=RetryPolicy(retry=("b",))),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b", "c")),
    ]
    result = validate_graph(nodes, max_agents=32, max_depth=8)
    assert not result.ok
    assert "does not depend on" in result.errors[0]


def test_retrying_an_unknown_node_is_rejected() -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(
            id="c", role="verifier", depends_on=("a",), on_fail=RetryPolicy(retry=("ghost",))
        ),
        AgentNode(id="s", role="synthesis", depends_on=("a", "c")),
    ]
    assert not validate_graph(nodes, max_agents=32, max_depth=8).ok


# -------------------------------------------------- exhausted retries stay visible


def _exhausting_config():
    """A graph whose verifier can never pass, with its retries capped."""

    return parse_config(
        {
            **_MINIMAL,
            "workflow": {
                "mode": "custom",
                "agents": [
                    {"id": "attempt", "role": "solver"},
                    {
                        "id": "audit",
                        "role": "verifier",
                        "depends_on": ["attempt"],
                        "on_fail": {"retry": ["attempt"], "max_iterations": 2},
                    },
                    {
                        "id": "final",
                        "role": "synthesis",
                        "depends_on": ["attempt", "audit"],
                    },
                ],
            },
            "evaluation": {"dataset": "aime2024_30", "conditions": ["no_tool"], "k": 1},
        }
    )


def _exhausted_outcome(tmp_path: Path):
    from alphaapollo.reasoning.eval.batch import _run_custom as _run_static

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        return _run_static(
            _exhausting_config(),
            _view(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=0,
            solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{42}"),
            verifier_backend_factory=lambda _i: ScriptedBackend("VERDICT: FAIL\nFEEDBACK: no"),
        )
    finally:
        store.close()


def test_a_run_that_never_passed_still_answers(tmp_path: Path) -> None:
    """The documented degrade: exhausting the budget is a result, not a crash."""

    outcome = _exhausted_outcome(tmp_path)
    assert outcome.final_answer == "42"
    assert len(outcome.plan_audit["retries"]) == 2  # the cap, spent


def test_exhausting_the_retries_is_recorded(tmp_path: Path) -> None:
    outcome = _exhausted_outcome(tmp_path)
    assert outcome.plan_audit["retries_exhausted"] == ["audit"]


def test_the_eval_row_marks_a_run_that_never_passed(tmp_path: Path) -> None:
    """The bug this closes: four failed attempts and a first-time pass produced the
    same row, because the sink is a synthesis node that no verifier ever judged. Any
    solve-rate over static graphs was optimistic by however often that happened."""

    from alphaapollo.reasoning.eval.batch import _metrics

    outcome = _exhausted_outcome(tmp_path)
    metrics = _metrics(outcome)
    assert metrics.retries_exhausted == ("audit",)
    # The answer node's own verdict is untouched -- a separate column, not a doctored
    # verdict, so the two facts stay independently readable.
    assert metrics.verdict == "none"


def test_the_report_states_it_rather_than_burying_it(tmp_path: Path) -> None:
    from alphaapollo.reasoning.eval.batch import RunRecord
    from alphaapollo.reasoning.eval.report import build_report, format_report_markdown

    record = RunRecord(
        problem_id="60",
        problem_index=0,
        condition="no_tool",
        seed=0,
        final_answer="42",
        correct=False,
        verdict="none",
        rounds=1,
        termination_reason="final",
        solver_tool_calls=0,
        verifier_tool_calls=0,
        solver_tool_failures=0,
        verifier_tool_failures=0,
        prompt_tokens=10,
        completion_tokens=5,
        wall_seconds=0.1,
        trajectory_location="t.jsonl",
        resumed=False,
        plan_mode="static",
        n_branches=3,
        retries_exhausted=("audit",),
    )
    report = build_report([record], model="local", config_digest="d", seed_base=0, k=1)
    block = report["plan_mode"]["retries_exhausted"]
    assert block["n_runs"] == 1
    assert block["n_correct"] == 0
    assert block["runs"][0]["verifiers"] == ["audit"]
    assert "retries exhausted: 1 run(s)" in format_report_markdown(report)


def test_the_column_round_trips_through_the_ledger(tmp_path: Path) -> None:
    """A resumed row must not quietly become a clean solve, so the column has to
    survive the JSON it is cached in."""

    from alphaapollo.reasoning.eval.batch import RunRecord

    record = RunRecord(
        problem_id="60",
        problem_index=0,
        condition="no_tool",
        seed=0,
        final_answer="42",
        correct=False,
        verdict="none",
        rounds=1,
        termination_reason="final",
        solver_tool_calls=0,
        verifier_tool_calls=0,
        solver_tool_failures=0,
        verifier_tool_failures=0,
        prompt_tokens=10,
        completion_tokens=5,
        wall_seconds=0.1,
        trajectory_location="t.jsonl",
        resumed=False,
        plan_mode="static",
        n_branches=3,
        retries_exhausted=("audit",),
    )
    data = json.loads(json.dumps(record.to_json()))
    assert data["retries_exhausted"] == ["audit"]


def test_a_clean_row_omits_the_column_entirely(tmp_path: Path) -> None:
    """Unset plan-mode columns are omitted rather than written as null, so a vanilla
    ledger stays byte-identical to the pre-#160 one and keeps resuming."""

    from alphaapollo.reasoning.eval.batch import RunRecord

    clean = RunRecord(
        problem_id="60",
        problem_index=0,
        condition="no_tool",
        seed=0,
        final_answer="204",
        correct=True,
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
        trajectory_location="t.jsonl",
        resumed=False,
    )
    assert "retries_exhausted" not in clean.to_json()
    assert "plan_mode" not in clean.to_json()
