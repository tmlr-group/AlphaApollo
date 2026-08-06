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

"""The plan layer's structural decision must be reconstructible from the trajectory.

A plan mode's whole claim is that *code*, not the model, decided the topology and
how the branch answers were combined. Without a record, that claim has no evidence:
a consensus run's final answer would appear from nowhere beside N branch answers,
and a template branch would be indistinguishable from a plain vanilla run except by
a ``branch_id`` string convention. These tests read the persisted trajectory only --
never the in-memory outcome -- because the trajectory is what Learning and Evolving
consume.
"""

from __future__ import annotations

import json
from pathlib import Path

from alphaapollo.reasoning.workflows.plan_modes import (
    run_consensus_workflow,
    run_template_workflow,
)
from tests.reasoning.test_plan_modes import (
    ScriptedBackend,
    _config,
    _view,
    build_store,
)


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _decisions(path: Path) -> list[dict]:
    return [e for e in _events(path) if e["type"] == "ProblemDecomposed"]


def _pass_verifier(_index: int) -> ScriptedBackend:
    return ScriptedBackend("VERDICT: PASS")


# ------------------------------------------------------------------------ template


def test_template_records_the_topology_it_chose(tmp_path: Path) -> None:
    config = _config(plan_mode="template", template_angles=("casework", "invariants"))
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_template_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    decisions = _decisions(tmp_path / "t.jsonl")
    assert len(decisions) == 1
    payload = decisions[0]["payload"]
    assert payload["plan_mode"] == "template"
    assert payload["n_branches"] == 2
    assert payload["angles"] == ["casework", "invariants"]
    assert payload["decided_by"] == "code"
    # Emitted beside the branches it governs, never inside one of them.
    assert decisions[0]["branch_id"] == "plan"


# ----------------------------------------------------------------------- consensus


def test_consensus_records_the_vote_that_produced_the_answer(tmp_path: Path) -> None:
    """The vote IS the answer for consensus, so it must be derivable from the file."""

    answers = ["\\boxed{204}", "\\boxed{204}", "\\boxed{7}"]
    config = _config(plan_mode="consensus", consensus_n=3)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend(answers[i]),
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    combine = [d for d in _decisions(tmp_path / "t.jsonl") if d["payload"].get("step") == "combine"]
    assert len(combine) == 1
    payload = combine[0]["payload"]
    assert payload["plan_mode"] == "consensus"
    assert payload["winner"] == outcome.final_answer == "204"
    assert payload["decided_by"] == "code"

    # The full tally is recorded, so a reader can recompute the winner themselves
    # rather than trusting the reported one.
    groups = {group["answer"]: group["count"] for group in payload["vote"]["groups"]}
    assert groups == {"204": 2, "7": 1}
    assert payload["vote"]["abstained"] == []
    assert payload["vote"]["total"] == 3


def test_consensus_records_abstentions_and_a_no_answer_outcome(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        # Both branches box a punctuation mark, which normalizes to nothing: every
        # branch abstains, so the run has no answer and the record must say so.
        solver_backend_factory=lambda _i: ScriptedBackend("Therefore \\boxed{.}"),
        verifier_backend_factory=_pass_verifier,
        store=store,
    )
    store.close()

    combine = [d for d in _decisions(tmp_path / "t.jsonl") if d["payload"].get("step") == "combine"]
    payload = combine[0]["payload"]
    assert outcome.final_answer is None
    assert payload["winner"] is None
    assert payload["vote"]["groups"] == []
    assert payload["vote"]["abstained"] == [0, 1]


# ------------------------------------------------------------------ config snapshot


def test_branch_snapshots_carry_the_plan_mode(tmp_path: Path) -> None:
    """Otherwise a template branch and a vanilla run are indistinguishable."""

    config = _config(plan_mode="consensus", consensus_n=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    understood = [e for e in _events(tmp_path / "t.jsonl") if e["type"] == "ProblemUnderstood"]
    assert len(understood) == 2
    for event in understood:
        snapshot = event["payload"]["config_snapshot"]
        assert snapshot["plan_mode"] == "consensus"
        assert snapshot["consensus_n"] == 2
        # Mode-specific knobs ride along only when they apply.
        assert "template_angles" not in snapshot


def test_vanilla_snapshot_stays_vanilla_and_carries_no_mode_knobs(tmp_path: Path) -> None:
    """Non-regression: a vanilla run's snapshot gains the mode name and nothing else."""

    from alphaapollo.reasoning.workflows.build import build_vanilla_workflow

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    workflow = build_vanilla_workflow(
        _config(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend=ScriptedBackend("\\boxed{4}"),
        verifier_backend=ScriptedBackend("VERDICT: PASS"),
    )
    workflow.run(_view())
    store.close()

    assert _decisions(tmp_path / "t.jsonl") == []  # no plan layer ran
    understood = [e for e in _events(tmp_path / "t.jsonl") if e["type"] == "ProblemUnderstood"]
    snapshot = understood[0]["payload"]["config_snapshot"]
    assert snapshot["plan_mode"] == "vanilla"
    for knob in ("consensus_n", "template_angles", "dynamic_max_agents", "dynamic_max_depth"):
        assert knob not in snapshot


# ------------------------------------------------------------------------- dynamic


def test_dynamic_records_the_accepted_plan_before_running_it(tmp_path: Path) -> None:
    from alphaapollo.reasoning.workflows.plan_modes import run_dynamic_workflow

    plan = '[{"id": "a", "task": "do a", "depends_on": []}]'
    config = _config(plan_mode="dynamic", dynamic_max_agents=4, dynamic_max_depth=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_dynamic_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend(plan if i == 0 else "\\boxed{4}"),
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    decisions = _decisions(tmp_path / "t.jsonl")
    assert len(decisions) == 1
    payload = decisions[0]["payload"]
    assert payload["plan_mode"] == "dynamic"
    assert payload["outcome"] == "valid"
    assert payload["max_agents"] == 4 and payload["max_depth"] == 2
    assert [t["id"] for t in payload["tasks"]] == ["a"]
    # Branch ids are code-minted; the model's proposed id is data, not a path.
    assert [t["branch_id"] for t in payload["tasks"]] == ["task-0"]


def test_dynamic_records_why_a_rejected_plan_fell_back(tmp_path: Path) -> None:
    from alphaapollo.reasoning.workflows.plan_modes import run_dynamic_workflow

    over_cap = json.dumps([{"id": f"t{i}", "task": "x", "depends_on": []} for i in range(9)])
    config = _config(plan_mode="dynamic", dynamic_max_agents=2, dynamic_max_depth=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_dynamic_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        # Both the initial plan and the repair are over the cap, so the run falls back.
        solver_backend_factory=lambda i: ScriptedBackend(over_cap if i in (0, 1) else "\\boxed{4}"),
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    payload = _decisions(tmp_path / "t.jsonl")[0]["payload"]
    assert payload["outcome"] == "fallback"
    assert payload["tasks"] == []
    assert [a["kind"] for a in payload["attempts"]] == ["initial", "repair"]
    assert all(a["accepted"] is False for a in payload["attempts"])
    # The reason is on record, not just the refusal.
    assert any("at most 2 are allowed" in err for err in payload["attempts"][0]["errors"])
    assert outcome.final_answer == "4"  # the fallback still answered


# ------------------------------------------------------------------- cost honesty


def test_dynamic_cost_columns_include_the_planner_calls(tmp_path: Path) -> None:
    """A planner attempt is a real solver+verifier round; excluding it would make
    ``dynamic`` look systematically cheaper than it is in the paired token
    comparison, and a rejected-then-fallback run would report one vanilla run's cost
    after paying for three."""

    from alphaapollo.reasoning.eval.batch import _metrics
    from alphaapollo.reasoning.workflows.plan_modes import run_dynamic_workflow

    over_cap = json.dumps([{"id": f"t{i}", "task": "x", "depends_on": []} for i in range(9)])
    config = _config(plan_mode="dynamic", dynamic_max_agents=2, dynamic_max_depth=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_dynamic_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        # Both attempts rejected: two planner runs are paid for, then the fallback.
        solver_backend_factory=lambda i: ScriptedBackend(over_cap if i in (0, 1) else "\\boxed{4}"),
        verifier_backend_factory=_pass_verifier,
        seed=0,
    )
    store.close()

    assert len(outcome.planner_results) == 2
    metrics = _metrics(outcome)
    paid = sum(
        r.usage.prompt_tokens + r.usage.completion_tokens
        for r in (*outcome.planner_results, *outcome.branch_results)
    )
    assert metrics.prompt_tokens + metrics.completion_tokens == paid
    # The planner runs are overhead, not branches: the topology stays honest too.
    assert metrics.n_branches == len(outcome.branch_results) == 1
