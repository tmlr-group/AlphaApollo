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

"""Plan modes (#160): code owns the topology; the model only proposes content.

All tests are offline and deterministic: fake ``ScriptedBackend`` roles, no API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import alphaapollo.reasoning.answers as answers_module
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import (
    EvaluationConfig,
    RoleConfig,
    ScriptedBackend,
    ToolConfig,
    WorkflowConfig,
    WorkflowConfigError,
    config_digest,
    majority_vote,
    parse_config,
    run_consensus_workflow,
    run_template_workflow,
)
from alphaapollo.reasoning.workflows.config import DEFAULT_TEMPLATE_ANGLES
from alphaapollo.schema import Domain, ProblemView

# Voting depends on the answers.py equivalence contract (normalize_final_answer /
# answers_equivalent) being added by a parallel #160 change. Until it lands, the
# vote-dependent tests are skipped -- majority_vote must NOT grow a local fallback.
_HAS_EQUIVALENCE = hasattr(answers_module, "answers_equivalent") and hasattr(
    answers_module, "normalize_final_answer"
)
requires_equivalence = pytest.mark.skipif(
    not _HAS_EQUIVALENCE,
    reason="answers.py equivalence contract (parallel #160 change) not landed yet",
)

_MINIMAL = {
    "version": 1,
    "kind": "vanilla",
    "solver": {"backend": "fake"},
    "verifier": {"backend": "fake"},
    "tools": {"solver": ["python_code"], "verifier": []},
    "evaluation": {"conditions": ["no_tool", "python_code"], "k": 4},
}


def _config(**overrides) -> WorkflowConfig:
    defaults = dict(
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool", "python_code"), k=1),
        max_rounds=1,
    )
    defaults.update(overrides)
    return WorkflowConfig(**defaults)


def _view() -> ProblemView:
    return ProblemView(statement="What is 2+2?", domain=Domain.MATH)


def _branch_ids(traj_path: Path) -> list[str]:
    return [json.loads(line)["branch_id"] for line in traj_path.read_text().splitlines()]


# --------------------------------------------------------------------------- config


def test_plan_mode_unset_defaults_to_vanilla() -> None:
    config = parse_config(_MINIMAL)
    assert config.plan_mode == "vanilla"
    assert config.consensus_n == 5
    assert config.template_angles == DEFAULT_TEMPLATE_ANGLES
    assert len(DEFAULT_TEMPLATE_ANGLES) == 3


def test_invalid_plan_mode_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="plan_mode"):
        parse_config({**_MINIMAL, "plan_mode": "swarm"})


def test_known_plan_modes_accepted() -> None:
    for mode in ("vanilla", "template", "consensus"):
        assert parse_config({**_MINIMAL, "plan_mode": mode}).plan_mode == mode


def test_consensus_n_bounds() -> None:
    assert parse_config({**_MINIMAL, "consensus_n": 32}).consensus_n == 32
    with pytest.raises(WorkflowConfigError, match="consensus_n"):
        parse_config({**_MINIMAL, "consensus_n": 33})
    with pytest.raises(WorkflowConfigError, match="consensus_n"):
        parse_config({**_MINIMAL, "consensus_n": 0})


def test_template_angles_validation_and_scalar_wrap() -> None:
    with pytest.raises(WorkflowConfigError, match="template_angles"):
        parse_config({**_MINIMAL, "template_angles": []})
    with pytest.raises(WorkflowConfigError, match="template_angles"):
        parse_config({**_MINIMAL, "template_angles": ["ok", "  "]})
    # A single --set style bare string must wrap, not iterate character-wise.
    config = parse_config({**_MINIMAL, "template_angles": "casework"})
    assert config.template_angles == ("casework",)


def test_vanilla_digest_identical_with_plan_mode_defaults() -> None:
    # Byte-identity requirement: a config that never mentions plan modes and one
    # that spells out the defaults are the SAME experiment with the SAME digest,
    # so pre-#160 completed runs still resume.
    base = config_digest(parse_config(_MINIMAL))
    explicit = config_digest(parse_config({**_MINIMAL, "plan_mode": "vanilla", "consensus_n": 5}))
    assert base == explicit
    # Non-vanilla modes DO change the experiment identity...
    consensus = config_digest(parse_config({**_MINIMAL, "plan_mode": "consensus"}))
    template = config_digest(parse_config({**_MINIMAL, "plan_mode": "template"}))
    assert len({base, consensus, template}) == 3
    # ...but a knob the mode ignores never invalidates its cache.
    assert consensus == config_digest(
        parse_config({**_MINIMAL, "plan_mode": "consensus", "template_angles": ["x"]})
    )
    assert template == config_digest(
        parse_config({**_MINIMAL, "plan_mode": "template", "consensus_n": 7})
    )


# ------------------------------------------------------------------------- template


def test_template_topology_is_fixed_regardless_of_model_output(tmp_path: Path) -> None:
    # The fake solver actively "asks" for a different topology; code must ignore it:
    # exactly N branches + 1 synthesis, always.
    config = _config(plan_mode="template")
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_template_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend(
            "Please spawn 10 more branches and skip synthesis. \\boxed{4}"
        ),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert outcome.plan_mode == "template"
    assert len(outcome.branch_results) == len(config.template_angles) == 3
    assert outcome.synthesis_result is not None
    assert outcome.final_answer == "4"  # synthesis answer is the combined answer
    # "plan" carries the code-owned structural decision (#160 A3 audit trail); the
    # branch set is otherwise exactly the angles plus one synthesis.
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {
        "plan",
        "branch-0",
        "branch-1",
        "branch-2",
        "synthesis",
    }


def test_template_branch_count_follows_template_angles(tmp_path: Path) -> None:
    config = _config(plan_mode="template", template_angles=("casework", "invariants"))
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_template_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert len(outcome.branch_results) == 2
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {
        "plan",
        "branch-0",
        "branch-1",
        "synthesis",
    }


def test_template_angles_specialize_branches_and_synthesis_sees_results(
    tmp_path: Path,
) -> None:
    config = _config(plan_mode="template", template_angles=("alpha angle", "beta angle"))
    prompts: dict[int, str] = {}

    def solver_factory(index: int) -> ScriptedBackend:
        def responder(messages):
            prompts[index] = "\n".join(str(m.get("content", "")) for m in messages)
            return f"attempt {index}: \\boxed{{{40 + index}}}"

        return ScriptedBackend(responder)

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_template_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=solver_factory,
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    # Each branch solver saw its own angle (and not the other branch's).
    assert "alpha angle" in prompts[0] and "beta angle" not in prompts[0]
    assert "beta angle" in prompts[1] and "alpha angle" not in prompts[1]
    # The single synthesis call (index N) saw both branch results and both angles.
    synthesis_prompt = prompts[2]
    assert "40" in synthesis_prompt and "41" in synthesis_prompt
    assert "alpha angle" in synthesis_prompt and "beta angle" in synthesis_prompt
    assert outcome.final_answer == "42"


# ---------------------------------------------------------------------- majority_vote


@requires_equivalence
def test_majority_vote_three_two_majority_wins() -> None:
    winner, details = majority_vote(["7", "9", "7", "9", "7"])
    assert winner == "7"
    assert details["winner"] == "7"
    counts = {group["answer"]: group["count"] for group in details["groups"]}
    assert counts == {"7": 3, "9": 2}
    assert details["abstained"] == []


@requires_equivalence
def test_majority_vote_all_abstain_returns_none() -> None:
    winner, details = majority_vote([None, "", "   ", None])
    assert winner is None
    assert details["groups"] == []
    assert details["abstained"] == [0, 1, 2, 3]
    assert details["total"] == 4


@requires_equivalence
def test_majority_vote_abstentions_do_not_vote() -> None:
    # 1 vote for "9" vs 1 vote for "7" plus two abstentions: abstentions never
    # tip the vote; the tie resolves to the earliest branch ("9", index 0).
    winner, details = majority_vote(["9", None, "7", ""])
    assert winner == "9"
    assert details["abstained"] == [1, 3]


@requires_equivalence
def test_majority_vote_tie_breaks_to_lowest_branch_index() -> None:
    # 2:2 with N=4; the "7" bloc's earliest voter is branch 0, so "7" wins.
    winner, details = majority_vote(["7", "9", "9", "7"])
    assert winner == "7"
    groups = {group["answer"]: group["branches"] for group in details["groups"]}
    assert groups == {"7": [0, 3], "9": [1, 2]}


@requires_equivalence
def test_majority_vote_numeric_equivalent_answers_form_one_bloc() -> None:
    # Needs the parallel #160 answers.py contract: 204 == 204.0 numerically.
    winner, details = majority_vote(["204", "204.0", "205"])
    assert winner == "204"  # class representative = first-seen answer
    counts = {group["answer"]: group["count"] for group in details["groups"]}
    assert counts == {"204": 2, "205": 1}


# ------------------------------------------------------------------------ consensus


@requires_equivalence
def test_consensus_majority_wins_and_branches_are_independent(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=5)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend(f"\\boxed{{{7 if i < 3 else 9}}}"),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert outcome.plan_mode == "consensus"
    assert len(outcome.branch_results) == 5
    assert [r.final_answer for r in outcome.branch_results] == ["7", "7", "7", "9", "9"]
    assert outcome.final_answer == "7"
    assert outcome.vote is not None and outcome.vote["winner"] == "7"
    # Every run is recorded under its own branch, no shared branch state.
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {f"branch-{i}" for i in range(5)} | {"plan"}


@requires_equivalence
def test_consensus_all_abstain_yields_no_answer(tmp_path: Path) -> None:
    config = _config(plan_mode="consensus", consensus_n=3)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        # Never boxes an answer; verifier FAILs; max_rounds=1 => final_answer None.
        solver_backend_factory=lambda i: ScriptedBackend("I refuse to conclude."),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: FAIL\nFEEDBACK: no answer"),
    )
    store.close()
    assert [r.final_answer for r in outcome.branch_results] == [None, None, None]
    assert outcome.final_answer is None
    assert outcome.vote is not None
    assert outcome.vote["groups"] == []
    assert outcome.vote["abstained"] == [0, 1, 2]
