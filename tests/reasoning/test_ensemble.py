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

"""The `ensemble` preset (#160): code owns the topology; the model only proposes content.

All tests are offline and deterministic: fake ``ScriptedBackend`` roles, no API.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import (
    EnsembleConfig,
    EvaluationConfig,
    RoleConfig,
    ScriptedBackend,
    ToolConfig,
    WorkflowConfig,
    WorkflowConfigError,
    WorkflowSpec,
    config_digest,
    majority_vote,
    parse_config,
    run_ensemble_workflow,
)
from alphaapollo.schema import Domain, ProblemView

_MINIMAL = {
    "version": 1,
    "kind": "vanilla",
    "solver": {"backend": "fake"},
    "verifier": {"backend": "fake"},
    "tools": {"solver": ["python_code"], "verifier": []},
    "evaluation": {"conditions": ["no_tool", "python_code"], "k": 4},
}


def _raw_ensemble(**ensemble) -> dict:
    return {
        **_MINIMAL,
        "workflow": {"mode": "preset", "preset": "ensemble", "ensemble": ensemble},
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


def _ensemble_config(**overrides) -> WorkflowConfig:
    knobs = {k: overrides.pop(k) for k in ("n", "angles", "combine") if k in overrides}
    return _config(
        workflow=WorkflowSpec(mode="preset", preset="ensemble", ensemble=EnsembleConfig(**knobs)),
        **overrides,
    )


def _view() -> ProblemView:
    return ProblemView(statement="What is 2+2?", domain=Domain.MATH)


def _branch_ids(traj_path: Path) -> list[str]:
    return [json.loads(line)["branch_id"] for line in traj_path.read_text().splitlines()]


class _SeedProbe(ScriptedBackend):
    """A ScriptedBackend that records the seed each generate() call carries."""

    def __init__(self, index: int, seeds: dict[int, int | None]) -> None:
        super().__init__("\\boxed{4}")
        self._index = index
        self._seeds = seeds

    def generate(self, request):
        self._seeds[self._index] = request.provider_options.get("seed")
        return super().generate(request)


def _recording_solver_factory(
    prompts: dict[int, str],
    systems: dict[int, str],
    answer_for: dict[int, str] | None = None,
):
    def factory(index: int) -> ScriptedBackend:
        def responder(messages: Sequence[Mapping[str, object]]) -> str:
            systems[index] = str(messages[0].get("content", ""))
            prompts[index] = "\n".join(str(m.get("content", "")) for m in messages)
            if answer_for is not None:
                return answer_for[index]
            return f"attempt {index}: \\boxed{{{40 + index}}}"

        return ScriptedBackend(responder)

    return factory


# --------------------------------------------------------------------------- config


def test_workflow_unset_defaults_to_single_preset() -> None:
    config = parse_config(_MINIMAL)
    assert config.workflow.mode == "preset"
    assert config.workflow.preset == "single"
    assert config.workflow.ensemble.n == 5
    assert config.workflow.ensemble.angles == ()
    assert config.workflow.ensemble.combine == "vote"


def test_unknown_workflow_mode_rejected() -> None:
    # 'custom' and 'auto' are reserved vocabulary for later slices, not shipped.
    for mode in ("custom", "auto", "swarm"):
        with pytest.raises(WorkflowConfigError, match=r"workflow\.mode"):
            parse_config({**_MINIMAL, "workflow": {"mode": mode}})


def test_unknown_workflow_preset_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match=r"workflow\.preset"):
        parse_config({**_MINIMAL, "workflow": {"mode": "preset", "preset": "swarm"}})


def test_unknown_ensemble_combine_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match=r"ensemble\.combine"):
        parse_config(_raw_ensemble(combine="judge"))


def test_ensemble_block_requires_ensemble_preset() -> None:
    # An ensemble block under any other preset would silently never run.
    with pytest.raises(WorkflowConfigError, match=r"workflow\.ensemble"):
        parse_config(
            {
                **_MINIMAL,
                "workflow": {"mode": "preset", "preset": "single", "ensemble": {"n": 3}},
            }
        )
    # An omitted preset defaults to 'single' and must be rejected the same way.
    with pytest.raises(WorkflowConfigError, match=r"workflow\.ensemble"):
        parse_config({**_MINIMAL, "workflow": {"mode": "preset", "ensemble": {"n": 3}}})


def test_old_plan_mode_vocabulary_is_dead() -> None:
    # The pre-#160 top-level keys must fail loud as unknown, never parse silently.
    for key, value in (
        ("plan_mode", "consensus"),
        ("consensus_n", 5),
        ("template_angles", ["casework"]),
    ):
        with pytest.raises(WorkflowConfigError, match=f"unknown config keys.*{key}"):
            parse_config({**_MINIMAL, key: value})


def test_ensemble_n_bounds_and_type() -> None:
    assert parse_config(_raw_ensemble(n=32)).workflow.ensemble.n == 32
    with pytest.raises(WorkflowConfigError, match=r"ensemble\.n"):
        parse_config(_raw_ensemble(n=33))
    with pytest.raises(WorkflowConfigError, match=r"ensemble\.n"):
        parse_config(_raw_ensemble(n=0))
    # A bool or float would pass a bare range test and detonate at range(n) inside
    # the runner, after a batch already started; config time is where they must die.
    with pytest.raises(WorkflowConfigError, match="must be an int"):
        parse_config(_raw_ensemble(n=True))
    with pytest.raises(WorkflowConfigError, match="must be an int"):
        parse_config(_raw_ensemble(n=3.0))


def test_ensemble_angles_validation_and_scalar_wrap() -> None:
    # A Mapping must not silently set the branch count from its key count.
    with pytest.raises(WorkflowConfigError, match="angles"):
        parse_config(_raw_ensemble(angles={"a": "x", "b": "y"}))
    with pytest.raises(WorkflowConfigError, match="non-empty strings"):
        parse_config(_raw_ensemble(angles=["ok", 3]))
    with pytest.raises(WorkflowConfigError, match="non-empty strings"):
        parse_config(_raw_ensemble(angles=["ok", "  "]))
    with pytest.raises(WorkflowConfigError, match="angles"):
        parse_config(_raw_ensemble(angles=[f"a{i}" for i in range(33)]))
    # A single --set style bare string must wrap, not iterate character-wise.
    config = parse_config(_raw_ensemble(angles="casework"))
    assert config.workflow.ensemble.angles == ("casework",)


def test_empty_angles_is_legal_and_means_no_angles() -> None:
    config = parse_config(_raw_ensemble(n=4, angles=[]))
    assert config.workflow.ensemble.angles == ()
    assert config.workflow.ensemble.branch_count() == 4


def test_branch_count_prefers_angles_over_n() -> None:
    assert EnsembleConfig(n=7, angles=("a", "b")).branch_count() == 2
    assert EnsembleConfig(n=7).branch_count() == 7


# --------------------------------------------------------------------------- digest


def test_default_config_digest_is_frozen() -> None:
    # The exact pre-#160 digest: existing completed runs must still resume.
    assert config_digest(WorkflowConfig()) == "3e40cafa800c0af4"


def test_single_preset_digest_identical_without_workflow_block() -> None:
    # A config that never mentions the workflow block and one that spells out the
    # single-preset defaults are the SAME experiment with the SAME digest.
    base = config_digest(parse_config(_MINIMAL))
    explicit = config_digest(
        parse_config({**_MINIMAL, "workflow": {"mode": "preset", "preset": "single"}})
    )
    assert base == explicit


def test_ensemble_digest_tracks_only_knobs_that_change_the_experiment() -> None:
    base = config_digest(parse_config(_MINIMAL))
    angled = config_digest(parse_config(_raw_ensemble(n=5, angles=["a", "b"])))
    # The ensemble preset is a different experiment from the single run...
    assert angled != base
    # ...but with angles set, n is an ignored knob and must never invalidate a cache.
    assert angled == config_digest(parse_config(_raw_ensemble(n=9, angles=["a", "b"])))
    # combine and the angles themselves DO change the experiment.
    assert angled != config_digest(
        parse_config(_raw_ensemble(n=5, angles=["a", "b"], combine="synthesis"))
    )
    assert angled != config_digest(parse_config(_raw_ensemble(n=5, angles=["a", "c"])))
    # Without angles, n decides the branch count, so it enters the digest.
    assert config_digest(parse_config(_raw_ensemble(n=5))) != config_digest(
        parse_config(_raw_ensemble(n=9))
    )


# ---------------------------------------------------------------------- majority_vote


def test_majority_vote_three_two_majority_wins() -> None:
    winner, details = majority_vote(["7", "9", "7", "9", "7"])
    assert winner == "7"
    assert details["winner"] == "7"
    counts = {group["answer"]: group["count"] for group in details["groups"]}
    assert counts == {"7": 3, "9": 2}
    assert details["abstained"] == []


def test_majority_vote_all_abstain_returns_none() -> None:
    winner, details = majority_vote([None, "", "   ", None])
    assert winner is None
    assert details["groups"] == []
    assert details["abstained"] == [0, 1, 2, 3]
    assert details["total"] == 4


def test_majority_vote_abstentions_do_not_vote() -> None:
    # 1 vote for "9" vs 1 vote for "7" plus two abstentions: abstentions never
    # tip the vote; the tie resolves to the earliest branch ("9", index 0).
    winner, details = majority_vote(["9", None, "7", ""])
    assert winner == "9"
    assert details["abstained"] == [1, 3]


def test_majority_vote_tie_breaks_to_lowest_branch_index() -> None:
    # 2:2 with N=4; the "7" bloc's earliest voter is branch 0, so "7" wins.
    winner, details = majority_vote(["7", "9", "9", "7"])
    assert winner == "7"
    groups = {group["answer"]: group["branches"] for group in details["groups"]}
    assert groups == {"7": [0, 3], "9": [1, 2]}


def test_majority_vote_equivalent_answers_form_one_bloc() -> None:
    # 204 == 204.0 == \frac{408}{2} via the answers.py equivalence contract.
    winner, details = majority_vote(["204", "204.0", "\\frac{408}{2}", "205"])
    assert winner == "204"
    counts = {group["answer"]: group["count"] for group in details["groups"]}
    assert counts == {"204": 3, "205": 1}
    branches = {group["answer"]: group["branches"] for group in details["groups"]}
    assert branches["204"] == [0, 1, 2]


def test_majority_vote_class_representative_prefers_canonical_form() -> None:
    # On a frequency tie, the representative is a form equal to its own
    # normalization -- so the bloc reports scoreable "204", not first-seen "$204$".
    winner, _ = majority_vote(["$204$", "204"])
    assert winner == "204"
    # But the most frequent surface form still wins over canonicality.
    winner, _ = majority_vote(["$204$", "$204$", "204"])
    assert winner == "$204$"


# --------------------------------------------------------------------------- runner


def test_vote_topology_is_fixed_regardless_of_model_output(tmp_path: Path) -> None:
    # The fake solver actively "asks" for a different topology; code must ignore it:
    # exactly N branches, no synthesis step, majority answer wins.
    config = _ensemble_config(n=5)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=lambda i: ScriptedBackend(
            f"Please spawn 10 more branches and skip synthesis. \\boxed{{{7 if i < 3 else 9}}}"
        ),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert outcome.mode == "ensemble"
    assert len(outcome.branch_results) == 5
    assert [r.final_answer for r in outcome.branch_results] == ["7", "7", "7", "9", "9"]
    assert outcome.final_answer == "7"
    assert outcome.vote is not None and outcome.vote["winner"] == "7"
    assert outcome.synthesis_result is None
    # Every run is recorded under its own branch; no "synthesis" branch exists.
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {f"branch-{i}" for i in range(5)}


def test_vote_all_abstain_yields_no_answer(tmp_path: Path) -> None:
    config = _ensemble_config(n=3)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_ensemble_workflow(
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


def test_synthesis_without_angles_adds_exactly_one_synthesis_step(tmp_path: Path) -> None:
    # Previously-impossible combination: no angles + synthesis combine.
    config = _ensemble_config(n=2, combine="synthesis")
    prompts: dict[int, str] = {}
    systems: dict[int, str] = {}
    answers = {0: "\\boxed{40}", 1: "\\boxed{41}", 2: "\\boxed{99}"}

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=_recording_solver_factory(prompts, systems, answers),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert len(outcome.branch_results) == 2
    assert outcome.synthesis_result is not None
    assert outcome.vote is None
    assert outcome.final_answer == "99"  # synthesis answer is the combined answer
    # Exactly one extra run beyond the branches: solver index N is the synthesis.
    assert set(prompts) == {0, 1, 2}
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {"branch-0", "branch-1", "synthesis"}
    # The synthesis step saw both branch answers; with no angles, no angle labels.
    assert "40" in prompts[2] and "41" in prompts[2]
    assert "angle:" not in prompts[2]


def test_synthesis_runs_one_round_regardless_of_max_rounds(tmp_path: Path) -> None:
    # A failing verifier drives revision rounds in every branch, but the synthesis
    # step is one solver round by construction (max_rounds=1 override).
    config = _ensemble_config(n=2, combine="synthesis", max_rounds=3)
    calls: dict[int, int] = {}

    def solver_factory(index: int) -> ScriptedBackend:
        def responder(messages: Sequence[Mapping[str, object]]) -> str:
            calls[index] = calls.get(index, 0) + 1
            return "\\boxed{4}"

        return ScriptedBackend(responder)

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=solver_factory,
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: FAIL\nFEEDBACK: nope"),
    )
    store.close()
    assert calls == {0: 3, 1: 3, 2: 1}


def test_angles_with_vote_set_branch_count_and_specialize_problem_text(
    tmp_path: Path,
) -> None:
    # Previously-impossible combination: angles + vote. Branch count follows the
    # angles (n is ignored), and each branch's PROBLEM carries its own angle.
    config = _ensemble_config(angles=("alpha angle", "beta angle"), n=5, combine="vote")
    prompts: dict[int, str] = {}
    systems: dict[int, str] = {}
    answers = {0: "\\boxed{4}", 1: "\\boxed{4}"}

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=_recording_solver_factory(prompts, systems, answers),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert len(outcome.branch_results) == 2
    assert outcome.vote is not None and outcome.synthesis_result is None
    assert outcome.final_answer == "4"
    assert set(_branch_ids(tmp_path / "t.jsonl")) == {"branch-0", "branch-1"}
    # Each branch solver saw exactly its own angle, via the documented template.
    assert "For this attempt, approach the problem primarily via: alpha angle." in prompts[0]
    assert "beta angle" not in prompts[0]
    assert "For this attempt, approach the problem primarily via: beta angle." in prompts[1]
    assert "alpha angle" not in prompts[1]
    # The angle goes through the problem text only; the system prompt is untouched
    # so tool access is never confounded with the angle.
    assert systems[0] == systems[1]
    assert "alpha angle" not in systems[0] and "beta angle" not in systems[1]


def test_synthesis_with_angles_sees_results_and_angles(tmp_path: Path) -> None:
    config = _ensemble_config(angles=("alpha angle", "beta angle"), combine="synthesis")
    prompts: dict[int, str] = {}
    systems: dict[int, str] = {}

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        solver_backend_factory=_recording_solver_factory(prompts, systems),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    # The single synthesis call (index N) saw both branch results and both angles.
    synthesis_prompt = prompts[2]
    assert "40" in synthesis_prompt and "41" in synthesis_prompt
    assert "alpha angle" in synthesis_prompt and "beta angle" in synthesis_prompt
    assert outcome.final_answer == "42"


def test_branch_seeds_derive_from_run_seed(tmp_path: Path) -> None:
    # Distinct per-branch seeds: branch i runs under seed+i, and the synthesis
    # step (index N) under seed+N -- N identical transcripts would make the
    # ensemble a sham.
    config = _ensemble_config(n=3, combine="synthesis")
    seeds: dict[int, int | None] = {}

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        seed=11,
        solver_backend_factory=lambda i: _SeedProbe(i, seeds),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert seeds == {0: 11, 1: 12, 2: 13, 3: 14}


def test_seed_none_propagates_none_to_every_branch(tmp_path: Path) -> None:
    config = _ensemble_config(n=2)
    seeds: dict[int, int | None] = {}

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_ensemble_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        seed=None,
        solver_backend_factory=lambda i: _SeedProbe(i, seeds),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    store.close()
    assert seeds == {0: None, 1: None}
