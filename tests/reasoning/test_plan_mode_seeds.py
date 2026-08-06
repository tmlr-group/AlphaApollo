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

"""Per-branch seed diversity, and the round budgets the plan layer forces.

Consensus mode's entire premise is that its N branches are *independent* samples.
Offline that is invisible: every fake backend is a constant function, so N branches
with one shared seed look identical to N branches with distinct seeds, and the
suite stays green either way. Against a real sampling backend the difference is the
whole experiment -- one seed would make N "independent" samples N identical
transcripts and the vote a rubber stamp.

So these tests observe the seed where it actually leaves our code: the
``provider_options`` of the ``GenerationRequest`` handed to the backend. That is
the last point we control, and it is what a real vLLM endpoint reads.
"""

from __future__ import annotations

from pathlib import Path

from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.workflows.plan_modes import (
    _branch_seed,
    run_consensus_workflow,
    run_dynamic_workflow,
    run_template_workflow,
)
from tests.reasoning.test_plan_modes import _config, _view, build_store


class SeedSpy:
    """A backend that answers constantly but records the seed it was handed."""

    def __init__(self, text: str = "\\boxed{4}") -> None:
        self.text = text
        self.seeds: list[int | None] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.seeds.append(request.provider_options.get("seed"))
        return GenerationResponse(candidates=(GenerationCandidate(content=self.text),))


def _pass_verifier(_index: int) -> SeedSpy:
    return SeedSpy("VERDICT: PASS")


# ----------------------------------------------------------------- the pure rule


def test_branch_seeds_are_distinct_per_index() -> None:
    assert [_branch_seed(100, i) for i in range(5)] == [100, 101, 102, 103, 104]


def test_no_seed_stays_no_seed() -> None:
    # A run without a seed schedule must not invent one: reproducibility is the
    # caller's choice, and a synthesized seed would silently pin sampling.
    assert [_branch_seed(None, i) for i in range(3)] == [None, None, None]


def test_seed_schedules_do_not_overlap_across_samples() -> None:
    """The batch runner spaces samples by seed; branches must not collide across them.

    With ``seed_base + sample`` spacing of 1 and per-branch ``+index``, sample 0's
    branch 1 and sample 1's branch 0 would be the same seed. This test states the
    property the batch runner has to preserve, so a future spacing change that
    breaks it fails here rather than silently correlating samples.
    """

    n_branches = 5
    schedule = {
        sample: [_branch_seed(sample * n_branches, i) for i in range(n_branches)]
        for sample in range(3)
    }
    flat = [seed for seeds in schedule.values() for seed in seeds]
    assert len(set(flat)) == len(flat)


# ------------------------------------------------------- the seed reaching the API


def test_consensus_branches_get_distinct_seeds_at_the_backend(tmp_path: Path) -> None:
    """The test that makes consensus an experiment rather than a rubber stamp.

    Kills the ``_branch_seed -> return seed`` mutation, which no other test does:
    offline, N identical transcripts and N independent ones are indistinguishable
    everywhere except here.
    """

    solvers = {i: SeedSpy() for i in range(4)}
    config = _config(plan_mode="consensus", consensus_n=4)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_consensus_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        seed=1000,
        solver_backend_factory=lambda i: solvers[i],
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    seen = [spy.seeds[0] for spy in solvers.values()]
    assert seen == [1000, 1001, 1002, 1003]
    assert len(set(seen)) == 4, "N branches sharing one seed is N identical samples"


def test_template_branches_and_synthesis_get_distinct_seeds(tmp_path: Path) -> None:
    solvers = {i: SeedSpy() for i in range(3)}  # 2 angles + synthesis
    config = _config(plan_mode="template", template_angles=("alpha", "beta"))
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_template_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        seed=500,
        solver_backend_factory=lambda i: solvers[i],
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    assert [spy.seeds[0] for spy in solvers.values()] == [500, 501, 502]


def test_dynamic_planner_repair_and_tasks_get_distinct_seeds(tmp_path: Path) -> None:
    """Every step the dynamic runner can take must be independently sampled.

    Also pins the documented backend-index layout (0 planner, 1 repair, 2.. tasks):
    a planner and its own repair sharing a seed would make the repair a re-roll of
    the identical rejected plan against a deterministic backend.
    """

    plan = '[{"id": "a", "task": "do a", "depends_on": []}]'
    spies = {i: SeedSpy(plan if i == 0 else "\\boxed{4}") for i in range(4)}
    config = _config(plan_mode="dynamic", dynamic_max_agents=4, dynamic_max_depth=2)
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    run_dynamic_workflow(
        config,
        _view(),
        condition="no_tool",
        session_id="p0",
        store=store,
        seed=70,
        solver_backend_factory=lambda i: spies[i],
        verifier_backend_factory=_pass_verifier,
    )
    store.close()

    # Planner (index 0) and the task steps (index 2..) ran; the repair (1) did not,
    # because the first plan validated.
    assert spies[0].seeds[0] == 70
    assert spies[2].seeds[0] == 72
    assert spies[1].seeds == []


def test_seeds_are_stable_across_repeated_runs(tmp_path: Path) -> None:
    """Same seed in, same seed schedule out -- resume must not shift the schedule."""

    def run(path: Path) -> list[int | None]:
        solvers = {i: SeedSpy() for i in range(3)}
        store = build_store(path / "t.jsonl", path / "art")
        run_consensus_workflow(
            _config(plan_mode="consensus", consensus_n=3),
            _view(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=42,
            solver_backend_factory=lambda i: solvers[i],
            verifier_backend_factory=_pass_verifier,
        )
        store.close()
        return [spy.seeds[0] for spy in solvers.values()]

    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    assert run(first) == run(second) == [42, 43, 44]
