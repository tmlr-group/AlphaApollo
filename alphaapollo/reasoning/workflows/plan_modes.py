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

"""Plan modes (#160): code-owned multi-branch topologies over VanillaWorkflow.

Design invariant: **the model proposes content, code owns structure.** Nothing a
model emits can change how many branches run, whether synthesis runs, or how the
final answer is combined.

* ``template``: a fixed N-branch topology (N = ``len(config.template_angles)``).
  Each branch is one ordinary VanillaWorkflow run whose *problem text* is
  specialized with the branch's angle (the system prompt and its condition-matched
  tool suffix are deliberately left untouched, so tool semantics per condition are
  identical to vanilla). Then exactly ONE synthesis step -- a final solver-style
  VanillaWorkflow run with ``max_rounds=1`` whose problem text carries the branch
  results -- produces the combined answer.
* ``consensus``: N (= ``config.consensus_n``) fully independent VanillaWorkflow
  runs -- no shared reasoning state, each under its own ``branch_id`` -- combined
  by the deterministic :func:`majority_vote`. No LLM judge. Ties break to the
  lowest branch index; abstentions (``None``/empty answers) never vote; if every
  branch abstains there is no answer.

Both runners reuse ``build_vanilla_workflow`` (the composition root) per branch,
so backends, environments, prompts, and trajectory capture are byte-for-byte the
vanilla machinery; only the code-owned topology around it differs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.common.generation.protocol import GenerationBackend
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.answers import answers_equivalent, normalize_final_answer
from alphaapollo.reasoning.workflows.build import (
    ToolBridgeFactory,
    ToolExecutorFactory,
    build_vanilla_workflow,
)
from alphaapollo.reasoning.workflows.config import WorkflowConfig
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.schema import ProblemView

__all__ = [
    "BackendFactory",
    "PlanModeOutcome",
    "majority_vote",
    "run_consensus_workflow",
    "run_template_workflow",
]

# Per-branch backend injection for tests and pre-built real backends: called with
# the branch index (0..N-1; the template synthesis step uses index N). ``None``
# falls back to whatever ``build_vanilla_workflow`` builds from the config.
BackendFactory = Callable[[int], GenerationBackend]

_SYNTHESIS_INSTRUCTIONS = (
    "Several independent solution attempts for the problem above are given below, "
    "each following a different angle. Synthesize them: reconcile disagreements, "
    "reuse whatever partial work is correct, and produce one final solution with "
    "the final answer in \\boxed{...}."
)


@dataclass(frozen=True, slots=True)
class PlanModeOutcome:
    """The combined outcome of one template or consensus run.

    ``final_answer`` is the code-owned combination (synthesis answer for template,
    majority-vote winner for consensus). ``branch_results`` are the N underlying
    VanillaWorkflow results in branch order; ``synthesis_result`` is set only for
    template, ``vote`` only for consensus (the audit dict from ``majority_vote``).
    """

    plan_mode: str
    final_answer: str | None
    branch_results: tuple[WorkflowResult, ...]
    synthesis_result: WorkflowResult | None = None
    vote: dict[str, Any] | None = None


def _class_representative(forms: Sequence[str]) -> str:
    """Pick one surface form to speak for an equivalence class.

    All members mean the same thing, but only some are scoreable downstream, so
    the choice is not cosmetic: a unanimous bloc reported as ``\\frac{408}{2}``
    is recorded as unscoreable while the same bloc reported as ``204`` scores.
    Order: most frequent form, then a form that is already canonical (equal to
    its own normalization), then the earliest -- all three keys are functions of
    the class alone, so the result does not depend on branch completion order.
    """

    counts = Counter(forms)
    best = min(
        range(len(forms)),
        key=lambda i: (
            -counts[forms[i]],
            normalize_final_answer(forms[i]) != forms[i],
            i,
        ),
    )
    return forms[best]


def majority_vote(answers: Sequence[str | None]) -> tuple[str | None, dict[str, Any]]:
    """Deterministic majority vote over final answers; no LLM involved.

    Answers are grouped into equivalence classes with ``answers_equivalent`` (so
    ``'204'``, ``'204.0'`` and ``'\\frac{408}{2}'`` form one bloc). The class with
    the most votes wins; a tie breaks to the class whose earliest voter has the
    lowest branch index.

    An answer abstains when it carries no content -- ``None``, blank, or anything
    ``normalize_final_answer`` reduces to ``None`` (``'.'``, ``'**'``, ``'$'``).
    That is deliberately the *same* predicate ``answers_equivalent`` abstains on:
    using the weaker ``answer.strip()`` test would admit voters that are not even
    equivalent to themselves, so two identical junk answers would form two
    singleton classes and could out-poll a real answer on the tie-break. If every
    branch abstains the result is ``(None, details)``.

    Each class is represented by its most frequent surface form, preferring a form
    that is already canonical (equal to its own normalization) and then the lowest
    branch index -- so a bloc that agrees on ``204`` reports ``'204'`` rather than
    whichever member happened to be seen first. ``details`` is an audit dict with
    the vote groups, counts, member branch indices, and abstentions.
    """

    groups: list[dict[str, Any]] = []
    abstained: list[int] = []
    for index, answer in enumerate(answers):
        normalized = normalize_final_answer(answer)
        if normalized is None:
            abstained.append(index)
            continue
        for group in groups:
            if answers_equivalent(group["answer"], answer):
                group["count"] += 1
                group["branches"].append(index)
                group["forms"].append(answer)
                break
        else:
            groups.append(
                {
                    "answer": answer,
                    "normalized": normalized,
                    "count": 1,
                    "branches": [index],
                    "forms": [answer],
                }
            )

    for group in groups:
        # ``forms`` is bookkeeping for representative selection, not audit output.
        group["answer"] = _class_representative(group.pop("forms"))

    winner: str | None = None
    if groups:
        # max() is stable-leftmost on ties and groups are in first-seen order, so a
        # tied vote resolves to the class whose earliest member has the lowest index.
        winner = max(groups, key=lambda group: group["count"])["answer"]
    details = {
        "groups": groups,
        "abstained": abstained,
        "total": len(answers),
        "winner": winner,
    }
    return winner, details


def run_template_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Run the fixed template topology: N angle branches, then ONE synthesis step.

    The branch count is ``len(config.template_angles)`` and is decided here, by
    code, before any model output exists; nothing a branch emits can add, drop, or
    reorder steps. The synthesis step is a final solver-style call realized as a
    ``max_rounds=1`` VanillaWorkflow run over the branch results.
    """

    angles = config.template_angles
    branch_results: list[WorkflowResult] = []
    for index, angle in enumerate(angles):
        workflow = build_vanilla_workflow(
            config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=_branch_seed(seed, index),
            solver_backend=_backend(solver_backend_factory, index),
            verifier_backend=_backend(verifier_backend_factory, index),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=f"branch-{index}",
        )
        branch_results.append(workflow.run(_angled_problem(problem, angle)))

    synthesis_index = len(angles)
    synthesis_workflow = build_vanilla_workflow(
        # One synthesis step by construction: a single solver round, no revision.
        replace(config, max_rounds=1),
        condition=condition,
        session_id=session_id,
        store=store,
        seed=_branch_seed(seed, synthesis_index),
        solver_backend=_backend(solver_backend_factory, synthesis_index),
        verifier_backend=_backend(verifier_backend_factory, synthesis_index),
        tool_executor_factory=tool_executor_factory,
        tool_bridge_factory=tool_bridge_factory,
        branch_id="synthesis",
    )
    synthesis_result = synthesis_workflow.run(_synthesis_problem(problem, angles, branch_results))
    return PlanModeOutcome(
        plan_mode="template",
        final_answer=synthesis_result.final_answer,
        branch_results=tuple(branch_results),
        synthesis_result=synthesis_result,
    )


def run_consensus_workflow(
    config: WorkflowConfig,
    problem: ProblemView,
    *,
    condition: str,
    session_id: str,
    store: TrajectoryStore,
    seed: int | None = None,
    solver_backend_factory: BackendFactory | None = None,
    verifier_backend_factory: BackendFactory | None = None,
    tool_executor_factory: ToolExecutorFactory | None = None,
    tool_bridge_factory: ToolBridgeFactory | None = None,
) -> PlanModeOutcome:
    """Run N independent vanilla runs and combine them by deterministic vote.

    Each branch is an unmodified VanillaWorkflow run of the *original* problem
    with its own runtimes and ``branch_id`` -- no shared reasoning state between
    branches -- and the combination is :func:`majority_vote`, never a model call.
    """

    branch_results: list[WorkflowResult] = []
    for index in range(config.consensus_n):
        workflow = build_vanilla_workflow(
            config,
            condition=condition,
            session_id=session_id,
            store=store,
            seed=_branch_seed(seed, index),
            solver_backend=_backend(solver_backend_factory, index),
            verifier_backend=_backend(verifier_backend_factory, index),
            tool_executor_factory=tool_executor_factory,
            tool_bridge_factory=tool_bridge_factory,
            branch_id=f"branch-{index}",
        )
        branch_results.append(workflow.run(problem))

    winner, details = majority_vote([result.final_answer for result in branch_results])
    return PlanModeOutcome(
        plan_mode="consensus",
        final_answer=winner,
        branch_results=tuple(branch_results),
        vote=details,
    )


def _backend(factory: BackendFactory | None, index: int) -> GenerationBackend | None:
    return None if factory is None else factory(index)


def _branch_seed(seed: int | None, index: int) -> int | None:
    # Distinct per-branch seeds: with one seed, N "independent" real samples would
    # be N identical transcripts and the vote would be a sham.
    return None if seed is None else seed + index


def _angled_problem(problem: ProblemView, angle: str) -> ProblemView:
    # Specialize the branch through the problem text, not the system prompt: the
    # condition-matched system prompt (and its tool-availability suffix) must stay
    # identical to vanilla so tool access is never confounded with the angle.
    statement = (
        f"{problem.statement}\n\nFor this attempt, approach the problem primarily via: {angle}."
    )
    return problem.model_copy(update={"statement": statement})


def _synthesis_problem(
    problem: ProblemView,
    angles: Sequence[str],
    branch_results: Sequence[WorkflowResult],
) -> ProblemView:
    sections = []
    for index, (angle, result) in enumerate(zip(angles, branch_results, strict=True)):
        answer = result.final_answer if result.final_answer else "(no extractable answer)"
        sections.append(
            f"--- Attempt {index + 1} (angle: {angle}; final answer: {answer}) ---\n"
            f"{result.final_solution.strip() or '(empty)'}"
        )
    statement = f"{problem.statement}\n\n{_SYNTHESIS_INSTRUCTIONS}\n\n" + "\n\n".join(sections)
    return problem.model_copy(update={"statement": statement})
