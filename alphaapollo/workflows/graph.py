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

"""Pure graph rules shared by configuration loading and Workflow execution.

The configuration module owns records and parsing.  This module owns the
meaning of ordered routes: condition matching, reachability, candidate
dominance, and edge-budget validation.  The functions intentionally operate on
objects with the small ``StepConfig``/``TransitionConfig`` attribute surface;
that keeps this semantic layer independent from the config loader and gives the
executor one canonical condition vocabulary to use at runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeAlias

TRANSITION_CONDITIONS = frozenset({"always", "passed", "failed", "inconclusive", "not_passed"})
MAX_SEMANTIC_ROUTE_STATES = 100_000

ErrorType: TypeAlias = type[Exception]

__all__ = [
    "MAX_SEMANTIC_ROUTE_STATES",
    "TRANSITION_CONDITIONS",
    "condition_matches",
    "select_transition",
    "validate_workflow_graph",
]


def validate_parallel_graph(steps, roles, inputs, output_step_id, error_type):
    """Require a finite DAG whose every node contributes to one terminal join."""
    if set(inputs) != set(steps):
        raise error_type("parallel.inputs must cover exactly the configured steps")
    for step_id, step in steps.items():
        if step.kind != "agent" or step.candidate_from is not None:
            raise error_type("parallel DAG currently requires agent nodes without candidate_from")
        for source in inputs[step_id].values():
            if source not in steps or source == step_id:
                raise error_type("parallel input references an unknown node or itself")
        template = step.input_template
        if template is None:
            template = roles[step.role].input_template
        if inputs[step_id] and template is not None:
            from string import Formatter

            if "inputs" not in {field for _, field, _, _ in Formatter().parse(template)}:
                raise error_type("a parallel join template must include {inputs}")
    pending = set(steps)
    done = set()
    ordered = []
    while pending:
        ready = {name for name in pending if set(inputs[name].values()) <= done}
        if not ready:
            raise error_type("parallel workflow contains a cycle")
        pending -= ready
        done |= ready
        ordered.extend(name for name in steps if name in ready)
    ancestors = {output_step_id}
    pending = [output_step_id]
    while pending:
        for source in inputs[pending.pop()].values():
            if source not in ancestors:
                ancestors.add(source)
                pending.append(source)
    if ancestors != set(steps):
        raise error_type("every parallel node must contribute to the output node")
    return tuple(ordered)


def condition_matches(condition: str, outcome: str) -> bool:
    """Return whether a typed step outcome selects a transition condition."""

    if condition == "always":
        return True
    if outcome == "agent":
        return False
    if condition == "passed":
        return outcome == "pass"
    if condition == "failed":
        return outcome == "fail"
    if condition == "inconclusive":
        return outcome == "inconclusive"
    if condition == "not_passed":
        return outcome != "pass"
    return False


def select_transition(
    indexed: Sequence[tuple[int, Any]],
    counts: Mapping[int, int],
    outcome: str,
) -> tuple[int, Any] | None:
    """Select the first route whose condition and finite budget permit it."""

    for index, transition in indexed:
        if transition.max_iterations is not None and (
            counts.get(index, 0) >= transition.max_iterations
        ):
            continue
        if condition_matches(transition.condition, outcome):
            return index, transition
    return None


def validate_workflow_graph(
    *,
    entry_step: str,
    steps: Mapping[str, Any],
    transitions: Sequence[Any],
    output_step_id: str,
    error_type: ErrorType,
    semantic_route_validator: Callable[..., None] | None = None,
) -> None:
    """Validate one topology using the same rules the executor will apply.

    ``error_type`` is injected by the configuration facade so callers receive
    the established public ``ConfigError`` without making this module depend on
    the parser's record definitions.
    """

    outgoing: dict[str, list[tuple[int, Any]]] = {step_id: [] for step_id in steps}
    for index, transition in enumerate(transitions):
        if transition.source not in steps:
            raise error_type(f"transition {index} references unknown source {transition.source!r}")
        if transition.target is not None and transition.target not in steps:
            raise error_type(f"transition {index} references unknown target {transition.target!r}")
        source_step = steps[transition.source]
        if transition.condition != "always" and source_step.kind != "verifier":
            raise error_type(
                f"transition {index}: condition {transition.condition!r} is only valid "
                "after a verifier step"
            )
        outgoing[transition.source].append((index, transition))

    if outgoing[output_step_id]:
        raise error_type(f"output step {output_step_id!r} must be terminal")

    reachable = _reachable_steps(entry_step, outgoing)
    unreachable = sorted(set(steps) - reachable)
    if unreachable:
        raise error_type(f"workflow contains unreachable steps: {unreachable}")
    if output_step_id not in reachable:
        raise error_type(f"output step {output_step_id!r} is not reachable")
    _validate_candidate_availability(entry_step, tuple(steps.values()), outgoing, error_type)

    for source, indexed in outgoing.items():
        _validate_ordered_routes(source, indexed, error_type)
        if source != output_step_id:
            _validate_total_routing(steps[source], indexed, error_type)
    _validate_output_reachability(output_step_id, steps, outgoing, error_type)
    _validate_bounded_cycles(tuple(steps.values()), transitions, error_type)
    if semantic_route_validator is None:
        _validate_semantic_route_reachability(entry_step, steps, outgoing, error_type)
    else:
        semantic_route_validator(entry_step, steps, outgoing)


def _validate_ordered_routes(
    source: str,
    indexed: Sequence[tuple[int, Any]],
    error_type: ErrorType,
) -> None:
    outcomes = ("agent", "pass", "fail", "inconclusive")
    permanently_covered: set[str] = set()
    for index, transition in indexed:
        matched = {
            outcome for outcome in outcomes if condition_matches(transition.condition, outcome)
        }
        if matched <= permanently_covered:
            raise error_type(
                f"transition {index} from {source!r} is shadowed by earlier unbounded "
                f"routes for outcomes {sorted(matched)!r}"
            )
        if transition.max_iterations is None:
            permanently_covered.update(matched)


def _validate_semantic_route_reachability(
    entry: str,
    steps: Mapping[str, Any],
    outgoing: Mapping[str, Sequence[tuple[int, Any]]],
    error_type: ErrorType,
    *,
    max_states: int = MAX_SEMANTIC_ROUTE_STATES,
) -> None:
    all_routes = {index for indexed in outgoing.values() for index, _transition in indexed}
    if not all_routes:
        return
    pending: list[tuple[str, frozenset[tuple[int, int]]]] = [(entry, frozenset())]
    visited: set[tuple[str, frozenset[tuple[int, int]]]] = set()
    selected_routes: set[int] = set()

    while pending:
        step_id, counts = pending.pop()
        state = (step_id, counts)
        if state in visited:
            continue
        if len(visited) >= max_states:
            raise error_type(
                "workflow ordered routing exceeds the semantic validation limit of "
                f"{max_states} states; reduce bounded routes or their budgets"
            )
        visited.add(state)
        step = steps[step_id]
        count_by_index = dict(counts)
        outcomes = ("pass", "fail", "inconclusive") if step.kind == "verifier" else ("agent",)
        for outcome in outcomes:
            selected = select_transition(outgoing[step_id], count_by_index, outcome)
            if selected is None:
                continue
            index, transition = selected
            selected_routes.add(index)
            if selected_routes == all_routes:
                return
            next_counts = counts
            if transition.max_iterations is not None:
                updated = dict(counts)
                updated[index] = updated.get(index, 0) + 1
                next_counts = frozenset(updated.items())
            if transition.target is not None:
                pending.append((transition.target, next_counts))

    for indexed in outgoing.values():
        for index, transition in indexed:
            if index not in selected_routes:
                raise error_type(
                    f"transition {index} from {transition.source!r} is semantically unreachable "
                    "under ordered routing and edge budgets"
                )


def _validate_total_routing(
    step: Any,
    indexed: Sequence[tuple[int, Any]],
    error_type: ErrorType,
) -> None:
    if not indexed:
        raise error_type(f"non-output step {step.id!r} must declare a transition")
    outcomes = ("pass", "fail", "inconclusive") if step.kind == "verifier" else ("agent",)
    for outcome in outcomes:
        covered = any(
            transition.max_iterations is None and condition_matches(transition.condition, outcome)
            for _, transition in indexed
        )
        if not covered:
            raise error_type(
                f"step {step.id!r} has no unbounded fallback transition for outcome {outcome!r}"
            )


def _validate_output_reachability(
    output_step_id: str,
    steps: Mapping[str, Any],
    outgoing: Mapping[str, Sequence[tuple[int, Any]]],
    error_type: ErrorType,
) -> None:
    reverse: dict[str, list[str]] = {step_id: [] for step_id in steps}
    for source, indexed in outgoing.items():
        for _, transition in indexed:
            if transition.target is not None:
                reverse[transition.target].append(source)
    pending = [output_step_id]
    reaches_output: set[str] = set()
    while pending:
        node = pending.pop()
        if node in reaches_output:
            continue
        reaches_output.add(node)
        pending.extend(reverse[node])
    stranded = sorted(set(steps) - reaches_output)
    if stranded:
        raise error_type(f"steps cannot reach output {output_step_id!r}: {stranded}")


def _validate_bounded_cycles(
    steps: Sequence[Any],
    transitions: Sequence[Any],
    error_type: ErrorType,
) -> None:
    adjacency: dict[str, list[str]] = {step.id: [] for step in steps}
    for transition in transitions:
        if transition.target is not None and transition.max_iterations is None:
            adjacency[transition.source].append(transition.target)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise error_type("workflow contains a cycle without an explicit max_iterations edge")
        if node in visited:
            return
        visiting.add(node)
        for target in adjacency[node]:
            visit(target)
        visiting.remove(node)
        visited.add(node)

    for step in steps:
        visit(step.id)


def _reachable_steps(
    entry: str,
    outgoing: Mapping[str, Sequence[tuple[int, Any]]],
) -> set[str]:
    pending = [entry]
    visited: set[str] = set()
    while pending:
        step_id = pending.pop()
        if step_id in visited:
            continue
        visited.add(step_id)
        pending.extend(
            transition.target
            for _, transition in outgoing[step_id]
            if transition.target is not None
        )
    return visited


def _validate_candidate_availability(
    entry: str,
    steps: Sequence[Any],
    outgoing: Mapping[str, Sequence[tuple[int, Any]]],
    error_type: ErrorType,
) -> None:
    step_ids = {step.id for step in steps}
    predecessors: dict[str, set[str]] = {step_id: set() for step_id in step_ids}
    for source, indexed in outgoing.items():
        for _, transition in indexed:
            if transition.target is not None:
                predecessors[transition.target].add(source)

    dominators: dict[str, set[str]] = {
        step_id: ({entry} if step_id == entry else set(step_ids)) for step_id in step_ids
    }
    changed = True
    while changed:
        changed = False
        for step_id in step_ids:
            if step_id == entry:
                continue
            incoming = predecessors[step_id]
            common = set.intersection(*(dominators[source] for source in incoming))
            updated = {step_id, *common}
            if updated != dominators[step_id]:
                dominators[step_id] = updated
                changed = True

    for step in steps:
        source = step.candidate_from
        if source is not None and source not in dominators[step.id] - {step.id}:
            raise error_type(
                f"step {step.id!r}.candidate_from {source!r} must reference an agent step "
                "guaranteed to run before the step is first reached"
            )
