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

"""Small deterministic reducers used by configuration-driven ensembles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult

__all__ = ["majority_vote", "select_result", "synthesize"]

T = TypeVar("T")
WorkflowOutput = AgentResult | VerificationResult


def majority_vote(values: Sequence[T], *, key: Callable[[T], object] | None = None) -> T:
    """Return the earliest value among those tied for the largest vote count.

    This stable tie break makes results independent of dict/set iteration order
    and preserves the input branch order chosen by ``WorkflowExecutor``.
    """

    if not values:
        raise ValueError("majority_vote requires at least one value")
    key_fn: Callable[[T], object] = key or (lambda value: value)
    keys: list[object] = []
    counts: list[int] = []
    for value in values:
        vote = key_fn(value)
        for index, existing in enumerate(keys):
            if vote == existing:
                counts[index] += 1
                break
        else:
            keys.append(vote)
            counts.append(1)
    winning_key = keys[max(range(len(keys)), key=counts.__getitem__)]
    return next(value for value in values if key_fn(value) == winning_key)


def select_result(values: Sequence[WorkflowOutput], *, strategy: str) -> WorkflowOutput:
    """Apply one closed, configuration-safe ensemble selection strategy."""

    if not values:
        raise ValueError("result selection requires at least one value")
    if strategy == "first":
        return values[0]
    if strategy == "majority_vote":
        return majority_vote(values, key=_output_key)
    raise ValueError(f"unsupported ensemble strategy {strategy!r}")


def synthesize(values: Sequence[WorkflowOutput]) -> str:
    """Render ordered child results for an explicit synthesis agent step.

    The function only constructs prompt data.  It performs no model call and is
    therefore not an alternative Workflow engine.
    """

    if not values:
        raise ValueError("synthesize requires at least one value")
    sections = []
    for index, value in enumerate(values, start=1):
        sections.append(f"Candidate {index}:\n{_output_text(value)}")
    return "\n\n".join(sections)


def _output_key(value: WorkflowOutput) -> object:
    if isinstance(value, AgentResult):
        return ("agent", value.final_text.strip())
    verdict = getattr(value.verdict, "value", value.verdict)
    return ("verifier", str(verdict).strip().lower())


def _output_text(value: WorkflowOutput) -> str:
    if isinstance(value, AgentResult):
        return value.final_text
    verdict = getattr(value.verdict, "value", value.verdict)
    feedback = f"\nFeedback: {value.feedback}" if value.feedback else ""
    return f"Verdict: {verdict}{feedback}"
