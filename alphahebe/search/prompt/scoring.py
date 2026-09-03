# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Score and public-feedback boundary for prompt-search methods.

Every compatible method consumes the same contract:

    score_fn(data_inst, completion) -> (score: float, feedback: str)

Higher is better; ``feedback`` is the textual evidence the reflection model
reads. It is redacted at this boundary: the ground-truth answer never appears in
``feedback`` (Xiao review #111.4), so nothing an optimizer forwards into a
reflection prompt can leak gold. ``assert_no_ground_truth`` is the enforced
guarantee, exercised by the unit tests.

``PromptExample`` is a plain mapping with a required string ``problem`` field.
Any private labels remain opaque to methods and stay inside the injected scorer.

The verified fitness (F4) is deliberately NOT wired here yet: it must be an
explicit ``f(aggregate verdict, solve bar, per-layer scores)`` over
``VerifierGraph`` (NOT raw ``trust_level``, which is the highest passed layer and
can stay high while an upper layer fails). That formula is pinned with the
learning-tree owner before F4 lands.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

PromptExample = dict[str, Any]
PromptScorer = Callable[[PromptExample, str], tuple[float, str]]


class GroundTruthLeak(AssertionError):
    """Raised when a redacted string still contains the ground-truth answer."""


def redact(text: str, inst: PromptExample) -> str:
    """Strip any literal ground-truth answer from text (defense-in-depth).

    Feedback is authored gold-free by construction; ``redact`` is the boundary
    that guarantees it even if a scorer regresses, before the string can reach a
    reflection prompt.
    """
    gold = str(inst.get("gold", "")).strip()
    if gold and gold in text:
        text = text.replace(gold, "[REDACTED]")
    return text


def assert_no_ground_truth(text: str, inst: PromptExample) -> None:
    """Fail loudly if the ground-truth answer appears in text.

    Used by the optimizers before feedback enters a reflection prompt, and by the
    unit tests to prove the redaction guarantee holds.
    """
    gold = str(inst.get("gold", "")).strip()
    if gold and gold in text:
        raise GroundTruthLeak(f"ground-truth answer leaked into reflection-bound text: {text!r}")


def validate_score_result(
    score: Any,
    feedback: Any,
    inst: PromptExample,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, str]:
    """Validate the shared scorer boundary before optimizer state sees it."""

    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("PromptScorer score must be a real number")
    normalized = float(score)
    if not math.isfinite(normalized):
        raise ValueError("PromptScorer score must be finite")
    if minimum is not None and normalized < minimum:
        raise ValueError(f"PromptScorer score must be >= {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"PromptScorer score must be <= {maximum}")
    if not isinstance(feedback, str):
        raise TypeError("PromptScorer feedback must be a string")
    assert_no_ground_truth(feedback, inst)
    return normalized, feedback


__all__ = [
    "GroundTruthLeak",
    "PromptExample",
    "PromptScorer",
    "assert_no_ground_truth",
    "redact",
    "validate_score_result",
]
