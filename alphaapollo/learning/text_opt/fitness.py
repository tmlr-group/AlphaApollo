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

"""Fitness seam for text optimizers (F1) — scoring is NOT an optimizer, it lives here.

Every optimizer under ``optimizers/`` consumes the same contract:

    score_fn(data_inst, completion) -> (score: float, feedback: str)

Higher is better; ``feedback`` is the textual evidence the reflection model
reads. It is redacted at this boundary: the ground-truth answer never appears in
``feedback`` (Xiao review #111.4), so nothing an optimizer forwards into a
reflection prompt can leak gold. ``assert_no_ground_truth`` is the enforced
guarantee, exercised by the unit tests.

``DataInst`` is a plain dict ``{"problem": str, "gold": Any}``; ``gold`` stays
opaque to optimizers and only fitness interprets it.

The verified fitness (F4) is deliberately NOT wired here yet: it must be an
explicit ``f(aggregate verdict, solve bar, per-layer scores)`` over
``VerifierGraph`` (NOT raw ``trust_level``, which is the highest passed layer and
can stay high while an upper layer fails). That formula is pinned with the
learning-tree owner before F4 lands.
"""

from __future__ import annotations

from typing import Any, Callable

from alphaapollo.eval.headline import score_aime
from alphaapollo.reasoning.loop import AimeBoxedStrategy

DataInst = dict[str, Any]
ScoreFn = Callable[[DataInst, str], tuple[float, str]]


class GroundTruthLeak(AssertionError):
    """Raised when a redacted string still contains the ground-truth answer."""


def redact(text: str, inst: DataInst) -> str:
    """Strip any literal ground-truth answer from text (defense-in-depth).

    Feedback is authored gold-free by construction; ``redact`` is the boundary
    that guarantees it even if a scorer regresses, before the string can reach a
    reflection prompt.
    """
    gold = str(inst.get("gold", "")).strip()
    if gold and gold in text:
        text = text.replace(gold, "[REDACTED]")
    return text


def assert_no_ground_truth(text: str, inst: DataInst) -> None:
    """Fail loudly if the ground-truth answer appears in text.

    Used by the optimizers before feedback enters a reflection prompt, and by the
    unit tests to prove the redaction guarantee holds.
    """
    gold = str(inst.get("gold", "")).strip()
    if gold and gold in text:
        raise GroundTruthLeak(
            f"ground-truth answer leaked into reflection-bound text: {text!r}"
        )


_AIME_EXTRACT = AimeBoxedStrategy()


def aime_score_fn(inst: DataInst, completion: str) -> tuple[float, str]:
    """Score via the canonical AIME extract/score seams, with gold-free feedback.

    Reuses ``AimeBoxedStrategy.extract_and_validate`` (D-16/D-19b semantics,
    ``</think>``-robust) and ``score_aime`` — never re-implements extraction. The
    feedback describes format/correctness qualitatively and carries no numeric
    answer, then passes through ``redact`` as a final guard.
    """
    extracted, format_ok = _AIME_EXTRACT.extract_and_validate(completion)
    if not format_ok:
        feedback = (
            "FORMAT-INVALID: no \\boxed{N} with integer N in [0, 999] was found "
            "after the thinking region. The prompt must instruct the model to end "
            "its reply with \\boxed{N} and nothing after it."
        )
        return 0.0, redact(feedback, inst)
    if score_aime(extracted=extracted, gold=int(inst["gold"])):
        feedback = "CORRECT: the boxed answer matches the reference."
        return 1.0, redact(feedback, inst)
    feedback = (
        "WRONG: a well-formed boxed answer was produced but it does not match the "
        "reference. The reasoning likely erred; the format is fine."
    )
    return 0.0, redact(feedback, inst)
