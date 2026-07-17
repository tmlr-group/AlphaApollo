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

"""F1 fitness: AIME scoring + the GT-redaction guarantee (Xiao review #111.4)."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.fitness import (
    GroundTruthLeak,
    aime_score_fn,
    assert_no_ground_truth,
    redact,
)

INST = {"problem": "Compute 31 * 4.", "gold": 124}


def test_correct_answer_scores_one() -> None:
    score, _ = aime_score_fn(INST, "The answer is \\boxed{124}.")
    assert score == 1.0


def test_wrong_answer_scores_zero() -> None:
    score, feedback = aime_score_fn(INST, "The answer is \\boxed{125}.")
    assert score == 0.0
    assert "WRONG" in feedback


def test_format_invalid_scores_zero() -> None:
    score, feedback = aime_score_fn(INST, "I think it is one hundred twenty four.")
    assert score == 0.0
    assert "FORMAT-INVALID" in feedback


def test_correct_feedback_never_leaks_gold() -> None:
    """The load-bearing guarantee: a CORRECT verdict must not reveal the answer."""
    _, feedback = aime_score_fn(INST, "The answer is \\boxed{124}.")
    assert "124" not in feedback
    assert_no_ground_truth(feedback, INST)  # must not raise


def test_redact_strips_gold() -> None:
    assert redact("the reference is 124 exactly", INST) == "the reference is [REDACTED] exactly"


def test_assert_no_ground_truth_raises_on_leak() -> None:
    with pytest.raises(GroundTruthLeak):
        assert_no_ground_truth("the gold answer is 124", INST)
