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

"""Product-neutral fitness redaction contract."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.fitness import (
    GroundTruthLeak,
    assert_no_ground_truth,
    redact,
    validate_score_result,
)

INST = {"problem": "Compute 31 * 4.", "gold": 124}


def test_redact_strips_gold() -> None:
    assert redact("the reference is 124 exactly", INST) == "the reference is [REDACTED] exactly"


def test_assert_no_ground_truth_raises_on_leak() -> None:
    with pytest.raises(GroundTruthLeak):
        assert_no_ground_truth("the gold answer is 124", INST)


@pytest.mark.parametrize("score", [True, "1", float("nan"), float("inf")])
def test_score_boundary_rejects_non_numeric_or_nonfinite_values(score) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_score_result(score, "feedback", INST)


def test_score_boundary_rejects_non_string_feedback() -> None:
    with pytest.raises(TypeError, match="feedback"):
        validate_score_result(1.0, None, INST)
