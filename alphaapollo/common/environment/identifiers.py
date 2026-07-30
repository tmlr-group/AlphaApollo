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

"""Stable identifiers for resumable Environment trajectories."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EnvironmentRunKey:
    """Experiment coordinates that identify one matched-condition sample."""

    condition: str
    problem_id: str
    seed: int

    def __post_init__(self) -> None:
        for field_name in ("condition", "problem_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be non-empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an int")

    @property
    def run_id(self) -> str:
        canonical = json.dumps(
            {
                "condition": self.condition,
                "problem_id": self.problem_id,
                "seed": self.seed,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:24]
        return f"environment-run-{digest}"


def make_environment_run_id(
    *,
    condition: str,
    problem_id: str,
    seed: int,
) -> str:
    return EnvironmentRunKey(
        condition=condition,
        problem_id=problem_id,
        seed=seed,
    ).run_id


__all__ = ["EnvironmentRunKey", "make_environment_run_id"]
