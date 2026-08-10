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

"""``WorkflowResult``: the stable outcome the batch runner and Learning consume.

One VanillaWorkflow run produces one of these. It carries the final answer and
enough provenance and metrics for the paired report -- verdict, round count, tool
usage per role, token usage, termination reason, and the on-disk trajectory
location -- without exposing any reasoning implementation detail or ground truth.

Correctness is deliberately NOT a field: the workflow never sees gold. The batch
runner scores ``final_answer`` against gold out of band (GT isolation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from alphaapollo.reasoning.runtimes.agent_runtime import TokenUsage

__all__ = ["WorkflowResult"]


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    session_id: str
    condition: str
    final_answer: str | None
    final_solution: str
    verdict: str  # last verifier verdict: "pass" | "fail" (or "error" for a failed run)
    verifier_passed: bool
    rounds: int  # number of solver candidates produced (>= 1)
    termination_reason: str  # "verifier_pass" | "max_rounds"
    usage: TokenUsage
    solver_tool_calls: int
    verifier_tool_calls: int
    solver_tool_failures: int
    verifier_tool_failures: int
    # Keyword-only defaults keep main's graph/custom result constructors valid.
    # Vanilla supplies the Python-only counters explicitly.
    solver_python_tool_failures: int = field(default=0, kw_only=True)
    verifier_python_tool_failures: int = field(default=0, kw_only=True)
    solver_python_tool_repairs: int = field(default=0, kw_only=True)
    verifier_python_tool_repairs: int = field(default=0, kw_only=True)
    trajectory_location: str
    config_digest: str
    certified: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "condition": self.condition,
            "final_answer": self.final_answer,
            "final_solution": self.final_solution,
            "verdict": self.verdict,
            "verifier_passed": self.verifier_passed,
            "certified": self.certified,
            "rounds": self.rounds,
            "termination_reason": self.termination_reason,
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
            "solver_tool_calls": self.solver_tool_calls,
            "verifier_tool_calls": self.verifier_tool_calls,
            "solver_tool_failures": self.solver_tool_failures,
            "verifier_tool_failures": self.verifier_tool_failures,
            "solver_python_tool_failures": self.solver_python_tool_failures,
            "verifier_python_tool_failures": self.verifier_python_tool_failures,
            "solver_python_tool_repairs": self.solver_python_tool_repairs,
            "verifier_python_tool_repairs": self.verifier_python_tool_repairs,
            "trajectory_location": self.trajectory_location,
            "config_digest": self.config_digest,
        }
