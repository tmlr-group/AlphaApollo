"""Bounded public stage history; model reports never become execution facts."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from alphaapollo.tool_execution.environments import EnvironmentTransition


class WorkflowHistory:
    """Project existing Environment evidence without revealing backend state.

    A requested target and a successful tool return do not prove that a target
    was reached. Keep both alongside measured step counters and public feedback.
    Full, unbounded audit evidence remains owned by the Environment.
    """

    def __init__(self) -> None:
        self._facts: deque[dict[str, Any]] = deque(maxlen=12)
        self._reports: deque[dict[str, Any]] = deque(maxlen=6)

    def record(self, transition: EnvironmentTransition, *, scope: Mapping[str, Any]) -> None:
        metadata = transition.metadata
        public = metadata.get("observation", {})
        request = metadata.get("tool_request")
        tool = public.get("tool", {})
        if isinstance(request, Mapping) and request["tool_id"] != "finish":
            ledger = metadata["robotics_execution"]["turn"]
            arguments = request.get("arguments", {})
            # 'reason' is the model's interpretation, not an actuator parameter.
            fact = deepcopy(
                {
                    **scope,
                    "tool_id": request["tool_id"],
                    "requested_arguments": {
                        key: value for key, value in arguments.items() if key != "reason"
                    },
                    "disposition": ledger.get("disposition"),
                    "tool_result": tool,
                    "policy_steps_before": ledger["episode_steps_before"],
                    "policy_steps_after": ledger["episode_steps_after"],
                    "observation": public.get("observation", {}),
                }
            )
            for key in ("requested_arguments", "tool_result", "observation"):
                if len(json.dumps(fact[key])) > 2000:
                    fact[key] = {"omitted": True, "reason": "public_history_size_limit"}
            self._facts.append(fact)
        report = public.get("planner_text")
        if isinstance(request, Mapping) and request["tool_id"] == "finish":
            report = request.get("arguments", {}).get("summary")
        if isinstance(report, str) and report.strip():
            self._reports.append(
                {
                    **scope,
                    "text": report[:2000],
                    "truncated": len(report) > 2000,
                    "unverified": True,
                }
            )
        # Bound text as well as row count: tool output and model prose vary in
        # size. Omission never turns a partial plan or claim into an executed act.
        for rows, limit in ((self._facts, 8000), (self._reports, 4000)):
            while len(rows) > 1 and len(json.dumps(list(rows))) > limit:
                rows.popleft()

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(
            {"execution_facts": list(self._facts), "model_reports": list(self._reports)}
        )
