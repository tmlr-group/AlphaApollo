"""Match planner-side operations to the immutable step IDs held by the Environment."""

from __future__ import annotations

import json
from collections.abc import Mapping

from alphaapollo.tool_execution.tools.base import ToolError, ToolRequest
from alphaapollo.tool_execution.tools.registry import ToolCatalog


class PlannerStepReceipts:
    def __init__(self, mode, specs=()):
        self.mode = mode
        self.specs = {s.tool_id: s for s in specs}
        self.submitted = None

    def references(self, draft):
        """Return (tool, native request ID) pairs or None for a prose turn."""
        if not draft.tool_calls:
            return None
        results = {event.call_id: event for event in draft.observations if event.call_id}
        references = []
        for call in draft.tool_calls:
            event = results.get(call.id)
            if self._preflight_rejection(call, event):
                continue
            if self.mode is None:
                references.append((call.name, None))
                continue
            if event is None or event.tool_id != call.name:
                raise RuntimeError("planner operation is missing its matching tool result")
            blocks = event.raw.get("result", {}).get("content", [])
            if not blocks or blocks[0].get("type") != "text":
                raise RuntimeError("planner operation is missing its structured receipt")
            payload = json.loads(blocks[0]["text"])
            if call.name == "run_policy" and self.mode == "policy":
                for item in payload["calls"]:
                    if not item.get("id") or item.get("tool") not in self.specs:
                        raise RuntimeError("policy receipt has an invalid inner action")
                    references.append((item["tool"], item["id"]))
            elif self.mode == "background" and payload.get("status") == "submitted":
                action_id = payload.get("action_id")
                if self.submitted or not action_id or call.name not in self.specs:
                    raise RuntimeError("background submission has an invalid action ID")
                self.submitted = action_id
                references.append((call.name, action_id))
            elif self.mode == "background" and call.name == "collect_action":
                if payload.get("planner_control") != "rejected":
                    if not self.submitted or payload.get("collected_action_id") != self.submitted:
                        raise RuntimeError("collection does not match the submitted action")
                    self.submitted = None
            elif self.mode == "background" and payload.get("planner_control") == "rejected":
                continue
            else:
                references.append((call.name, None))
        return references

    def _preflight_rejection(self, call, event):
        # Pi can reject malformed arguments before invoking the MCP extension.
        # Revalidate the original arguments against the episode-owned schema.
        if (
            event is None
            or not event.failed
            or event.tool_id != call.name
            or call.name not in self.specs
            or not event.content.startswith(f'Validation failed for tool "{call.name}":')
        ):
            return False
        try:
            arguments = json.loads(call.arguments)
        except (TypeError, ValueError):
            return False
        if not isinstance(arguments, Mapping):
            return False
        request = ToolRequest(call_id=call.id, tool_id=call.name, arguments=arguments)
        error = ToolCatalog([self.specs[call.name]]).resolve(request)
        return isinstance(error, ToolError) and error.code == "invalid_arguments"
