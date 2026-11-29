from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from alphaapollo.tool_execution import ExecutionContext, ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.default import (
    RoutedToolBridge,
    ToolBridgeResult,
    normalize,
)
from alphaapollo.tool_execution.tools import ToolCallRecord, ToolCatalog, ToolSpec


def _spec(tool_id: str) -> ToolSpec:
    return ToolSpec(
        tool_id=tool_id,
        description=f"Execute {tool_id}",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )


def _action(tool_id: str, value: object = "ok") -> dict[str, Any]:
    return {
        "id": f"call-{tool_id}",
        "function": {"name": tool_id, "arguments": {"value": value}},
    }


class _RecordingBridge:
    def __init__(self) -> None:
        self.requests: list[ToolRequest] = []
        self.close_count = 0

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
        del context
        request = normalize(action)
        assert isinstance(request, ToolRequest)
        self.requests.append(request)
        response = ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=request.arguments["value"],
        )
        return ToolBridgeResult(
            request=request,
            response=response,
            record=ToolCallRecord(tool_id=request.tool_id, stdout=response.stdout),
        )

    def close(self) -> None:
        self.close_count += 1


class _FailOnceCloseBridge(_RecordingBridge):
    def close(self) -> None:
        super().close()
        if self.close_count == 1:
            raise RuntimeError("close failed once")


CONTEXT = ExecutionContext(session_id="routed-tools")


def test_routes_multiple_tool_ids_and_validates_before_dispatch() -> None:
    first = _RecordingBridge()
    second = _RecordingBridge()
    catalog = ToolCatalog((_spec("first"), _spec("second")))
    bridge = RoutedToolBridge({"first": first, "second": second}, catalog=catalog)

    result = bridge.dispatch(_action("second", "value"), CONTEXT)
    rejected = bridge.dispatch(_action("first", 7), CONTEXT)

    assert result.response is not None
    assert result.response.stdout == "value"
    assert [request.tool_id for request in second.requests] == ["second"]
    assert first.requests == []
    assert isinstance(rejected.error, ToolError)
    assert rejected.error.code == "invalid_arguments"


def test_global_budget_applies_across_child_bridges() -> None:
    first = _RecordingBridge()
    second = _RecordingBridge()
    catalog = ToolCatalog((_spec("first"), _spec("second")))
    bridge = RoutedToolBridge(
        {"first": first, "second": second},
        catalog=catalog,
        max_tool_calls=1,
    )

    accepted = bridge.dispatch(_action("first"), CONTEXT)
    refused = bridge.dispatch(_action("second"), CONTEXT)

    assert accepted.attempted is True
    assert refused.refusal_code == "tool_budget_exhausted"
    assert second.requests == []


def test_ungranted_catalogued_tool_is_a_policy_error() -> None:
    selected = _RecordingBridge()
    catalog = ToolCatalog((_spec("selected"), _spec("not_granted")))
    bridge = RoutedToolBridge({"selected": selected}, catalog=catalog)

    result = bridge.dispatch(_action("not_granted"), CONTEXT)

    assert isinstance(result.error, ToolError)
    assert result.error.stage == "policy"
    assert result.error.code == "tool_not_granted"


def test_catalog_lists_only_routed_public_tools_in_catalog_order() -> None:
    child = _RecordingBridge()
    first, second, ungranted = _spec("first"), _spec("second"), _spec("ungranted")
    internal = replace(_spec("internal"), model_visible=False)
    bridge = RoutedToolBridge(
        {"second": child, "internal": child, "first": child},
        catalog=ToolCatalog((first, ungranted, internal, second)),
        allow_internal_tools=True,
    )

    assert bridge.tool_specs() == (first, second)
    assert child.requests == []
    bridge.close()


def test_shared_child_is_closed_once_and_close_is_idempotent() -> None:
    shared = _RecordingBridge()
    catalog = ToolCatalog((_spec("first"), _spec("second")))
    bridge = RoutedToolBridge({"first": shared, "second": shared}, catalog=catalog)

    bridge.close()
    bridge.close()

    assert shared.close_count == 1
    assert bridge.closed is True


def test_close_retries_only_the_child_whose_cleanup_failed() -> None:
    failing = _FailOnceCloseBridge()
    healthy = _RecordingBridge()
    catalog = ToolCatalog((_spec("first"), _spec("second")))
    bridge = RoutedToolBridge({"first": failing, "second": healthy}, catalog=catalog)

    with pytest.raises(RuntimeError, match="close failed once"):
        bridge.close()
    assert bridge.closed is False
    assert failing.close_count == 1
    assert healthy.close_count == 1

    bridge.close()

    assert failing.close_count == 2
    assert healthy.close_count == 1
    assert bridge.closed is True


def test_plain_model_output_bypasses_tool_routing() -> None:
    child = _RecordingBridge()
    bridge = RoutedToolBridge({"first": child}, catalog=ToolCatalog((_spec("first"),)))

    result = bridge.dispatch("final answer", CONTEXT)

    assert result.model_output == "final answer"
    assert child.requests == []


def test_internal_route_requires_an_explicit_trusted_opt_in() -> None:
    child = _RecordingBridge()
    internal_spec = replace(_spec("internal-operation"), model_visible=False)
    catalog = ToolCatalog((internal_spec,))
    with pytest.raises(ValueError, match="internal tool"):
        RoutedToolBridge({internal_spec.tool_id: child}, catalog=catalog)

    bridge = RoutedToolBridge(
        {internal_spec.tool_id: child}, catalog=catalog, allow_internal_tools=True
    )
    result = bridge.dispatch(_action(internal_spec.tool_id, "accepted"), CONTEXT)

    assert result.response.stdout == "accepted"
    assert catalog.get(internal_spec.tool_id).model_visible is False
    assert bridge.tool_specs() == ()
    bridge.close()


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_internal_route_opt_in_requires_a_boolean(value) -> None:
    child = _RecordingBridge()
    with pytest.raises(TypeError, match="allow_internal_tools"):
        RoutedToolBridge(
            {"first": child}, catalog=ToolCatalog((_spec("first"),)), allow_internal_tools=value
        )


@pytest.mark.parametrize("later_failure", [False, True])
def test_close_getter_failure_preserves_first_error_and_closes_later_child(later_failure):
    calls = []

    class FailingGetter(_RecordingBridge):
        @property
        def close(self):
            calls.append("first getter")
            raise ValueError("first getter failure")

    class LaterChild(_RecordingBridge):
        def close(self):
            calls.append("later close")
            if later_failure:
                raise RuntimeError("second close failure")
            super().close()

    later = LaterChild()
    bridge = RoutedToolBridge(
        {"first": FailingGetter(), "second": later},
        catalog=ToolCatalog((_spec("first"), _spec("second"))),
    )
    with pytest.raises(ValueError, match="first getter failure"):
        bridge.close()
    assert calls == ["first getter", "later close"]
    assert not bridge.closed
    assert later.close_count == (0 if later_failure else 1)
