"""Trusted Verifier session contract and feedback-chain policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from alphaapollo.common.execution.tools import ToolCatalog, ToolError, ToolRequest, ToolSpec

FIXTURE_ID = "stanford-armadillo-v1"
TOOL_ID = "cgal_feature_remesh"
_ACTIONS = ("initialize", "analyze", "rebalance", "verify")
_FOCUS_KINDS = ("quality", "head", "front", "silhouette", "max_error")
_PLACEMENT_POLICIES = ("lindstrom_turk", "bounded_normal_change")


def _object(properties: dict[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


CGAL_REMESH_SPEC = ToolSpec(
    tool_id=TOOL_ID,
    description=(
        "Initialize, inspect, locally rebalance, or verify one feature-preserving "
        "CGAL surface-remeshing snapshot."
    ),
    parameters=_object(
        {
            "fixture_id": {"type": "string", "enum": [FIXTURE_ID]},
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "snapshot_id": {"type": "string"},
            "focus_token": {"type": "string"},
            "donor_token": {"type": "string"},
            "batch_faces": {"type": "integer", "minimum": 100, "maximum": 4000},
            "target_edge_scale": {"type": "number", "minimum": 0.45, "maximum": 0.95},
            "placement_policy": {"type": "string", "enum": list(_PLACEMENT_POLICIES)},
            "prior_call_id": {"type": "string"},
        },
        ("fixture_id", "action"),
    ),
    model_visible=False,
    source="examples/math/cgal_remeshing trusted verifier",
)


class _Runner(Protocol):
    def invoke(self, request: Mapping[str, Any]) -> dict[str, Any]: ...

    def discard(self, snapshot_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class CgalInvocation:
    """One schema-checked request and its real CGAL result."""

    request: ToolRequest
    result: dict[str, Any]


class CgalToolSession:
    """Serve one linear remeshing session and reject fabricated feedback edges."""

    def __init__(self, runner: _Runner) -> None:
        self._runner = runner
        self._catalog = ToolCatalog((CGAL_REMESH_SPEC,))
        self._history: list[CgalInvocation] = []
        self._issued_tokens: set[str] = set()

    @property
    def history(self) -> tuple[CgalInvocation, ...]:
        return tuple(self._history)

    def invoke(
        self,
        *,
        call_id: str,
        arguments: Mapping[str, Any],
    ) -> CgalInvocation:
        request = ToolRequest(
            call_id=call_id,
            tool_id=TOOL_ID,
            arguments=dict(arguments),
            source="deterministic_feedback_policy",
        )
        resolved = self._catalog.resolve(request)
        if isinstance(resolved, ToolError):
            raise ValueError(f"CGAL tool request failed schema validation: {resolved.message}")
        if any(item.request.call_id == call_id for item in self._history):
            raise ValueError(f"duplicate CGAL call_id: {call_id}")
        self._validate_policy(request.arguments)
        result = self._runner.invoke(request.arguments)
        self._validate_result(result)
        invocation = CgalInvocation(request=request, result=result)
        self._history.append(invocation)
        self._issued_tokens = _result_tokens(result)
        return invocation

    def reject_last_candidate(self) -> CgalInvocation:
        """Discard one failed rebalance and restore its accepted parent as current."""

        if not self._history or self._history[-1].request.arguments["action"] != "rebalance":
            raise RuntimeError("only the latest rebalance candidate can be rejected")
        return self.reject_candidate(self._history[-1])

    def reject_candidate(self, candidate: CgalInvocation) -> CgalInvocation:
        """Unwind a rebalance and its optional verification as one transaction."""

        if candidate.request.arguments.get("action") != "rebalance":
            raise RuntimeError("only a rebalance candidate can be rejected")
        if self._history and self._history[-1] is candidate:
            pass
        elif (
            len(self._history) >= 2
            and self._history[-2] is candidate
            and self._history[-1].request.arguments.get("action") == "verify"
            and self._history[-1].result.get("snapshot_id") == candidate.result.get("snapshot_id")
        ):
            self._history.pop()
        else:
            raise RuntimeError("candidate is not the current uncommitted rebalance")
        rejected = self._history.pop()
        self._runner.discard(rejected.result["snapshot_id"])
        self._issued_tokens = _result_tokens(self._history[-1].result) if self._history else set()
        return rejected

    def _validate_policy(self, arguments: Mapping[str, Any]) -> None:
        if arguments["fixture_id"] != FIXTURE_ID:
            raise ValueError("CGAL request changed the frozen fixture")
        prior = arguments.get("prior_call_id")
        if not self._history:
            if arguments["action"] != "initialize" or prior is not None:
                raise ValueError("the first CGAL call must initialize without prior_call_id")
        else:
            expected = self._history[-1].request.call_id
            if prior != expected:
                raise ValueError(f"prior_call_id must reference immediate prior call {expected!r}")
            expected_snapshot = self._history[-1].result["snapshot_id"]
            if arguments.get("snapshot_id") != expected_snapshot:
                raise ValueError(
                    f"snapshot_id must reference current snapshot {expected_snapshot!r}"
                )

        action = arguments["action"]
        rebalance_fields = {
            "focus_token",
            "donor_token",
            "batch_faces",
            "target_edge_scale",
            "placement_policy",
        }
        supplied = rebalance_fields.intersection(arguments)
        if action == "rebalance":
            missing = rebalance_fields - supplied
            if missing:
                raise ValueError(f"rebalance request is missing: {', '.join(sorted(missing))}")
            for name in ("focus_token", "donor_token"):
                if arguments[name] not in self._issued_tokens:
                    raise ValueError(f"{name} was not issued by the immediate prior CGAL result")
        elif supplied:
            raise ValueError(f"{action} request cannot provide rebalance-only fields")

    @staticmethod
    def _validate_result(result: object) -> None:
        if not isinstance(result, dict):
            raise RuntimeError("CGAL tool returned a non-object result")
        required = ("status", "snapshot_id", "snapshot_sha256", "metrics", "engine_version")
        missing = [name for name in required if name not in result]
        if missing:
            raise RuntimeError(f"CGAL tool result is missing: {', '.join(missing)}")
        if result["status"] not in {"COMPLETED", "VERIFIED"}:
            raise RuntimeError(f"CGAL tool did not complete: {result['status']!r}")
        if not isinstance(result["metrics"], dict) or not result["metrics"]:
            raise RuntimeError("CGAL tool returned no mesh metrics")


def _result_tokens(result: Mapping[str, Any]) -> set[str]:
    return {
        item["token"]
        for group in (result.get("hotspots", []), result.get("donors", []))
        for item in group
        if isinstance(item, dict) and isinstance(item.get("token"), str)
    }


__all__ = ["CGAL_REMESH_SPEC", "CgalInvocation", "CgalToolSession", "FIXTURE_ID", "TOOL_ID"]
