# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bounded Regina tool contracts and subprocess lifecycle.

This module deliberately does not import Regina.  The optional GPL-2.0+
binding is loaded only in an isolated child process, while the base package can
still construct and test the public tool contract without Regina installed.
Task policy, candidate acceptance, and incumbent retention belong to a trusted
task Verifier and are not implemented here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.process_group import signal_process_group
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.common.execution.tools.registry import ToolCatalog

REGINA_ADAPTER_VERSION = "1"
REGINA_SCHEMA_VERSION = 1
REGINA_INSPECT_TOOL_ID = "regina_inspect"
REGINA_PROPOSE_OR_APPLY_TOOL_ID = "regina_propose_or_apply"
REGINA_TOOL_SOURCE = "AlphaApollo Regina bounded semantic adapter"

_MAX_CROSSINGS = 16
_MAX_ZERO_CROSSING_COMPONENTS = 1
_MAX_CANDIDATES = 10
_MAX_REQUEST_BYTES = 512 * 1024
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
# DefaultEnvironment retains at most 1,024 bytes from each stream. Regina's
# model-visible stdout must fit that contract in full: a truncated JSON suffix
# is not a usable structured observation. The trusted Verifier talks to
# ReginaProcessClient directly and therefore keeps the larger process bound.
_MAX_AGENT_STDOUT_BYTES = 1024
_DEFAULT_TIMEOUT_S = 10.0
_DEFAULT_MAX_TEMPORARY_INCREASE = 2
_WORKER_MODULE = "alphaapollo.common.execution.tools.math._regina_worker"
_POST_KILL_DRAIN_SECONDS = 1.0
_MAX_BOOTSTRAP_DIAGNOSTIC_BYTES = 4096
_SAFE_PROCESS_ENVIRONMENT = (
    "CONDA_PREFIX",
    "DYLD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "PATH",
    "PYTHONPATH",
    "SYSTEMROOT",
    "TZ",
    "VIRTUAL_ENV",
)


class ReginaProtocolError(ValueError):
    """A Regina request or state violates the bounded public contract."""


class ReginaProcessError(RuntimeError):
    """A typed failure returned by or while managing the Regina child process."""

    def __init__(self, category: str, message: str) -> None:
        if not category or not message:
            raise ValueError("ReginaProcessError requires a category and message")
        self.category = category
        super().__init__(message)


def _strict_int(value: object, name: str, *, minimum: int = 0) -> int:
    # JSON Schema treats a finite integral float (for example ``3.0``) as an
    # integer.  ToolCatalog follows that rule, so normalize the same values at
    # the semantic boundary instead of accepting a call and then wasting an
    # Agent turn on a contradictory validation error.
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ReginaProtocolError(f"{name} must be an integer >= {minimum}")
    return value


def _strict_keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    unknown = sorted(set(value) - expected)
    if unknown:
        raise ReginaProtocolError(f"{name} contains unknown fields: {unknown}")


def _canonical_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def state_digest(pd: list[list[int]], zero_crossing_components: int) -> str:
    """Return the stable identity digest for reconstructable knot state."""

    return _canonical_digest(
        {
            "pd": pd,
            "zero_crossing_components": zero_crossing_components,
        }
    )


@dataclass(frozen=True, slots=True)
class KnotState:
    """Complete reconstructable Regina state plus redundant computed metadata."""

    pd: tuple[tuple[int, int, int, int], ...]
    zero_crossing_components: int
    crossing_count: int
    component_count: int
    digest: str

    @classmethod
    def from_mapping(cls, value: object) -> KnotState:
        if not isinstance(value, Mapping):
            raise ReginaProtocolError("state must be an object")
        raw = dict(value)
        required = {
            "pd",
            "zero_crossing_components",
            "crossing_count",
            "component_count",
            "digest",
        }
        _strict_keys(raw, required, "state")
        missing = sorted(required - set(raw))
        if missing:
            raise ReginaProtocolError(f"state is missing required fields: {missing}")

        pd_value = raw["pd"]
        if not isinstance(pd_value, list):
            raise ReginaProtocolError("state.pd must be an array")
        if len(pd_value) > _MAX_CROSSINGS:
            raise ReginaProtocolError(f"state.pd exceeds {_MAX_CROSSINGS} crossings")
        pd: list[tuple[int, int, int, int]] = []
        for index, crossing in enumerate(pd_value):
            if not isinstance(crossing, list) or len(crossing) != 4:
                raise ReginaProtocolError(f"state.pd[{index}] must contain exactly four integers")
            items = tuple(
                _strict_int(item, f"state.pd[{index}][{position}]", minimum=1)
                for position, item in enumerate(crossing)
            )
            pd.append(items)  # type: ignore[arg-type]

        crossing_count = _strict_int(raw["crossing_count"], "state.crossing_count")
        if crossing_count != len(pd):
            raise ReginaProtocolError("state.crossing_count must equal len(state.pd)")
        zero = _strict_int(
            raw["zero_crossing_components"],
            "state.zero_crossing_components",
        )
        if zero > _MAX_ZERO_CROSSING_COMPONENTS:
            raise ReginaProtocolError(
                f"state.zero_crossing_components exceeds {_MAX_ZERO_CROSSING_COMPONENTS} components"
            )
        component_count = _strict_int(raw["component_count"], "state.component_count")
        if component_count != 1:
            raise ReginaProtocolError(
                "state.component_count must be exactly 1; this bounded adapter accepts knots, "
                "not multi-component links"
            )
        if pd and zero != 0:
            raise ReginaProtocolError(
                "a knot with crossings cannot also contain a zero-crossing component"
            )
        if not pd and zero != 1:
            raise ReginaProtocolError(
                "an empty knot PD must contain exactly one zero-crossing component"
            )

        labels = [label for crossing in pd for label in crossing]
        if pd:
            expected_labels = set(range(1, 2 * len(pd) + 1))
            if set(labels) != expected_labels or set(Counter(labels).values()) != {2}:
                raise ReginaProtocolError(
                    "state.pd labels must be 1..2n with every label appearing exactly twice"
                )
        elif labels:
            raise ReginaProtocolError("an empty state.pd cannot contain strand labels")

        plain_pd = [list(crossing) for crossing in pd]
        expected_digest = state_digest(plain_pd, zero)
        digest = raw["digest"]
        if not isinstance(digest, str) or digest != expected_digest:
            raise ReginaProtocolError("state.digest does not match state.pd and trivial components")
        return cls(tuple(pd), zero, crossing_count, component_count, digest)

    @classmethod
    def build(
        cls,
        pd: list[list[int]],
        *,
        zero_crossing_components: int,
        component_count: int,
    ) -> KnotState:
        """Build a state from engine-owned counts and its machine-readable PD."""

        value = {
            "pd": pd,
            "zero_crossing_components": zero_crossing_components,
            "crossing_count": len(pd),
            "component_count": component_count,
            "digest": state_digest(pd, zero_crossing_components),
        }
        return cls.from_mapping(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pd": [list(crossing) for crossing in self.pd],
            "zero_crossing_components": self.zero_crossing_components,
            "crossing_count": self.crossing_count,
            "component_count": self.component_count,
            "digest": self.digest,
        }


_MOVE_FIELDS: dict[str, tuple[str, ...]] = {
    "R1_REMOVE": ("crossing_index",),
    "R2_REMOVE": ("crossing_index",),
    "R3": ("crossing_index", "side"),
    "R1_ADD": ("arc_id", "side", "sign"),
    "R2_ADD": ("upper_arc_id", "upper_side", "lower_arc_id", "lower_side"),
}


def validate_move(value: object) -> dict[str, Any]:
    """Validate and canonicalize one state-local Regina move locator."""

    if not isinstance(value, Mapping):
        raise ReginaProtocolError("move must be an object")
    raw = dict(value)
    operation = raw.get("operation")
    if not isinstance(operation, str) or operation not in _MOVE_FIELDS:
        raise ReginaProtocolError(f"move.operation must be one of {sorted(_MOVE_FIELDS)}")
    expected = {"operation", *_MOVE_FIELDS[operation]}
    _strict_keys(raw, expected, "move")
    missing = sorted(expected - set(raw))
    if missing:
        raise ReginaProtocolError(f"move is missing required fields: {missing}")

    canonical: dict[str, Any] = {"operation": operation}
    for name in _MOVE_FIELDS[operation]:
        minimum = -1 if name.endswith("arc_id") or name == "sign" else 0
        canonical[name] = _strict_int(raw[name], f"move.{name}", minimum=minimum)
    for name in ("side", "upper_side", "lower_side"):
        if name in canonical and canonical[name] not in (0, 1):
            raise ReginaProtocolError(f"move.{name} must be 0 or 1")
    if "sign" in canonical and canonical["sign"] not in (-1, 1):
        raise ReginaProtocolError("move.sign must be -1 or 1")
    return canonical


_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Complete reconstructable knot state. Regina calls are stateless: pass the complete "
        "returned state and digest into every later call rather than relying on hidden worker "
        "state or workspace files."
    ),
    "additionalProperties": False,
    "properties": {
        "pd": {
            "type": "array",
            "description": (
                "Complete Regina planar-diagram code. Crossing tuple order defines the "
                "state-local crossing indices used by move locators."
            ),
            "maxItems": _MAX_CROSSINGS,
            "items": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "integer", "minimum": 1},
            },
        },
        "zero_crossing_components": {
            "type": "integer",
            "minimum": 0,
            "maximum": _MAX_ZERO_CROSSING_COMPONENTS,
            "description": "Unknot components omitted by PD encoding.",
        },
        "crossing_count": {
            "type": "integer",
            "minimum": 0,
            "description": "Redundant trusted count; must equal the number of PD tuples.",
        },
        "component_count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 1,
            "description": "Exactly one knot component; multi-component links are rejected.",
        },
        "digest": {
            "type": "string",
            "description": "SHA-256 identity of PD plus zero-crossing components.",
        },
    },
    "required": [
        "pd",
        "zero_crossing_components",
        "crossing_count",
        "component_count",
        "digest",
    ],
}

_MOVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "description": (
        "Operation-discriminated state-local locator. Required fields by operation: "
        "R1_REMOVE/R2_REMOVE -> crossing_index; R3 -> crossing_index + side; "
        "R1_ADD -> arc_id + side + sign; R2_ADD -> upper_arc_id + upper_side + "
        "lower_arc_id + lower_side. Supplying only operation is invalid."
    ),
    "properties": {
        "operation": {
            "type": "string",
            "enum": list(_MOVE_FIELDS),
            "description": "One allowlisted Reidemeister operation.",
        },
        "crossing_index": {
            "type": "integer",
            "minimum": 0,
            "description": "Crossing index local to the supplied state's PD tuple order.",
        },
        "side": {
            "type": "integer",
            "minimum": 0,
            "maximum": 1,
            "description": "Regina side locator: 0 for left, 1 for right.",
        },
        "sign": {
            "type": "integer",
            "minimum": -1,
            "maximum": 1,
            "description": "New R1 crossing sign; only -1 and 1 are accepted.",
        },
        "arc_id": {
            "type": "integer",
            "minimum": -1,
            "description": "State-local strand ID; -1 selects a zero-crossing component.",
        },
        "upper_arc_id": {
            "type": "integer",
            "minimum": -1,
            "description": "State-local upper strand ID for R2 addition.",
        },
        "upper_side": {
            "type": "integer",
            "minimum": 0,
            "maximum": 1,
            "description": "Side of the upper arc: 0 for left, 1 for right.",
        },
        "lower_arc_id": {
            "type": "integer",
            "minimum": -1,
            "description": "State-local lower strand ID for R2 addition.",
        },
        "lower_side": {
            "type": "integer",
            "minimum": 0,
            "maximum": 1,
            "description": "Side of the lower arc: 0 for left, 1 for right.",
        },
    },
    "required": ["operation"],
}

REGINA_INSPECT_SPEC = ToolSpec(
    tool_id=REGINA_INSPECT_TOOL_ID,
    description=(
        "Use only to validate and inspect one complete serialized knot diagram of at most 16 "
        "crossings. Requires Regina's Python bindings from the math-regina extra and runs in a "
        "fresh bounded worker process. Calls keep no hidden interpreter or file state: copy the "
        "returned complete state and digest into later Regina calls. Structured diagnostics do "
        "not simplify, score, accept, or retain a candidate. Start with the complete state "
        "supplied by the task or Verifier."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {"state": _STATE_SCHEMA},
        "required": ["state"],
    },
    source=REGINA_TOOL_SOURCE,
)

REGINA_PROPOSE_OR_APPLY_SPEC = ToolSpec(
    tool_id=REGINA_PROPOSE_OR_APPLY_TOOL_ID,
    description=(
        "Use only to enumerate bounded legal Reidemeister moves or apply one exact returned "
        "state-local locator. Requires Regina's Python bindings from the math-regina extra and "
        "uses a fresh worker process. Enumerate first; never invent indices. Pass each complete "
        "returned state and digest into the next call. The structured move/state result is "
        "execution evidence only: replay, scoring, acceptance, and retention belong to the task "
        "Verifier. Example: enumerate with a small limit, apply one returned locator, then "
        "submit that exact receipt and state."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["enumerate", "apply"],
                "description": "Enumerate legal locators or apply exactly one supplied move.",
            },
            "state": _STATE_SCHEMA,
            "move": _MOVE_SCHEMA,
            "include_additions": {
                "type": "boolean",
                "description": "Also enumerate bounded R1/R2 additions when true.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_CANDIDATES,
                "description": (
                    "Requested result limit, capped again by system policy. Move families are "
                    "interleaved fairly when additions are enabled; retry with a smaller limit "
                    "if the structured result would exceed the Agent observation budget."
                ),
            },
        },
        "required": ["mode", "state"],
    },
    source=REGINA_TOOL_SOURCE,
)

REGINA_TOOL_SPECS = (REGINA_INSPECT_SPEC, REGINA_PROPOSE_OR_APPLY_SPEC)


@runtime_checkable
class ReginaClient(Protocol):
    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]: ...


@dataclass(slots=True)
class ReginaProcessClient:
    """Own one-shot Regina child processes and their timeout/cleanup boundary."""

    python_executable: str = sys.executable
    max_request_bytes: int = _MAX_REQUEST_BYTES
    max_response_bytes: int = _MAX_RESPONSE_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.python_executable, str) or not self.python_executable.strip():
            raise ValueError("python_executable must be a non-empty string")
        for name in ("max_request_bytes", "max_response_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Regina subprocess timeout must be finite and positive")
        encoded = json.dumps(
            dict(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if len(encoded.encode("utf-8")) > self.max_request_bytes:
            raise ReginaProcessError("validation", "Regina request exceeds the size limit")
        environment = {
            key: os.environ[key] for key in _SAFE_PROCESS_ENVIRONMENT if key in os.environ
        }
        environment["PYTHONUNBUFFERED"] = "1"
        completed = _run_worker_process(
            [self.python_executable, "-m", _WORKER_MODULE],
            input_text=encoded,
            timeout_s=timeout_s,
            environment=environment,
        )

        if len(completed.stdout.encode("utf-8")) > self.max_response_bytes:
            raise ReginaProcessError("protocol", "Regina response exceeds the size limit")
        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            if completed.returncode != 0:
                if _worker_bootstrap_failed(completed.stderr):
                    raise ReginaProcessError(
                        "startup",
                        "Regina worker could not start in the selected Python; install "
                        "AlphaApollo and the optional 'math-regina' extra in that interpreter",
                    ) from exc
                raise ReginaProcessError(
                    "execution",
                    "Regina subprocess exited before returning a structured result",
                ) from exc
            raise ReginaProcessError("parse", "Regina subprocess returned invalid JSON") from exc
        if not isinstance(envelope, Mapping):
            raise ReginaProcessError("protocol", "Regina subprocess response must be an object")
        if completed.returncode != 0 or envelope.get("ok") is not True:
            error = envelope.get("error")
            if isinstance(error, Mapping):
                category = error.get("category")
                message = error.get("message")
                if isinstance(category, str) and category and isinstance(message, str) and message:
                    raise ReginaProcessError(category, message)
            raise ReginaProcessError("execution", "Regina subprocess failed")
        result = envelope.get("result")
        if not isinstance(result, Mapping):
            raise ReginaProcessError("protocol", "Regina subprocess omitted its result object")
        return dict(result)


@dataclass(slots=True)
class ReginaToolExecutor:
    """Execute the two bounded model-visible Regina operations."""

    client: ReginaClient = field(default_factory=ReginaProcessClient)
    timeout_s: float = _DEFAULT_TIMEOUT_S
    max_candidates: int = _MAX_CANDIDATES
    max_temporary_crossing_increase: int = _DEFAULT_MAX_TEMPORARY_INCREASE
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.client, ReginaClient):
            raise TypeError("client must implement ReginaClient")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        for name in ("max_candidates", "max_temporary_crossing_increase"):
            minimum = 0 if name == "max_temporary_crossing_increase" else 1
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.max_candidates > _MAX_CANDIDATES:
            raise ValueError(f"max_candidates cannot exceed {_MAX_CANDIDATES}")

    @property
    def allowed_tool_ids(self) -> frozenset[str]:
        return frozenset(spec.tool_id for spec in REGINA_TOOL_SPECS)

    @property
    def catalog(self) -> ToolCatalog:
        return ToolCatalog(REGINA_TOOL_SPECS)

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if self._closed:
            raise RuntimeError("ReginaToolExecutor is closed")
        if not isinstance(request, ToolRequest):
            raise TypeError("ReginaToolExecutor expects ToolRequest")
        if not isinstance(context, ExecutionContext):
            raise TypeError("ReginaToolExecutor expects ExecutionContext")
        if request.tool_id not in self.allowed_tool_ids:
            raise ValueError(f"unsupported Regina tool: {request.tool_id!r}")
        spec = self.catalog.resolve(request)
        if not isinstance(spec, ToolSpec):
            return self._error_response(request, "validation", spec.message, code=spec.code)

        try:
            payload = self._worker_payload(request)
            timeout_s = context.effective_timeout_s(self.timeout_s)
            if timeout_s is None:  # The executor default always supplies one.
                raise AssertionError("Regina timeout resolution produced no bound")
            result = self.client.invoke(payload, timeout_s=timeout_s)
            stdout = json.dumps(
                {"ok": True, "result": dict(result)},
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            if len(stdout.encode("utf-8")) > _MAX_AGENT_STDOUT_BYTES:
                raise ReginaProcessError(
                    "observation",
                    "Regina result does not fit the Agent observation budget; retry "
                    "enumeration with a smaller limit",
                )
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=stdout,
            )
        except ReginaProtocolError as exc:
            return self._error_response(request, "validation", str(exc))
        except ReginaProcessError as exc:
            return self._error_response(request, exc.category, str(exc))

    def _worker_payload(self, request: ToolRequest) -> dict[str, Any]:
        arguments = dict(request.arguments)
        state = KnotState.from_mapping(arguments.pop("state", None))
        if request.tool_id == REGINA_INSPECT_TOOL_ID:
            if arguments:
                raise ReginaProtocolError(
                    f"regina_inspect contains unexpected fields: {sorted(arguments)}"
                )
            return {
                "action": "inspect",
                "state": state.to_dict(),
            }

        mode = arguments.pop("mode", None)
        if mode == "enumerate":
            if "move" in arguments:
                raise ReginaProtocolError("move is only allowed when mode='apply'")
            include_additions = arguments.pop("include_additions", False)
            if not isinstance(include_additions, bool):
                raise ReginaProtocolError("include_additions must be a boolean")
            limit = arguments.pop("limit", self.max_candidates)
            limit = _strict_int(limit, "limit", minimum=1)
            if limit > self.max_candidates:
                raise ReginaProtocolError(
                    f"limit cannot exceed the system-owned maximum {self.max_candidates}"
                )
            if arguments:
                raise ReginaProtocolError(
                    f"enumerate contains unexpected fields: {sorted(arguments)}"
                )
            return {
                "action": "enumerate",
                "state": state.to_dict(),
                "include_additions": include_additions,
                "limit": limit,
                "max_temporary_crossing_increase": self.max_temporary_crossing_increase,
            }
        if mode == "apply":
            move = validate_move(arguments.pop("move", None))
            if arguments:
                raise ReginaProtocolError(f"apply contains unexpected fields: {sorted(arguments)}")
            return {
                "action": "apply",
                "state": state.to_dict(),
                "move": move,
                "max_temporary_crossing_increase": self.max_temporary_crossing_increase,
            }
        raise ReginaProtocolError("mode must be 'enumerate' or 'apply'")

    @staticmethod
    def _error_response(
        request: ToolRequest,
        category: str,
        message: str,
        *,
        code: str | None = None,
    ) -> ToolResponse:
        error = {"category": category, "message": message}
        if code is not None:
            error["code"] = code
        stdout = json.dumps(
            {"ok": False, "error": error},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
            exit_code=1,
        )

    def close(self) -> None:
        self._closed = True


__all__ = [
    "REGINA_ADAPTER_VERSION",
    "REGINA_INSPECT_SPEC",
    "REGINA_INSPECT_TOOL_ID",
    "REGINA_PROPOSE_OR_APPLY_SPEC",
    "REGINA_PROPOSE_OR_APPLY_TOOL_ID",
    "REGINA_SCHEMA_VERSION",
    "REGINA_TOOL_SPECS",
    "KnotState",
    "ReginaProcessClient",
    "ReginaProcessError",
    "ReginaProtocolError",
    "ReginaToolExecutor",
    "state_digest",
    "validate_move",
]


def _run_worker_process(
    argv: list[str],
    *,
    input_text: str,
    timeout_s: float,
    environment: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run one worker in an owned process group and always reap it.

    A Regina binding is native code and may create descendants. Killing only
    the Python worker on timeout would leave that subtree alive and holding the
    captured pipes, so the one-shot worker leads a new process group.
    """

    try:
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and module argv
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(environment),
            start_new_session=True,
        )
    except OSError as exc:
        raise ReginaProcessError("startup", "Regina subprocess could not start") from exc
    try:
        stdout, stderr = process.communicate(input_text, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        # The worker is stateless and one-shot. Immediate group-wide termination
        # avoids a grace-period race where the leader exits before its children.
        signal_process_group(process, signal.SIGKILL)
        try:
            process.communicate(timeout=_POST_KILL_DRAIN_SECONDS)
        except subprocess.TimeoutExpired:
            # Defensive direct-child fallback; start_new_session=True makes the
            # first group signal authoritative in normal operation.
            process.kill()
            process.communicate()
        raise ReginaProcessError("timeout", "Regina subprocess timed out") from exc
    except BaseException:
        if process.poll() is None:
            signal_process_group(process, signal.SIGKILL)
            process.communicate()
        raise
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def _worker_bootstrap_failed(stderr: str) -> bool:
    diagnostic = stderr.encode("utf-8", errors="replace")[:_MAX_BOOTSTRAP_DIAGNOSTIC_BYTES].decode(
        "utf-8", errors="replace"
    )
    return "Error while finding module specification" in diagnostic or (
        "Traceback (most recent call last):" in diagnostic
        and any(
            marker in diagnostic
            for marker in ("ModuleNotFoundError:", "ImportError:", "SyntaxError:")
        )
    )
