"""Bounded script-request routing through the existing RobotEnvironment.

This is a typed host endpoint, not a Python/shell executor or a host socket.
A future qualified script transport may carry its JSON envelopes over stdio.
The Environment owner retains lifecycle and in-flight action cancellation.
"""

from __future__ import annotations

import hmac
import json
import math
import secrets
import threading
import time
from collections import deque
from copy import deepcopy

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.tool_execution.environments.base import EnvironmentState
from alphaapollo.tool_execution.tools._bounded_write_worker import MAX_REQUEST_BYTES

_MAX_REQUEST_BYTES = MAX_REQUEST_BYTES
_MAX_RESPONSE_BYTES = 65536


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("nonfinite JSON number")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


class ScriptRequestBroker:
    """One capability channel, one existing Environment, one absolute deadline.

    Each admitted request becomes a normal Environment.step with the frozen
    grant set. Tool arguments, turns, native steps and public observation are
    owned by that Environment. No RobotEpisode or native backend is exposed.
    This component never starts agent-authored code. cancel() prevents further
    admission; existing Environment/runtime mechanisms own in-flight stopping.
    """

    def __init__(
        self,
        environment,
        *,
        allowed_tool_ids,
        deadline_monotonic,
        max_requests=32,
        origin=None,
    ):
        if (
            not isinstance(environment, RobotEnvironment)
            or environment.state is not EnvironmentState.ACTIVE
        ):
            raise ValueError("script routing requires an initialized active RobotEnvironment")
        if type(max_requests) is not int or not 1 <= max_requests <= 128:
            raise ValueError("script request budget must be within 1..128")
        if (
            isinstance(deadline_monotonic, bool)
            or not isinstance(deadline_monotonic, (int, float))
            or not math.isfinite(deadline_monotonic)
            or deadline_monotonic <= time.monotonic()
        ):
            raise ValueError("script routing requires a future absolute monotonic deadline")
        timeout = environment._tool_timeout_s
        if timeout is None:
            raise ValueError(
                "script routing requires an explicitly bounded Environment tool timeout"
            )
        granted = frozenset(allowed_tool_ids)
        available = {spec.tool_id for spec in environment.tool_specs()}
        if not granted or not granted.issubset(available):
            raise ValueError("script grants must be drawn from the Environment catalog")
        self._environment = environment
        self._session = environment.session
        self._binding = (self._session.session_id, self._session.branch_id, self._session.actor)
        self._grants = granted
        self._deadline = float(deadline_monotonic)
        self._timeout = timeout
        self._budget = max_requests
        self._attempts = self._sequence = 0
        self._seen = set()
        self._token = secrets.token_hex(32)
        self._channel = secrets.token_hex(16)
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._closed = False
        self._rows = deque(maxlen=max_requests)
        # Where the requests come from (for example the bash call that started the
        # program); recorded in every admitted step's scope. Absent by default.
        self._origin = None if origin is None else json.loads(json.dumps(dict(origin)))
        # The last admitted step's transition, for the owner that must end its own
        # call when a script's request ended the Episode. Never sent to the script.
        self.last_transition = None

    @property
    def session_token(self):
        """Operator transport capability; never include in tool evidence or files."""
        return self._token

    @property
    def execution_evidence(self):
        with self._lock:
            return deepcopy(
                {
                    "kind": "environment_script_requests",
                    "channel_id": self._channel,
                    "session_id": self._binding[0],
                    "branch_id": self._binding[1],
                    "actor": self._binding[2],
                    "allowed_tool_ids": sorted(self._grants),
                    "max_requests": self._budget,
                    "attempts": self._attempts,
                    "cancelled": self._cancelled.is_set(),
                    "closed": self._closed,
                    "executes_agent_code": False,
                    **({} if self._origin is None else {"origin": deepcopy(self._origin)}),
                    "requests": list(self._rows),
                }
            )

    def cancel(self):
        self._cancelled.set()

    def close(self):
        self._cancelled.set()
        with self._lock:
            self._closed = True
            self._token = ""

    def handle(self, request_json, *, session_token):
        if (
            not isinstance(session_token, str)
            or not session_token.isascii()
            or not hmac.compare_digest(session_token, self._token)
            or not self._token
        ):
            return {"error": "session_mismatch"}
        if self._cancelled.is_set():
            return {"error": "cancelled"}
        with self._lock:
            if self._closed or self._cancelled.is_set():
                return {"error": "closed"}
            if (
                self._environment.session is not self._session
                or (self._session.session_id, self._session.branch_id, self._session.actor)
                != self._binding
                or self._environment._tool_timeout_s != self._timeout
                or self._environment.state is not EnvironmentState.ACTIVE
            ):
                return {"error": "environment_unavailable"}
            if self._attempts >= self._budget:
                return {"error": "request_budget_exhausted"}
            self._attempts += 1
            row = {"attempt": self._attempts, "admitted": False}
            self._rows.append(row)
            try:
                if (
                    not isinstance(request_json, str)
                    or len(request_json) > _MAX_REQUEST_BYTES
                    or len(request_json.encode("utf-8")) > _MAX_REQUEST_BYTES
                ):
                    raise ValueError("oversize protocol")
                request = json.loads(
                    request_json,
                    object_pairs_hook=_object,
                    parse_constant=_nonfinite,
                    parse_float=_finite_float,
                )
                if not isinstance(request, dict) or set(request) != {
                    "id",
                    "sequence",
                    "tool",
                    "arguments",
                }:
                    raise ValueError("invalid envelope")
                if (
                    not isinstance(request["id"], str)
                    or not 1 <= len(request["id"]) <= 128
                    or not isinstance(request["tool"], str)
                    or not 1 <= len(request["tool"]) <= 64
                    or not isinstance(request["arguments"], dict)
                    or type(request["sequence"]) is not int
                ):
                    raise ValueError("invalid envelope fields")
            except (ValueError, TypeError, RecursionError, UnicodeEncodeError):
                row["error"] = "invalid_request"
                return {"error": row["error"]}
            row.update(
                {"id": request["id"], "sequence": request["sequence"], "tool": request["tool"]}
            )
            if request["id"] in self._seen:
                row["error"] = "duplicate_request"
            elif request["sequence"] != self._sequence + 1:
                row["error"] = "sequence_mismatch"
            elif self._cancelled.is_set():
                row["error"] = "cancelled"
            elif self._deadline - time.monotonic() < self._timeout:
                row["error"] = "deadline_exhausted"
            if "error" in row:
                return {"error": row["error"]}
            self._sequence = request["sequence"]
            self._seen.add(request["id"])
            action = {
                "tool_calls": [
                    {
                        "id": request["id"],
                        "type": "function",
                        "function": {
                            "name": request["tool"],
                            "arguments": json.dumps(request["arguments"], allow_nan=False),
                        },
                    }
                ]
            }
            row["admitted"] = True
            row["session_step_before"] = self._session.step_index
            started = time.monotonic()
            try:
                transition = self._environment.step(
                    action,
                    allowed_tool_ids=self._grants,
                    workflow_scope={
                        "kind": "script_request",
                        "channel_id": self._channel,
                        "sequence": request["sequence"],
                        "request_id": request["id"],
                        **({} if self._origin is None else {"origin": deepcopy(self._origin)}),
                    },
                )
                self.last_transition = transition
                observation = transition.observation
                if not isinstance(observation, str):
                    raise TypeError("script protocol requires a public text observation")
                raw = observation.encode("utf-8")
                if len(raw) > _MAX_RESPONSE_BYTES:
                    observation = (
                        raw[:_MAX_RESPONSE_BYTES].decode("utf-8", "ignore")
                        + "\n[Public observation truncated.]"
                    )
                row["returned"] = True
                return {
                    "id": request["id"],
                    "sequence": request["sequence"],
                    "observation": observation,
                    "done": transition.done,
                }
            except Exception as error:
                self._closed = True
                row["error"] = type(error).__name__
                return {"error": "environment_failure", "id": request["id"]}
            finally:
                row["elapsed_s"] = time.monotonic() - started
                row["session_step_after"] = self._session.step_index
