"""Cooperative dispatch control, separate from observational progress callbacks."""

import math
import time
from contextvars import ContextVar

from alphaapollo.tool_execution.sandbox.base import CancellationToken

# A DAG role holds this owner/resource for its entire Native invocation.
held_role_resource = ContextVar("apollo_held_role_resource", default=None)


class StopRequested(RuntimeError):
    """No further dispatch is allowed; remote computation may still be active."""


class RunControl(CancellationToken):
    def __init__(self, *, timeout_s=None):
        super().__init__()
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        self.deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self.cleanup_errors = []
        self.cleanup_unknown = []

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Workflow deadline expired; further dispatch disabled.")
        if self.cancelled:
            raise StopRequested("Stop requested; further generation and tool dispatch disabled.")

    def remaining_seconds(self):
        """Bound the next owned operation by the same absolute run deadline."""
        self.check()
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def continuation_messages(self):
        """Trusted application continuation; None preserves ordinary execution."""
        return None

    def history_messages(self):
        """Committed conversation prefix; the runtime appends its new user input."""
        return None

    def history_answer_only(self):
        """Explicitly restrict a history answer to one generation and no tools."""
        return False

    def prepare_messages(self, messages, tools, sampling, **options):
        """Optional bounded context assembly before request identity is computed."""
        self.check()
        return messages

    def commit_turn(self, turn, messages):
        """Optional durable boundary. Failure must prevent another dispatch."""

    def validate_action(self, action):
        """Application restrictions can narrow, never expand, tool policy."""
        self.check()
