"""Cooperative dispatch control, separate from observational progress callbacks."""

from .sandbox.base import CancellationToken


class StopRequested(RuntimeError):
    """No further dispatch is allowed; remote computation may still be active."""


class RunControl(CancellationToken):
    def __init__(self):
        super().__init__()
        self.cleanup_errors = []
        self.cleanup_unknown = []

    def check(self):
        if self.cancelled:
            raise StopRequested("Stop requested; further generation and tool dispatch disabled.")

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
