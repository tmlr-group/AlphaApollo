"""Cooperative dispatch control, separate from observational progress callbacks."""

from .sandbox.base import CancellationToken


class StopRequested(RuntimeError):
    """No further dispatch is allowed; remote computation may still be active."""


class RunControl(CancellationToken):
    def __init__(self):
        super().__init__()
        self.cleanup_errors = []

    def check(self):
        if self.cancelled:
            raise StopRequested("Stop requested; further generation and tool dispatch disabled.")
