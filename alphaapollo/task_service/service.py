"""One admitted task, canonical Apollo execution, and durable application state."""

from __future__ import annotations

import fcntl
import json
import threading
from pathlib import Path

from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.migrate import MARKER, PENDING
from alphaapollo.task_service.models.actions import ModelActions
from alphaapollo.task_service.models.manager import LocalModels
from alphaapollo.task_service.storage import read_json
from alphaapollo.task_service.tasks.actions import TaskActions
from alphaapollo.task_service.tasks.lifecycle import TaskLifecycle
from alphaapollo.task_service.tasks.registry import register_profiles, restore_tasks
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now
from alphaapollo.task_service.tasks.views import TaskViews


class TaskService(TaskLifecycle, TaskActions, TaskViews, ModelActions):
    """Registry paths are operator input, never browser input. No task replay."""

    def __init__(self, registry: Path, state: Path):
        raw = json.loads(registry.read_text())
        if raw.get("version") != 1 or not raw.get("projects"):
            raise ValueError("registry version 1 with at least one project is required")
        self.state = state.resolve()
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock_file = (self.state / ".service.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            raise ValueError("another workbench owns this state directory") from None
        self.lock = threading.RLock()
        self.jobs = {}
        self.projects = {}
        self.profiles = {}
        self.histories = {}
        self.worker = None
        self.monitor = None
        self.closing = False
        self.recovered_ids = set()
        self.legacy_quarantine = set()
        self.models = None
        try:
            if (self.state / MARKER).exists():
                destination = read_json(self.state, MARKER).get("destination")
                raise ValueError(f"This state was relocated to {destination}; use that directory.")
            if (self.state / PENDING).exists():
                raise ValueError(
                    "Migration is not finalized; rerun the same migration command first."
                )
            self.models = LocalModels(raw.get("models", []), self.state)
            register_profiles(self, raw)
            restore_tasks(self)
            self._reconcile()
            from alphaapollo.task_service.conversations import Conversations

            self.conversations = Conversations(self)
            self.models.start_monitor()
        except Exception:
            if self.models is not None:
                self.models.shutdown()
            self.lock_file.close()
            raise

    def shutdown(self):
        try:
            self._shutdown_worker()
        finally:
            try:
                if self.models is not None:
                    self.models.shutdown()
            finally:
                try:
                    if self.monitor is not None:
                        self.monitor.join(timeout=3)
                finally:
                    self.lock_file.close()
