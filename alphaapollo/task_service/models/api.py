"""Coordinate model changes with the task owner and execution lease."""

from __future__ import annotations

from alphaapollo.task_service.errors import RequestError as RequestError
from alphaapollo.task_service.migrate import storage_description
from alphaapollo.task_service.models.config import LIMITS
from alphaapollo.task_service.models.views import settings
from alphaapollo.task_service.tasks.recovery import (
    execution_lease,
)
from alphaapollo.task_service.tasks.state import ACTIVE as ACTIVE
from alphaapollo.task_service.tasks.state import ID as ID
from alphaapollo.task_service.tasks.state import TERMINAL as TERMINAL
from alphaapollo.task_service.tasks.state import elapsed as elapsed
from alphaapollo.task_service.tasks.state import now as now


class ModelActions:
    def model_inventory(self):
        with self.lock:
            busy = self.closing or self.worker is not None or bool(self.legacy_quarantine)
            lease = execution_lease(self.state)
            busy = busy or lease is None
            if lease is not None:
                lease.close()
            return {
                "models": self.models.inventory(),
                "busy": busy,
                "limits": LIMITS,
                "storage": storage_description(self.state),
            }

    def model_action(self, model_id, action, body):
        with self.lock:
            self._reconcile()
            if self.model_inventory()["busy"]:
                raise RequestError(
                    "model_busy",
                    "Wait for the active task and its cleanup before changing models.",
                    409,
                )
            try:
                result = self.models.action(model_id, action, body)
            except ValueError as exc:
                raise RequestError("model_action", str(exc), 409) from exc
            for profile in self.profiles.values():
                if profile.get("model_id") == model_id:
                    profile["settings"] = settings(profile["recipe"])
            return result


def read_collection(service):
    return service.model_inventory()


def mutate(service, parts, body):
    return service.model_action(parts[3], parts[4], body)
