"""Versioned business API consumed by independent workbench applications.

HTTP authentication, request framing and static assets belong to the application.
These functions retain Apollo's task ownership, approvals, durable history and
safe artifact projections. They never return arbitrary filesystem capabilities.
"""

from dataclasses import dataclass

from alphaapollo.task_service.conversations import api as conversation_api
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.migrate import application_directory
from alphaapollo.task_service.models import api as model_api
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.tasks import api as task_api
from alphaapollo.task_service.tasks.recovery import supports_conversation

WORKBENCH_API_VERSION = 1

__all__ = [
    "WORKBENCH_API_VERSION",
    "ResourceResponse",
    "RequestError",
    "TaskService",
    "application_directory",
    "read_resource",
    "mutate_resource",
    "validate_mutation_route",
]


@dataclass(frozen=True, slots=True)
class ResourceResponse:
    status: int
    body: object
    mime: str = "application/json"


def read_resource(
    service: TaskService, path: str, *, query: str = "", asset_digest: str = ""
) -> ResourceResponse:
    """Read a versioned public resource, using authorized business projections."""
    parts = path.strip("/").split("/")
    if path == "/api/v1/bootstrap":
        result = {
            "projects": list(service.projects.values()),
            "profiles": [
                {
                    **{
                        k: p[k]
                        for k in (
                            "id",
                            "project_id",
                            "name",
                            "settings",
                            "device_observation",
                        )
                    },
                    "conversation_supported": supports_conversation(p["recipe"]),
                    "python_profile_id": p.get("python_profile_id"),
                    "model_id": p.get("model_id"),
                    "python_enabled": p["recipe"]["environment"]["type"] == "local_python",
                }
                for p in service.profiles.values()
            ],
            "asset_sha256": asset_digest,
            "capabilities": {
                "run": True,
                "evaluate": False,
                "improve": False,
                "streaming": any(
                    p["settings"]["client"].get("stream") for p in service.profiles.values()
                ),
                "cancellation": True,
                "action_approval": True,
                "artifact_verification": True,
                "conversations": True,
                "model_management": bool(service.models.entries),
            },
        }
    elif path == "/api/v1/models":
        result = model_api.read_collection(service)
    elif path == "/api/v1/tasks":
        result = task_api.read_collection(service)
    elif path == "/api/v1/conversations":
        result = conversation_api.read_collection(service)
    elif len(parts) == 4 and parts[:3] == ["api", "v1", "conversations"]:
        result = conversation_api.read_conversation(service, parts[3])
    elif len(parts) >= 4 and parts[:3] == ["api", "v1", "tasks"]:
        result = task_api.read_task(service, parts, query)
        if isinstance(result, ResourceResponse):
            return result
    else:
        raise RequestError("unknown_route", "Resource not found.", 404)
    return ResourceResponse(200, {"api_version": 1, **result})


def mutate_resource(service: TaskService, path: str, body: object) -> ResourceResponse:
    """Apply one authenticated request through the existing business services."""
    action, conversation_route, model_route, parts = validate_mutation_route(path)
    if model_route:
        model = model_api.mutate(service, parts, body)
        return ResourceResponse(200, {"api_version": 1, "model": model})
    if conversation_route:
        conversation = conversation_api.mutate(service, parts, body)
        return ResourceResponse(200, {"api_version": 1, "conversation": conversation})
    return task_api.mutate(service, action, parts, body)


def validate_mutation_route(path: str):
    """Reject unsupported routes before a transport reads the request body."""
    parts = path.strip("/").split("/")
    action = parts[4] if len(parts) == 5 and parts[:3] == ["api", "v1", "tasks"] else None
    conversation_route = parts[:3] == ["api", "v1", "conversations"] and len(parts) in {
        3,
        5,
    }
    model_route = len(parts) == 5 and parts[:3] == ["api", "v1", "models"]
    if (
        not conversation_route
        and not model_route
        and path != "/api/v1/tasks"
        and action
        not in {
            "stop",
            "approval",
            "resume",
            "restart",
            "pause-read",
            "verification",
        }
    ):
        raise RequestError("unknown_route", "Submission is the only supported operation.", 404)
    return action, conversation_route, model_route, parts
