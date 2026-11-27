"""Versioned business API consumed by independent workbench applications.

HTTP authentication, request framing and static assets belong to the application.
These functions retain Apollo's task ownership, approvals, durable history and
safe artifact projections. They never return arbitrary filesystem capabilities.
"""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs

from alphaapollo.task_service.conversations.views import context_projection
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.migrate import application_directory
from alphaapollo.task_service.service import TaskService
from alphaapollo.task_service.storage import MAX_FILE_BYTES, read_bytes, read_json
from alphaapollo.task_service.tasks.projections import artifact_projection
from alphaapollo.task_service.tasks.recovery import supports_conversation
from alphaapollo.task_service.tasks.state import elapsed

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
        result = service.model_inventory()
    elif path == "/api/v1/tasks":
        result = {"tasks": service.inventory()}
    elif path == "/api/v1/conversations":
        result = service.conversations.inventory()
    elif len(parts) == 4 and parts[:3] == ["api", "v1", "conversations"]:
        with service.lock:
            result = {
                "conversation": service.conversations.view(service.conversations.read(parts[3]))
            }
    elif len(parts) >= 4 and parts[:3] == ["api", "v1", "tasks"]:
        task = service.view(parts[3])
        task["elapsed_s"] = elapsed(task)
        if len(parts) == 4:
            result = {"task": task}
        elif len(parts) == 5 and parts[4] == "verification":
            from alphaapollo.task_service.verification import view

            result = {
                "verification": view(service, parts[3], _verification_resolver(service, parts[3]))
            }
        elif len(parts) == 5 and parts[4] == "events":
            cursor = int(parse_qs(query).get("after", ["0"])[0])
            events = task.get("events") or []
            last = events[-1]["seq"] if events else 0
            reset = not 0 <= cursor <= last
            result = {
                "events": [e for e in events if reset or e["seq"] > cursor],
                "cursor": last,
                "reset": reset,
                "task": task,
            }
        elif len(parts) == 6 and parts[4] == "artifacts":
            return _read_artifact(service, parts[3], task, parts[5])
        else:
            raise RequestError("unknown_route", "Resource not found.", 404)
    else:
        raise RequestError("unknown_route", "Resource not found.", 404)
    return ResourceResponse(200, {"api_version": 1, **result})


def mutate_resource(service: TaskService, path: str, body: object) -> ResourceResponse:
    """Apply one authenticated request through the existing business services."""
    action, conversation_route, model_route, parts = validate_mutation_route(path)
    if model_route:
        model = service.model_action(parts[3], parts[4], body)
        return ResourceResponse(200, {"api_version": 1, "model": model})
    if conversation_route:
        conversation = (
            service.conversations.create(body)
            if len(parts) == 3
            else service.conversations.mutate(parts[3], parts[4], body)
        )
        return ResourceResponse(200, {"api_version": 1, "conversation": conversation})
    if action == "verification":
        from alphaapollo.task_service.verification import submit

        result = submit(service, parts[3], body, _verification_resolver(service, parts[3]))
        return ResourceResponse(200, {"api_version": 1, "verification": result})
    if action == "stop":
        if body != {}:
            raise RequestError("invalid_stop", "Stop accepts an empty JSON object only.")
        task, created = service.stop(parts[3]), False
    elif action == "approval":
        task, created = service.decide(parts[3], body), False
    elif action in {"resume", "restart"}:
        task, created = service.continue_task(parts[3], body, resume=action == "resume")
    elif action == "pause-read":
        if body != {}:
            raise RequestError("invalid_pause", "Pause accepts an empty JSON object only.")
        task, created = service.pause_read(parts[3]), False
    else:
        task, created = service.submit(body)
    return ResourceResponse(
        202 if created else 200, {"api_version": 1, "task": task, "created": created}
    )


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


def _read_artifact(service, task_id, task, artifact_id, *, limit=MAX_FILE_BYTES):
    if artifact_id not in task["artifacts"]:
        raise RequestError("unknown_artifact", "Artifact is not registered for this task.", 404)
    if artifact_id == "context" and "context" in task["artifacts"]:
        return ResourceResponse(
            200,
            context_projection(read_json(service.state / task_id, "context.json")),
        )
    elif artifact_id == "operations":
        return ResourceResponse(200, task["operations"])
    elif artifact_id == "read-boundary":
        return ResourceResponse(200, task["recovery"])
    elif artifact_id in {"answer", "trajectory", "configuration", "provenance"}:
        return ResourceResponse(200, artifact_projection(task["evidence"], artifact_id))
    else:
        registered = service.histories[task_id]
        name = registered["artifacts"][artifact_id]
        suffix = Path(name).suffix.lower()
        if suffix not in {".txt", ".md", ".log", ".png"}:
            raise RequestError(
                "unsupported_artifact",
                "Only reviewed text and PNG attachments are supported; "
                "JSON/configuration use authorized projections.",
                415,
            )
        data = read_bytes(Path(registered["directory"]), name, limit=limit)
        if suffix == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RequestError("invalid_image", "Artifact is not a PNG.")
        if suffix != ".png":
            data.decode("utf-8")
        return ResourceResponse(200, data, "image/png" if suffix == ".png" else "text/plain")


def _verification_resolver(service, task_id):
    def resolve(artifact_id):
        import json

        if not isinstance(artifact_id, str) or "/" in artifact_id:
            raise RequestError("unknown_artifact", "Artifact must be a registered identifier.")
        # Resolve the task identity before any filesystem path is constructed.
        task = service.view(task_id)
        response = _read_artifact(service, task_id, task, artifact_id, limit=65536)
        content = (
            response.body
            if isinstance(response.body, bytes)
            else json.dumps(response.body, ensure_ascii=False, allow_nan=False).encode()
        )
        if len(content) > 65536:
            raise ValueError("public artifact exceeds the verification byte ceiling")
        return content

    return resolve
