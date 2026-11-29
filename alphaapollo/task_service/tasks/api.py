"""Task resources, explicit actions and bounded artifact reads."""

from pathlib import Path
from urllib.parse import parse_qs

from alphaapollo.task_service.conversations.views import context_projection
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.storage import MAX_FILE_BYTES, read_bytes, read_json
from alphaapollo.task_service.tasks.projections import artifact_projection
from alphaapollo.task_service.tasks.state import elapsed


def read_collection(service):
    return {"tasks": service.inventory()}


def read_task(service, parts, query):
    task = service.view(parts[3])
    task["elapsed_s"] = elapsed(task)
    if len(parts) == 4:
        result = {"task": task}
    elif len(parts) == 5 and parts[4] == "verification":
        from alphaapollo.task_service.tasks.verification import view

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
    return result


def mutate(service, action, parts, body):
    from alphaapollo.task_service.api import ResourceResponse

    if action == "verification":
        from alphaapollo.task_service.tasks.verification import submit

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


def _read_artifact(service, task_id, task, artifact_id, *, limit=MAX_FILE_BYTES):
    from alphaapollo.task_service.api import ResourceResponse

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
