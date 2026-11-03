"""Loopback-only versioned HTTP boundary, using the repository's stdlib pattern."""

from __future__ import annotations

import hashlib
import json
import secrets
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .projection import artifact_projection, context_projection
from .recovery import supports_conversation
from .service import RequestError, elapsed
from .storage import read_bytes, read_json

ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/apollo.png": ("apollo.png", "image/png"),
    "/diana.png": ("diana.png", "image/png"),
    "/hebe.png": ("hebe.png", "image/png"),
}


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, service, port=0):
        self.service = service
        self.session = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), Handler)
        # Cookies are host-scoped, so simultaneous loopback ports need distinct names.
        self.cookie_name = f"alpha_session_{self.server_port}"
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.asset_digest = hashlib.sha256(
            b"".join(
                files("alphaapollo.workbench").joinpath("web", name).read_bytes()
                for name, _ in ASSETS.values()
            )
        ).hexdigest()


class Handler(BaseHTTPRequestHandler):
    server: WorkbenchServer

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def log_message(self, *args):
        # Request bodies, URL parameters and cookies never enter access logs.
        pass

    def reply(self, status, body, mime="application/json", cookie=False):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime != "image/png" else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        if cookie:
            self.send_header(
                "Set-Cookie",
                f"{self.server.cookie_name}={self.server.session}; "
                "HttpOnly; SameSite=Strict; Path=/",
            )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def guard(self, mutation=False):
        for header in ("Host", "Origin", "Content-Length", "Cookie", "X-Alpha-Request"):
            if len(self.headers.get_all(header, [])) > 1:
                raise RequestError(
                    "invalid_headers", "Duplicate request headers are not supported."
                )
        if self.headers.get("Host") != self.server.origin.removeprefix("http://"):
            raise RequestError(
                "host_rejected", "Use the exact loopback URL printed by the service.", 403
            )
        if self.headers.get("Transfer-Encoding"):
            raise RequestError("invalid_framing", "Transfer encoding is not supported.")
        origin = self.headers.get("Origin")
        if origin and origin != self.server.origin:
            raise RequestError("origin_rejected", "Only this workbench origin is allowed.", 403)
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise RequestError("origin_rejected", "Cross-site access is not allowed.", 403)
        if mutation and (
            origin != self.server.origin or self.headers.get("X-Alpha-Request") != "1"
        ):
            raise RequestError(
                "origin_required",
                "Submission requires the workbench origin and request header.",
                403,
            )

    def authenticate(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            token = cookie.get(self.server.cookie_name)
            valid = token is not None and secrets.compare_digest(token.value, self.server.session)
        except Exception:
            valid = False
        if not valid:
            raise RequestError(
                "session_required", "Open the workbench page to establish a local session.", 403
            )

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def do_OPTIONS(self):
        self.reply(
            405,
            {
                "error": {
                    "code": "method_not_allowed",
                    "message": "Cross-origin access is unavailable.",
                }
            },
        )

    def handle_request(self, mutation):
        try:
            self.guard(mutation)
            parsed = urlsplit(self.path)
            path = parsed.path
            if not mutation and path in ASSETS:
                name, mime = ASSETS[path]
                self.reply(
                    200,
                    files("alphaapollo.workbench").joinpath("web", name).read_bytes(),
                    mime,
                    cookie=path == "/",
                )
                return
            self.authenticate()
            if not path.startswith("/api/v1/"):
                raise RequestError("unknown_api", "Use a supported /api/v1 resource.", 404)
            service = self.server.service
            if mutation:
                parts = path.strip("/").split("/")
                action = (
                    parts[4] if len(parts) == 5 and parts[:3] == ["api", "v1", "tasks"] else None
                )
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
                    }
                ):
                    raise RequestError(
                        "unknown_route", "Submission is the only supported operation.", 404
                    )
                if self.headers.get("Content-Type") != "application/json":
                    raise RequestError("content_type", "Use application/json.", 415)
                try:
                    size = int(self.headers.get("Content-Length", "-1"))
                except ValueError:
                    size = -1
                if not 0 < size <= 32768:
                    raise RequestError("body_limit", "Request body must be 1–32,768 bytes.", 413)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise RequestError("incomplete_body", "Request body was incomplete.")
                body = json.loads(raw)
                if model_route:
                    model = service.model_action(parts[3], parts[4], body)
                    self.reply(200, {"api_version": 1, "model": model})
                    return
                if conversation_route:
                    conversation = (
                        service.conversations.create(body)
                        if len(parts) == 3
                        else service.conversations.mutate(parts[3], parts[4], body)
                    )
                    self.reply(200, {"api_version": 1, "conversation": conversation})
                    return
                if action == "stop":
                    if body != {}:
                        raise RequestError(
                            "invalid_stop", "Stop accepts an empty JSON object only."
                        )
                    task, created = service.stop(parts[3]), False
                elif action == "approval":
                    task, created = service.decide(parts[3], body), False
                elif action in {"resume", "restart"}:
                    task, created = service.continue_task(parts[3], body, resume=action == "resume")
                elif action == "pause-read":
                    if body != {}:
                        raise RequestError(
                            "invalid_pause", "Pause accepts an empty JSON object only."
                        )
                    task, created = service.pause_read(parts[3]), False
                else:
                    task, created = service.submit(body)
                self.reply(
                    202 if created else 200, {"api_version": 1, "task": task, "created": created}
                )
                return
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
                    "asset_sha256": self.server.asset_digest,
                    "capabilities": {
                        "run": True,
                        "evaluate": False,
                        "improve": False,
                        "streaming": any(
                            p["settings"]["client"].get("stream") for p in service.profiles.values()
                        ),
                        "cancellation": True,
                        "action_approval": True,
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
                        "conversation": service.conversations.view(
                            service.conversations.read(parts[3])
                        )
                    }
            elif len(parts) >= 4 and parts[:3] == ["api", "v1", "tasks"]:
                task = service.view(parts[3])
                task["elapsed_s"] = elapsed(task)
                if len(parts) == 4:
                    result = {"task": task}
                elif len(parts) == 5 and parts[4] == "events":
                    cursor = int(parse_qs(parsed.query).get("after", ["0"])[0])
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
                    artifact_id = parts[5]
                    if artifact_id not in task["artifacts"]:
                        raise RequestError(
                            "unknown_artifact", "Artifact is not registered for this task.", 404
                        )
                    if artifact_id == "context" and "context" in task["artifacts"]:
                        self.reply(
                            200,
                            context_projection(read_json(service.state / parts[3], "context.json")),
                        )
                    elif artifact_id == "operations":
                        self.reply(200, task["operations"])
                    elif artifact_id == "read-boundary":
                        self.reply(200, task["recovery"])
                    elif artifact_id in {"answer", "trajectory", "configuration", "provenance"}:
                        self.reply(200, artifact_projection(task["evidence"], artifact_id))
                    else:
                        registered = service.histories[parts[3]]
                        name = registered["artifacts"][artifact_id]
                        suffix = Path(name).suffix.lower()
                        if suffix not in {".txt", ".md", ".log", ".png"}:
                            raise RequestError(
                                "unsupported_artifact",
                                "Only reviewed text and PNG attachments are supported; "
                                "JSON/configuration use authorized projections.",
                                415,
                            )
                        data = read_bytes(Path(registered["directory"]), name)
                        if suffix == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                            raise RequestError("invalid_image", "Artifact is not a PNG.")
                        if suffix != ".png":
                            data.decode("utf-8")
                        self.reply(200, data, "image/png" if suffix == ".png" else "text/plain")
                    return
                else:
                    raise RequestError("unknown_route", "Resource not found.", 404)
            else:
                raise RequestError("unknown_route", "Resource not found.", 404)
            self.reply(200, {"api_version": 1, **result})
        except RequestError as exc:
            self.reply(
                exc.status, {"api_version": 1, "error": {"code": exc.code, "message": str(exc)}}
            )
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            self.reply(
                400,
                {
                    "error": {
                        "code": "invalid_data",
                        "message": "Malformed request or artifact; "
                        "inspect the preserved local evidence.",
                    }
                },
            )
        except OSError:
            self.reply(
                404,
                {
                    "error": {
                        "code": "artifact_unavailable",
                        "message": "Artifact is unavailable or cannot be read safely.",
                    }
                },
            )
