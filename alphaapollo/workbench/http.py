"""Loopback-only versioned HTTP boundary, using the repository's stdlib pattern."""

from __future__ import annotations

import hashlib
import json
import secrets
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

from .api import RequestError, mutate_resource, read_resource, validate_mutation_route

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
                validate_mutation_route(path)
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
                response = mutate_resource(service, path, body)
            else:
                response = read_resource(
                    service, path, query=parsed.query, asset_digest=self.server.asset_digest
                )
            self.reply(response.status, response.body, response.mime)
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
