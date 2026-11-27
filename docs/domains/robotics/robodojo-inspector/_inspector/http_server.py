"""HTTP/1.1 handler, routes, gzip JSON responses, and optional Pillow JPEG streaming cache."""

from __future__ import annotations

import gzip
import io
import json
import mimetypes
import threading
import urllib.parse
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .catalog import TrajectoryCatalog
from .constants import HEX64_RE

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover - optional speedup when Pillow is installed
    _PILImage = None

DEFAULT_WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class InspectorHTTPHandler(BaseHTTPRequestHandler):
    catalog: TrajectoryCatalog
    web_dir: Path
    _jpeg_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
    _jpeg_lock = threading.Lock()
    _jpeg_cache_max = 1500

    protocol_version = "HTTP/1.1"
    server_version = "RoboDojoInspector/1.2"

    def log_message(self, fmt: str, *args: Any) -> None:
        msg = fmt % args
        if "/api/artifact" in msg and " 200 " in msg:
            return
        print(f"[inspector] {self.address_string()} - {msg}", flush=True)

    def _send_json(self, data: Any, status: int = 200, *, head_only: bool = False) -> None:
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept_enc and len(raw) > 1024
        body = gzip.compress(raw, compresslevel=5) if use_gzip else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_file(
        self,
        path: Path,
        content_type: str | None = None,
        immutable: bool = False,
        *,
        head_only: bool = False,
    ) -> None:
        if not path.is_file():
            self._send_json(
                {"error": f"file not found: {path.name}"}, status=404, head_only=head_only
            )
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control",
            "public, max-age=86400, immutable"
            if immutable
            else "no-store, no-cache, must-revalidate",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        immutable: bool = False,
        *,
        head_only: bool = False,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control",
            "public, max-age=86400, immutable"
            if immutable
            else "no-store, no-cache, must-revalidate",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _encode_jpeg_cached(self, path: Path, quality: int) -> bytes | None:
        if _PILImage is None:
            return None
        st = path.stat()
        key = (str(path), st.st_mtime_ns, quality)
        with self._jpeg_lock:
            cached = self._jpeg_cache.get(key)
            if cached is not None:
                self._jpeg_cache.move_to_end(key)
                return cached
        with _PILImage.open(path) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            jpeg_bytes = buf.getvalue()
        with self._jpeg_lock:
            self._jpeg_cache[key] = jpeg_bytes
            self._jpeg_cache.move_to_end(key)
            while len(self._jpeg_cache) > self._jpeg_cache_max:
                self._jpeg_cache.popitem(last=False)
        return jpeg_bytes

    def do_HEAD(self) -> None:
        self._handle_get_or_head(head_only=True)

    def do_GET(self) -> None:
        self._handle_get_or_head(head_only=False)

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if route in ("/", "/index.html"):
                return self._send_file(
                    self.web_dir / "index.html", "text/html; charset=utf-8", head_only=head_only
                )
            if route.startswith("/static/"):
                rel = route[len("/static/") :]
                target = (self.web_dir / rel).resolve()
                if not target.is_relative_to(self.web_dir.resolve()):
                    return self._send_json({"error": "forbidden"}, status=403, head_only=head_only)
                return self._send_file(target, head_only=head_only)
            if route == "/api/health":
                return self._send_json(
                    {"ok": True, "service": "robodojo-inspector"}, head_only=head_only
                )
            if route == "/api/catalog":
                return self._send_json(self.catalog.list_catalog(), head_only=head_only)
            if route == "/api/episode":
                ep_id = (qs.get("id") or [""])[0]
                if not ep_id:
                    return self._send_json({"error": "missing id"}, status=400, head_only=head_only)
                return self._send_json(self.catalog.get_episode_payload(ep_id), head_only=head_only)
            if route == "/api/turn_context":
                ep_id = (qs.get("id") or [""])[0]
                turn_idx = int((qs.get("turn") or ["0"])[0])
                return self._send_json(
                    self.catalog.get_turn_context(ep_id, turn_idx), head_only=head_only
                )
            if route == "/api/artifact":
                ep_id = (qs.get("id") or [""])[0]
                h = (qs.get("hash") or [""])[0]
                if not ep_id or not HEX64_RE.match(h):
                    return self._send_json(
                        {"error": "invalid artifact params"}, status=400, head_only=head_only
                    )
                ep_dir = self.catalog.get_episode_dir(ep_id)
                art_path = (ep_dir / "artifacts" / h[:2] / h).resolve()
                if not art_path.is_relative_to((ep_dir / "artifacts").resolve()):
                    return self._send_json({"error": "forbidden"}, status=403, head_only=head_only)
                fmt = (qs.get("fmt") or ["png"])[0].lower()
                if fmt in ("jpeg", "jpg") and art_path.is_file():
                    raw_q = (qs.get("q") or ["82"])[0]
                    try:
                        quality = max(40, min(95, int(raw_q)))
                    except ValueError:
                        quality = 82
                    jpeg_bytes = self._encode_jpeg_cached(art_path, quality)
                    if jpeg_bytes is not None:
                        return self._send_bytes(
                            jpeg_bytes, "image/jpeg", immutable=True, head_only=head_only
                        )
                return self._send_file(art_path, "image/png", immutable=True, head_only=head_only)

            self._send_json({"error": f"not found: {route}"}, status=404, head_only=head_only)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, status=404, head_only=head_only)
        except (ValueError, FileNotFoundError) as exc:
            self._send_json({"error": str(exc)}, status=400, head_only=head_only)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"}, status=500, head_only=head_only
            )

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/roots":
            return self._send_json({"error": "not found"}, status=404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 65536))
            body = json.loads(raw.decode("utf-8") or "{}")
            path_str = str(body.get("path", "")).strip()
            if not path_str:
                return self._send_json(
                    {"error": "Please enter a directory path on the server"}, status=400
                )
            added = self.catalog.add_root(path_str)
            cat = self.catalog.list_catalog()
            return self._send_json({"added": str(added), "catalog": cat})
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=400)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    roots: list[str] | None = None,
    web_dir: Path | None = None,
) -> ReusableThreadingHTTPServer:
    resolved_web = web_dir or DEFAULT_WEB_DIR
    catalog = TrajectoryCatalog(roots or [])
    handler_cls = type(
        "BoundInspectorHTTPHandler",
        (InspectorHTTPHandler,),
        {"web_dir": resolved_web, "catalog": catalog},
    )
    return ReusableThreadingHTTPServer((host, port), handler_cls)
