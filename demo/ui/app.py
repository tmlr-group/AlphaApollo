"""Assemble and serve the read-only cross-domain demo Workbench."""

from __future__ import annotations

import gzip
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from demo.adapters.bio import build_view, find_baseline_runs, find_runs
from demo.adapters.math_view import build_math_view
from demo.adapters.vla_view import build_vla_view, resolve_vla_video
from demo.ui import components
from demo.ui.state import Selection

TITLE = "AlphaApollo Evolution Workbench"
PAGES = frozenset({"bio", "vla", "math"})
UI_ASSETS = {
    "/ui-assets/bio_evolution.css": ("bio_evolution.css", "text/css; charset=utf-8"),
    "/ui-assets/bio_drug_replay.js": ("bio_drug_replay.js", "text/javascript; charset=utf-8"),
    "/ui-assets/bio_replay.js": ("bio_replay.js", "text/javascript; charset=utf-8"),
    "/ui-assets/math_replay.css": ("math_replay.css", "text/css; charset=utf-8"),
    "/ui-assets/math_replay.js": ("math_replay.js", "text/javascript; charset=utf-8"),
}
STATIC_ROOT = Path(__file__).parent / "static"


def _selected_page(query: str) -> str:
    selected = parse_qs(query).get("view", ["bio"])[0]
    return selected if selected in PAGES else "bio"


def _empty(runs_dir: Path) -> str:
    return (
        f"<h1>{TITLE}</h1>"
        f"<p class=sub>Nothing to show: no <code>demo_run.json</code> under "
        f"<code>{components.esc(runs_dir)}</code>.</p>"
        "<p class=sub>Attach a compatible BIO bundle with <code>--bio-runs</code>.</p>"
    )


def render(
    runs_dir: Path,
    query: str = "",
    *,
    math_data: Path | None = None,
    math_runs: tuple[Path, ...] | None = None,
    vla_bundle: Path | None = None,
) -> str:
    """The whole page for one request. Pure, so a test can read it without a socket."""
    runs = find_runs(runs_dir)
    page_name = _selected_page(query)
    selection = Selection.read(query, runs)
    if page_name == "bio" and selection.run is None:
        return components.page(TITLE, f"<div class=panel>{_empty(runs_dir)}</div>", "")

    if page_name == "bio":
        assert selection.run is not None
        view = build_view(selection.run, baseline_runs=find_baseline_runs(runs_dir))
        page_run_id = view["run_id"]
        left = components.bio_run_sidebar(runs, selection.run)
        if view.get("kind") == "state_drug_perturbation_gpu_smoke":
            content = components.workbench_blocks(
                overview=(
                    components.bio_drug_task_summary(view)
                    + components.bio_drug_workflow(view)
                    + components.bio_drug_run_summary(view)
                ),
                replay=components.bio_drug_replay(view),
                details=components.bio_drug_details(view),
            )
        else:
            content = components.workbench_blocks(
                overview=(
                    components.bio_task_summary(view)
                    + components.bio_baseline_comparison(view)
                    + components.demo_overview(view)
                ),
                replay=components.bio_step_replay(view),
                details=components.bio_step_details(view),
            )
    elif page_name == "vla":
        case_id = parse_qs(query).get("case", [None])[0]
        vla_view = build_vla_view(vla_bundle, case_id) if vla_bundle is not None else None
        if vla_view is None:
            left = components.empty_run_sidebar("VLA")
            content = components.vla_comparison_pending()
            page_run_id = "no-vla-run"
        else:
            left = components.vla_run_sidebar(vla_view)
            page_run_id = vla_view["case_id"]
            content = components.workbench_blocks(
                overview=(
                    components.vla_task_summary(vla_view)
                    + components.vla_workflow(vla_view)
                    + components.vla_loop_summary(vla_view)
                ),
                replay=components.vla_comparison(vla_view),
                details=components.vla_step_details(vla_view),
            )
    else:
        if math_data is not None and math_runs is not None:
            raise ValueError("provide math_data or math_runs, not both")
        math_paths = math_runs if math_runs is not None else ((math_data,) if math_data else ())
        math_views = [build_math_view(path) for path in math_paths]
        selected_task = parse_qs(query).get("task", [""])[0]
        math_view = next(
            (view for view in math_views if view["task_slug"] == selected_task),
            math_views[0] if math_views else None,
        )
        if math_view is None:
            left = components.empty_run_sidebar("MATH")
            content = components.math_evolution(None)
            page_run_id = "no-math-run"
        else:
            left = components.math_run_sidebar(math_views, math_view)
            page_run_id = math_view["run_id"]
            content = components.workbench_blocks(
                overview=(
                    components.math_task_summary(math_view)
                    + components.math_workflow(math_view)
                    + components.math_loop_summary(math_view)
                ),
                replay=components.math_replay(math_view),
                details=components.math_step_details(math_view),
            )
    domain_page = f'<main class=domain-page id="{page_name}">{content}</main>'
    right = components.unified_navigation(page_name, selection.run) + domain_page
    return components.page(f"{page_name.upper()} · {page_run_id} - {TITLE}", left, right)


class _Handler(BaseHTTPRequestHandler):
    """One page, read fresh each request -- a finished run cannot change under it."""

    def __init__(
        self,
        *args,
        runs_dir: Path,
        math_data: Path | None,
        math_runs: tuple[Path, ...] | None,
        vla_bundle: Path | None,
        **kwargs,
    ):
        self.runs_dir = runs_dir
        self.math_data = math_data
        self.math_runs = math_runs
        self.vla_bundle = vla_bundle
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server dispatches to
        parsed = urlparse(self.path)
        if parsed.path in UI_ASSETS:
            self._serve_ui_asset(parsed.path)
            return
        if parsed.path.startswith("/vla-media/"):
            self._serve_vla_media(parsed.path)
            return
        if parsed.path != "/":
            self.send_error(404)
            return
        body = render(
            self.runs_dir,
            parsed.query,
            math_data=self.math_data,
            math_runs=self.math_runs,
            vla_bundle=self.vla_bundle,
        ).encode()
        self._serve_bytes(body, "text/html; charset=utf-8")

    def _serve_ui_asset(self, request_path: str) -> None:
        filename, content_type = UI_ASSETS[request_path]
        body = (STATIC_ROOT / filename).read_bytes()
        self._serve_bytes(body, content_type)

    def _serve_bytes(self, body: bytes, content_type: str) -> None:
        body, content_encoding = _compress_http_body(body, self.headers.get("Accept-Encoding"))
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if content_encoding is not None:
            self.send_header("Content-Encoding", content_encoding)
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _serve_vla_media(self, request_path: str) -> None:
        if self.vla_bundle is None:
            self.send_error(404)
            return
        parts = request_path.split("/")
        if len(parts) != 5 or parts[1] != "vla-media" or parts[4] != "episode.mp4":
            self.send_error(404)
            return
        try:
            video = resolve_vla_video(self.vla_bundle, parts[2], parts[3])
        except (FileNotFoundError, KeyError, ValueError):
            self.send_error(404)
            return
        self._serve_video_range(video)

    def _serve_video_range(self, video: Path) -> None:
        size = video.stat().st_size
        selected = _parse_byte_range(self.headers.get("Range"), size)
        if selected is None:
            start, end, status = 0, size - 1, 200
        elif selected is False:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        else:
            start, end = selected
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        remaining = end - start + 1
        with video.open("rb") as stream:
            stream.seek(start)
            while remaining:
                chunk = stream.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, fmt: str, *args) -> None:
        pass


def serve(
    runs_dir: Path,
    port: int = 7860,
    host: str = "127.0.0.1",
    *,
    math_data: Path | None = None,
    math_runs: tuple[Path, ...] | None = None,
    vla_bundle: Path | None = None,
) -> None:
    """Serve the Workbench over the runs in ``runs_dir`` until interrupted.

    Loopback by default. The pages carry absolute paths to data and checkpoints
    on this machine, and a run directory is not something to publish by starting
    a viewer; a wider bind has to be asked for.
    """
    server = ThreadingHTTPServer(
        (host, port),
        partial(
            _Handler,
            runs_dir=runs_dir,
            math_data=math_data,
            math_runs=math_runs,
            vla_bundle=vla_bundle,
        ),
    )
    print(f"{TITLE}: http://{host}:{server.server_port}/  ({runs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _parse_byte_range(header: str | None, size: int) -> tuple[int, int] | bool | None:
    """Return an inclusive single byte range, False for an invalid request."""

    if header is None:
        return None
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or (not match.group(1) and not match.group(2)):
        return False
    if match.group(1):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else size - 1
    else:
        suffix = int(match.group(2))
        if suffix <= 0:
            return False
        start = max(0, size - suffix)
        end = size - 1
    if start >= size or start > end:
        return False
    return start, min(end, size - 1)


def _compress_http_body(body: bytes, accept_encoding: str | None) -> tuple[bytes, str | None]:
    """Compress large text responses when the browser advertises gzip support."""

    encodings = {
        choice.partition(";")[0].strip().lower() for choice in (accept_encoding or "").split(",")
    }
    if len(body) < 1_024 or "gzip" not in encodings:
        return body, None
    return gzip.compress(body, compresslevel=6, mtime=0), "gzip"
