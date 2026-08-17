"""Assemble and serve the Workbench.

Left is the task and the run list, right is execution and evidence (design.md
7.1, 7.2).

**Not Gradio, and why.** design.md 7 froze Gradio ``Blocks``. This serves the
same two columns from ``http.server`` instead, for two reasons. The Workbench
reads finished runs, so there is no callback, no streaming and no server-side
session to hold -- the page is a function of one directory, and a framework
would be carrying a websocket runtime for a static read. And gradio is not in
this environment: installing it would resolve fastapi, pydantic and
huggingface-hub in a checkout that also has vllm, verl and sglang pinned, which
is a real risk to take for layout alone. Everything that would be worth keeping
in a Gradio port lives in ``run_view.build_view``, which imports nothing from
here; the port would be re-binding those fields to widgets.

Live orchestration -- design.md 7.1's ``Run / Stop / Finalize`` and the
``--mode live`` CLI -- is not here either. Those controls drive the v2 workflow;
what exists today is ``scripts/run_bio_loop.py``, and a button that shells out to
it would be a second, untested way to start a run.
"""

from __future__ import annotations

from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from alphaapollo.workflows.bio.ui import components
from alphaapollo.workflows.bio.ui.run_view import build_view, find_runs
from alphaapollo.workflows.bio.ui.state import Selection

TITLE = "Apollo-Bio Workbench"


def _header(view: dict) -> str:
    tally = view["tally"]
    counts = [f"{tally['spent']} spent", f"{tally['scored']} scored"]
    if tally["free"]:
        counts.append(f"{tally['free']} free")
    pills = " ".join(
        f'<span class="pill plain">{components.esc(text)}</span>'
        for text in (view["task"], view["mode"], f"vc={view['vc']}", view["proposer"], *counts)
    )
    is_demo = view.get("kind") == "state_gene_discovery_demo"
    kicker = "SELF-EVOLVING SCIENCE RUN" if is_demo else "PERTURBATION RUN"
    title = "Gene discovery · live evidence trail" if is_demo else view["run_id"]
    return (
        f"<div class=hero-kicker><span class=live-dot></span>{kicker}</div>"
        f"<h1 class=hero-title>{components.esc(title)}</h1>"
        f'<p class="sub hero-sub">{components.esc(view["system"])}</p>'
        f'<div class=pills style="margin-top:18px">{pills}</div>'
    )


def _empty(runs_dir: Path) -> str:
    return (
        f"<h1>{TITLE}</h1>"
        f"<p class=sub>Nothing to show: no <code>summary.json</code> or "
        f"<code>demo_run.json</code> under "
        f"<code>{components.esc(runs_dir)}</code>.</p>"
        "<p class=sub>Runs land there from <code>scripts/run_bio_loop.py --out</code>.</p>"
    )


def render(runs_dir: Path, query: str = "") -> str:
    """The whole page for one request. Pure, so a test can read it without a socket."""
    runs = find_runs(runs_dir)
    selection = Selection.read(query, runs)
    if selection.run is None:
        return components.page(TITLE, f"<div class=panel>{_empty(runs_dir)}</div>", "")

    view = build_view(selection.run)
    left = "".join(
        f"<div class=panel>{block}</div>"
        for block in (
            f"<h1>{TITLE}</h1><p class=sub>{components.esc(runs_dir)}</p>",
            components.run_list(runs, selection.run),
            (
                components.demo_task_panel(view)
                if view.get("kind") == "state_gene_discovery_demo"
                else components.task_panel(view)
            ),
        )
    )
    right = "".join(
        f"<div class=panel>{block}</div>"
        for block in (
            _header(view),
            (
                components.demo_overview(view)
                if view.get("kind") == "state_gene_discovery_demo"
                else components.overview(view)
            ),
            (
                components.demo_stream(view)
                if view.get("kind") == "state_gene_discovery_demo"
                else components.stream(view)
            ),
            (
                components.demo_provenance(view)
                if view.get("kind") == "state_gene_discovery_demo"
                else components.provenance(view)
            ),
        )
        if block
    )
    return components.page(f"{view['run_id']} - {TITLE}", left, right)


class _Handler(BaseHTTPRequestHandler):
    """One page, read fresh each request -- a finished run cannot change under it."""

    def __init__(self, *args, runs_dir: Path, **kwargs):
        self.runs_dir = runs_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server dispatches to
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self.send_error(404)
            return
        body = render(self.runs_dir, parsed.query).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        pass


def serve(runs_dir: Path, port: int = 7860, host: str = "127.0.0.1") -> None:
    """Serve the Workbench over the runs in ``runs_dir`` until interrupted.

    Loopback by default. The pages carry absolute paths to data and checkpoints
    on this machine, and a run directory is not something to publish by starting
    a viewer; a wider bind has to be asked for.
    """
    server = ThreadingHTTPServer((host, port), partial(_Handler, runs_dir=runs_dir))
    print(f"{TITLE}: http://{host}:{server.server_port}/  ({runs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
