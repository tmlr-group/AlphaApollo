"""Bind Apollo's read-only domain projections to the installed Core replay UI.

The VLA domain is optional: when no VLA bundle with a ``manifest.json`` is
attached, its navigation entry is hidden and ``?view=vla`` falls back to the
default page, so a checkout without the VLA fixture still opens cleanly.
"""

import re
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse

from alphacore_gui.replay import ReplaySource
from alphacore_gui.replay import app as _ui

from examples.basic.replay.adapters.bio import build_view, find_baseline_runs, find_runs
from examples.basic.replay.adapters.math_view import build_math_view
from examples.basic.replay.adapters.vla_view import build_vla_view, resolve_vla_video

_VLA_NAV_LINK = re.compile(r'<a class="[^"]*" href="/\?view=vla">\d+ VLA</a>')


def source() -> ReplaySource:
    return ReplaySource(
        find_runs=find_runs,
        find_baseline_runs=find_baseline_runs,
        build_view=build_view,
        build_math_view=build_math_view,
        build_vla_view=build_vla_view,
        resolve_vla_video=resolve_vla_video,
    )


def available_vla_bundle(vla_bundle) -> Path | None:
    """The VLA bundle when it has a manifest, else None (the domain is hidden)."""

    if vla_bundle is None or not (Path(vla_bundle) / "manifest.json").is_file():
        return None
    return Path(vla_bundle)


def render(runs_dir, query="", *, math_data=None, math_runs=None, vla_bundle=None):
    vla_bundle = available_vla_bundle(vla_bundle)
    if vla_bundle is None:
        query = urlencode([(k, v) for k, v in parse_qsl(query) if (k, v) != ("view", "vla")])
    page = _ui.render(
        runs_dir,
        query,
        source=source(),
        math_data=math_data,
        math_runs=math_runs,
        vla_bundle=vla_bundle,
    )
    return page if vla_bundle is not None else _VLA_NAV_LINK.sub("", page)


def serve(
    runs_dir, port=7860, host="127.0.0.1", *, math_data=None, math_runs=None, vla_bundle=None
):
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
    print(f"{_ui.TITLE}: http://{host}:{server.server_port}/  ({runs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


class _Handler(_ui._Handler):
    """Core's HTTP handler, rendering pages through the VLA-optional wrapper."""

    def __init__(self, *args, vla_bundle=None, **kwargs):
        super().__init__(
            *args, source=source(), vla_bundle=available_vla_bundle(vla_bundle), **kwargs
        )

    def do_GET(self) -> None:  # noqa: N802 - the name http.server dispatches to
        parsed = urlparse(self.path)
        if parsed.path != "/":
            super().do_GET()
            return
        body = render(
            self.runs_dir,
            parsed.query,
            math_data=self.math_data,
            math_runs=self.math_runs,
            vla_bundle=self.vla_bundle,
        ).encode()
        self._serve_bytes(body, "text/html; charset=utf-8")
