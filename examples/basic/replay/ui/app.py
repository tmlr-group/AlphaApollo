"""Bind Apollo's read-only domain projections to the installed Core replay UI."""

from alphacore_gui.replay import ReplaySource
from alphacore_gui.replay import app as _ui

from examples.basic.replay.adapters.bio import build_view, find_baseline_runs, find_runs
from examples.basic.replay.adapters.math_view import build_math_view
from examples.basic.replay.adapters.vla_view import build_vla_view, resolve_vla_video


def source() -> ReplaySource:
    return ReplaySource(
        find_runs=find_runs,
        find_baseline_runs=find_baseline_runs,
        build_view=build_view,
        build_math_view=build_math_view,
        build_vla_view=build_vla_view,
        resolve_vla_video=resolve_vla_video,
    )


def render(runs_dir, query="", *, math_data=None, math_runs=None, vla_bundle=None):
    return _ui.render(
        runs_dir,
        query,
        source=source(),
        math_data=math_data,
        math_runs=math_runs,
        vla_bundle=vla_bundle,
    )


def serve(
    runs_dir, port=7860, host="127.0.0.1", *, math_data=None, math_runs=None, vla_bundle=None
):
    return _ui.serve(
        runs_dir,
        port,
        host,
        source=source(),
        math_data=math_data,
        math_runs=math_runs,
        vla_bundle=vla_bundle,
    )


class _Handler(_ui._Handler):
    """Preserve the historical example callback for its HTTP contract fixtures."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, source=source(), **kwargs)
