"""What the demo Workbench is currently showing.

Session state only -- which run is open. No domain state lives here: the run
directory is the single source of truth, and the UI must stay able to lose all
of this without losing anything. So the state lives in the URL, which means a
link to a round of a run is a link anyone can send, and a reload shows the same
page rather than resetting to the newest run.

The selection is resolved by membership in the discovered run list, never by
joining the query onto a path. A read-only viewer that serves whatever directory
the query names would read outside ``runs_dir`` the moment someone appends
``?run=../..``; matching against runs already found leaves no path arithmetic to
get wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote


@dataclass(frozen=True)
class Selection:
    """The run the page is showing, or None when there are no runs at all."""

    run: Path | None

    @classmethod
    def read(cls, query: str, runs: list[Path]) -> Selection:
        """Resolve ``?run=`` against the runs found, defaulting to the newest."""
        asked = parse_qs(query).get("run", [""])[0]
        by_name = {str(run): run for run in runs}
        return cls(by_name.get(asked) or (runs[0] if runs else None))


def href(run: Path, page: str = "bio") -> str:
    return f"/?view={quote(page)}&run={quote(str(run))}"


def page_href(page: str) -> str:
    """A domain-owned page that does not inherit another domain's run selection."""

    return f"/?view={quote(page)}"


def vla_href(case_id: str) -> str:
    return f"{page_href('vla')}&case={quote(case_id)}"


def math_href(task_slug: str) -> str:
    """Select one of the Math domain's registered task replays."""

    return f"{page_href('math')}&task={quote(task_slug)}"
