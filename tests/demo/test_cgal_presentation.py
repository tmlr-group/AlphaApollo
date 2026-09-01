"""Contract tests for the focused CGAL meeting presentation."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESENTATION = ROOT / "demo" / "cgal-remeshing"


def _data() -> dict:
    source = (PRESENTATION / "data.js").read_text(encoding="utf-8")
    match = re.fullmatch(r"window\.CGAL_EVOLUTION = (.*);\s*", source, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))


def test_presentation_answers_only_the_two_meeting_questions() -> None:
    page = (PRESENTATION / "index.html").read_text(encoding="utf-8")

    assert "每轮解发生了什么？" in page
    assert "CGAL 到底做了什么？" in page
    assert "减少薄、尖、扭曲的三角形" in page
    assert "poor triangles ↓" in page
    assert "50k faces" in page
    assert "topology" in page
    assert "surface error" in page
    assert "feature drift" in page
    assert "candidate.ply" in page
    assert "如果没有 CGAL" in page
    assert "unified-nav" not in page
    assert page.count("<h2>") == 2


def test_presentation_uses_a_long_honestly_labelled_demo_trace() -> None:
    data = _data()
    rounds = data["rounds"]

    assert data["traceType"] == "illustrative"
    assert len(rounds) == 11
    assert [round_["candidate"] for round_ in rounds] == [
        2310,
        2876,
        2698,
        2487,
        2415,
        2330,
        2317,
        2289,
        2362,
        2268,
        2248,
    ]
    assert [round_["retained"] for round_ in rounds] == [
        2310,
        2310,
        2310,
        2310,
        2310,
        2310,
        2310,
        2289,
        2289,
        2268,
        2248,
    ]
    assert {round_["provenance"] for round_ in rounds} == {"measured", "illustrative"}
    assert all(round_["surfaceError"] == rounds[0]["surfaceError"] for round_ in rounds)
    assert rounds[-1]["digest"] == "6e0d13fb4c8b"
