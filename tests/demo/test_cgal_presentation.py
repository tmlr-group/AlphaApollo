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

    assert "解一直在变化吗？" in page
    assert "工具如何辅助？" in page
    assert "如果没有 CGAL" in page
    assert "unified-nav" not in page
    assert page.count("<h2>") == 2


def test_presentation_uses_measured_evolution_and_truthful_retention() -> None:
    rounds = _data()["rounds"]

    assert [round_["candidate"] for round_ in rounds] == [2310, 2876, 2487, 2330, 2317, 2248]
    assert [round_["retained"] for round_ in rounds] == [2310, 2310, 2310, 2310, 2310, 2248]
    assert [round_["decision"] for round_ in rounds] == [
        "baseline",
        "rollback",
        "rollback",
        "rollback",
        "rollback",
        "accept",
    ]
    assert all(round_["surfaceError"] == rounds[0]["surfaceError"] for round_ in rounds)
    assert rounds[-1]["digest"] == "6e0d13fb4c8b"
