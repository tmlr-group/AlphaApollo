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


def test_presentation_explains_the_task_and_tool_in_beginner_language() -> None:
    page = (PRESENTATION / "index.html").read_text(encoding="utf-8")

    assert "把 3D 模型表面的坏三角形修好，但不让模型走样" in page
    assert "一个 3D 模型由 50,000 个小三角形拼成" in page
    assert "过细、过尖的三角形会让后续几何计算不稳定" in page
    assert "修改前 · 当前最好网格" in page
    assert "修改后 · 本轮新网格" in page
    assert "CGAL · 真正动手" in page
    assert "三角形总数" in page
    assert "洞和连接关系" in page
    assert "整体外形偏差" in page
    assert "棱角位置偏移" in page
    assert "如果没有 CGAL" in page
    assert "没有可测量的新结果" in page
    assert "unified-nav" not in page
    assert page.count("<h2>") == 2


def test_presentation_makes_accept_and_rollback_reason_explicit() -> None:
    script = (PRESENTATION / "app.js").read_text(encoding="utf-8")

    assert "本轮更好，保留新网格" in script
    assert "本轮变差，丢弃新网格" in script
    assert "坏三角形少了" in script
    assert "坏三角形多了" in script
    assert "真正保留的网格不变" in script
    assert "setRound(finalIndex)" in script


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
