"""Contract tests for the focused CGAL meeting presentation."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESENTATION = ROOT / "demo" / "cgal-remeshing"
RUN_DATA = ROOT / "demo" / "bundles" / "math" / "cgal-remeshing" / "run-data.js"


def _data() -> dict:
    source = RUN_DATA.read_text(encoding="utf-8")
    match = re.fullmatch(r"window\.ALPHAAPOLLO_MATH_RUN=(.*);\s*", source, re.DOTALL)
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
    assert "没有工具产物，本轮无效" in script
    assert "坏三角形少了" in script
    assert "坏三角形多了" in script
    assert "真正保留的网格不变" in script
    assert "lastMeasuredRound()" in script


def test_presentation_uses_the_published_real_workflow_trace() -> None:
    data = _data()
    rounds = data["rounds"]

    assert data["schema_version"] == 2
    assert data["run"]["run_id"] == "20260902T091149903363Z"
    assert data["run"]["model"] == "Codex CLI configured default"
    assert data["run"]["codex_cli"] == "codex-cli 0.149.0"
    assert data["run"]["agent_invocations"] == 8
    assert len(data["run"]["trajectory_refs"]) == 8
    assert len(rounds) == 8
    assert [round_["status"] for round_ in rounds] == [
        "regressed",
        "invalid",
        "invalid",
        "invalid",
        "regressed",
        "invalid",
        "regressed",
        "invalid",
    ]
    assert [
        round_["candidate_metrics"] and round_["candidate_metrics"]["bad_triangles"]
        for round_ in rounds
    ] == [2348, None, None, None, 2359, None, 2362, None]
    assert [round_["retained_metrics"]["bad_triangles"] for round_ in rounds] == [2310] * 8
    assert sum(round_["tool_receipt"] is not None for round_ in rounds) == 3
    assert data["baseline"]["bad_triangles"] == 2310
    assert data["retained_best"]["bad_triangles"] == 2310


def test_published_trace_does_not_leak_a_local_workspace_path() -> None:
    source = RUN_DATA.read_text(encoding="utf-8")

    assert "/data2/" not in source
    assert "/home/" not in source
