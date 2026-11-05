"""Contract tests for the focused CGAL meeting presentation."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRESENTATION = ROOT / "examples" / "basic" / "replay" / "cgal-remeshing"
RUN_DATA = (
    ROOT / "examples" / "basic" / "replay" / "bundles" / "math" / "cgal-remeshing" / "run-data.js"
)
EVOLUTION_GIF = PRESENTATION / "assets" / "solution-evolution.gif"


def _data() -> dict:
    source = RUN_DATA.read_text(encoding="utf-8")
    match = re.fullmatch(r"window\.ALPHAAPOLLO_MATH_RUN=(.*);\s*", source, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))


def test_presentation_explains_the_task_and_pipeline_concisely() -> None:
    page = (PRESENTATION / "index.html").read_text(encoding="utf-8")

    assert "保形网格优化" in page
    assert "最小角 &lt; 15° 的劣质三角形" in page
    assert "Stanford Armadillo" in page
    assert "外形误差不增加" in page
    assert "拓扑不变" in page
    assert "无自相交" in page
    assert "解与指标同步演进" in page
    assert "REAL MESH SNAPSHOTS" in page
    assert '<canvas id="mesh-preview">' in page
    assert "gpt-5.6-sol · high" in page
    assert "生成真实候选网格" in page
    assert "独立计算质量与约束" in page
    assert "只保留更优合法解" in page
    assert "没有 CGAL，策略只是一段文本" in page
    assert "unified-nav" not in page


def test_presentation_makes_selection_decisions_explicit() -> None:
    script = (PRESENTATION / "app.js").read_text(encoding="utf-8")

    assert "接受候选 · 改善" in script
    assert "拒绝候选 · 保留上一版" in script
    assert "未产生候选" in script
    assert "所有硬约束通过" in script
    assert "Verifier 检测到非法几何变化" in script
    assert "candidate_metrics?.bad_triangles" in script
    assert "drawMeshPane" in script
    assert "本轮实际变化" in script
    assert "rounds.slice(0, active + 1)" in script


def test_readme_embeds_a_compact_solution_evolution_gif() -> None:
    readme = (PRESENTATION / "README.md").read_text(encoding="utf-8")
    payload = EVOLUTION_GIF.read_bytes()

    assert "![Real CGAL solution evolution](assets/solution-evolution.gif)" in readme
    assert payload.startswith((b"GIF87a", b"GIF89a"))
    assert len(payload) < 1_000_000


def test_presentation_uses_the_published_real_workflow_trace() -> None:
    data = _data()
    rounds = data["rounds"]

    assert data["schema_version"] == 2
    assert data["run"]["run_id"] == "20260904T081542947810Z"
    assert data["run"]["model"] == "gpt-5.6-sol"
    assert data["run"]["reasoning_effort"] == "high"
    assert data["run"]["codex_cli"] == "codex-cli 0.153.2"
    assert data["run"]["agent_invocations"] == 8
    assert data["run"]["required_tool"] == "cgal_surface_remesh"
    assert data["run"]["required_tool_calls"] == 8
    assert len(data["run"]["trajectory_refs"]) == 8
    assert len(rounds) == 8
    assert [round_["status"] for round_ in rounds] == ["improved"] * 8
    assert [
        round_["candidate_metrics"] and round_["candidate_metrics"]["bad_triangles"]
        for round_ in rounds
    ] == [2292, 2232, 2229, 2218, 2211, 2209, 2208, 2203]
    assert [round_["retained_metrics"]["bad_triangles"] for round_ in rounds] == [
        2292,
        2232,
        2229,
        2218,
        2211,
        2209,
        2208,
        2203,
    ]
    assert sum(round_["tool_receipt"] is not None for round_ in rounds) == 8
    assert data["baseline"]["bad_triangles"] == 2310
    assert data["retained_best"]["bad_triangles"] == 2203
    previews = data["mesh_previews"]
    assert previews["source"] == "real binary PLY snapshots emitted by CGAL"
    assert [preview["iteration"] for preview in previews["rounds"]] == list(range(9))
    assert [preview["bad_triangles"] for preview in previews["rounds"]] == [
        2310,
        2292,
        2232,
        2229,
        2218,
        2211,
        2209,
        2208,
        2203,
    ]
    assert all(preview["surface"] for preview in previews["rounds"])
    assert all(preview["defects"] for preview in previews["rounds"])
    assert previews["rounds"][0]["changed"] == []
    assert all(preview["changed"] for preview in previews["rounds"][1:])
    assert [preview["snapshot_sha256"] for preview in previews["rounds"][1:]] == [
        round_["snapshot_sha256"] for round_ in rounds
    ]


def test_published_trace_does_not_leak_a_local_workspace_path() -> None:
    source = RUN_DATA.read_text(encoding="utf-8")

    assert "/data2/" not in source
    assert "/home/" not in source
