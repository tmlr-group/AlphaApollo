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

    assert "Shape-Preserving Mesh Optimization" in page
    assert "poor triangles with minimum angle &lt; 15°" in page
    assert "Stanford Armadillo" in page
    assert "Surface error does not increase" in page
    assert "Topology unchanged" in page
    assert "No self-intersections" in page
    assert "Solution and metric evolve together" in page
    assert "REAL MESH SNAPSHOTS" in page
    assert '<canvas id="mesh-preview">' in page
    assert "gpt-5.6-sol · high" in page
    assert "Generates a real candidate mesh" in page
    assert "Independently measures quality and constraints" in page
    assert "Keeps only better valid solutions" in page
    assert "Without CGAL, a strategy is only text" in page
    assert '<html lang="en">' in page
    assert "unified-nav" not in page


def test_presentation_makes_selection_decisions_explicit() -> None:
    script = (PRESENTATION / "app.js").read_text(encoding="utf-8")

    assert "Candidate accepted · improved by" in script
    assert "Candidate rejected · previous solution kept" in script
    assert "No candidate produced" in script
    assert "all hard constraints pass" in script
    assert "Verifier detected an invalid geometry change" in script
    assert "candidate_metrics?.bad_triangles" in script
    assert "drawMeshPane" in script
    assert "vertices changed this round" in script
    assert "rounds.slice(0, active + 1)" in script


def test_readme_embeds_a_compact_solution_evolution_gif() -> None:
    readme = (PRESENTATION / "README.md").read_text(encoding="utf-8")
    payload = EVOLUTION_GIF.read_bytes()

    assert "![Real CGAL solution evolution](assets/solution-evolution.gif)" in readme
    assert "--directory examples/basic/replay" in readme
    assert f"`{_data()['run']['run_id']}`" in readme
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
