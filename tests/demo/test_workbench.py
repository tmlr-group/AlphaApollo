"""Integration coverage for the self-contained demo package."""

from __future__ import annotations

from pathlib import Path

from demo.adapters.math_view import build_math_view
from demo.adapters.vla_view import build_vla_view, resolve_vla_video
from demo.serve import bundled_math_runs
from demo.ui.app import render

ROOT = Path(__file__).resolve().parents[2]
BUNDLES = ROOT / "demo" / "bundles"
BIO = BUNDLES / "bio"
VLA = BUNDLES / "vla" / "exp002"
MATH = BUNDLES / "math" / "steiner-scale" / "run-data.js"
MATH_RUNS = bundled_math_runs()


def test_bundled_domains_render_the_shared_three_block_interface() -> None:
    for domain in ("bio", "vla", "math"):
        page = render(BIO, f"view={domain}", math_data=MATH, vla_bundle=VLA)

        assert page.count("data-workbench-block=") == 3
        assert "Task, workflow, and loop summary" in page
        assert "Media and LLM trajectory" in page
        assert "Proposals and statistics" in page
        assert f"data-run-domain={domain}" in page
        assert sum(f"data-run-domain={other}" in page for other in ("bio", "vla", "math")) == 1


def test_vla_sidebar_and_media_are_owned_by_the_vla_bundle() -> None:
    view = build_vla_view(VLA, "C2")

    assert view["case_id"] == "C2"
    assert len(view["cases"]) == 4
    assert resolve_vla_video(VLA, "C2", "agentic").is_file()
    assert resolve_vla_video(VLA, "C2", "direct").is_file()

    page = render(BIO, "view=vla&case=C2", math_data=MATH, vla_bundle=VLA)
    sidebar = page.split("</aside>", 1)[0]
    assert "Recorded cases · 4" in page
    assert "case=C2" in page
    assert "apollo-bio-gene-demo" not in sidebar


def test_bio_replay_matches_the_shared_live_console_contract() -> None:
    page = render(BIO, "view=bio", math_data=MATH, vla_bundle=VLA)

    assert "data-bio-replay" in page
    assert "data-bio-curve" in page
    assert "data-bio-slider" in page
    assert "LIVE VIRTUAL CELL RESPONSE" in page
    assert "LLM OUTPUT TRAJECTORY" in page
    assert "Recall @ FDR" in page
    assert "STATE TOOL CALL" in page


def test_bundle_excludes_private_and_machine_specific_artifacts() -> None:
    files = [path for path in BUNDLES.rglob("*") if path.is_file()]

    assert not any(path.suffix == ".h5ad" for path in files)
    for path in files:
        if path.suffix in {".mp4"}:
            continue
        text = path.read_text(errors="ignore")
        assert "/home/" not in text
        assert "/data0/" not in text
        assert "BEGIN PRIVATE KEY" not in text


def test_math_registry_exposes_all_four_task_owned_replays() -> None:
    views = [build_math_view(path) for path in MATH_RUNS]

    assert [view["task_slug"] for view in views] == [
        "steiner-scale",
        "warehouse-mapf",
        "non-obtuse-mesh",
        "jobshop",
    ]
    assert [view["task_type"] for view in views] == ["steiner", "mapf", "mesh", "jobshop"]
    assert [len(view["steps"]) for view in views] == [10, 10, 12, 10]
    assert all(view["replay_cases"] for view in views)


def test_each_math_task_uses_the_shared_workbench_and_its_own_replay() -> None:
    expected = {
        "steiner-scale": ("steiner", "Connect every point with less wire"),
        "warehouse-mapf": ("mapf", "Move every robot without crashing"),
        "non-obtuse-mesh": ("mesh", "Repair the mesh with fewer points"),
        "jobshop": ("jobshop", "Finish every job sooner"),
    }

    for slug, (task_type, title) in expected.items():
        page = render(
            BIO,
            f"view=math&task={slug}",
            math_runs=MATH_RUNS,
            vla_bundle=VLA,
        )

        assert page.count("data-workbench-block=") == 3
        assert "Recorded optimization tasks · 4" in page
        assert f"data-math-task={task_type}" in page
        assert title in page
        assert f"task={slug}" in page
