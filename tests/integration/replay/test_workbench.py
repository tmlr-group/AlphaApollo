"""Integration coverage for the self-contained demo package."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Thread

import pytest

from examples.basic.replay.adapters.math_view import build_math_view
from examples.basic.replay.adapters.vla_view import build_vla_view, resolve_vla_video
from examples.basic.replay.serve import bundled_math_runs, bundled_vla_bundle
from examples.basic.replay.ui import app as demo_app
from examples.basic.replay.ui.app import render

ROOT = Path(__file__).resolve().parents[3]
BUNDLES = ROOT / "examples" / "basic" / "replay" / "bundles"
BIO = BUNDLES / "bio"
BIO_GENE_RUN = BIO / "apollo-bio-gene-demo-gpt56-issue252-aligned"
BIO_DRUG_RUN = BIO / "apollo-bio-drug-state-gpu4-20260822"
BIO_DRUG_EVOLUTION_RUN = BIO / "apollo-bio-drug-gpt56-high-15r-20260822"
VLA = BUNDLES / "vla" / "exp002"
MATH = BUNDLES / "math" / "steiner-scale" / "run-data.js"
MATH_RUNS = bundled_math_runs()
# The VLA fixture is optional; distributions may omit bundles/vla entirely.
HAS_VLA = (VLA / "manifest.json").is_file()
requires_vla = pytest.mark.skipif(not HAS_VLA, reason="optional VLA bundle is not present")


def _navigation(page: str) -> str:
    return page.split("<nav class=unified-nav", 1)[1].split("</nav>", 1)[0]


def test_bundled_domains_render_the_shared_three_block_interface() -> None:
    for domain in ("bio", "math", *(("vla",) if HAS_VLA else ())):
        page = render(BIO, f"view={domain}", math_data=MATH, vla_bundle=VLA)

        assert page.count("data-workbench-block=") == 3
        assert "Task, workflow, and loop summary" in page
        assert "Media and LLM trajectory" in page
        assert "Proposals and statistics" in page
        assert f"data-run-domain={domain}" in page
        assert sum(f"data-run-domain={other}" in page for other in ("bio", "vla", "math")) == 1


@requires_vla
def test_navigation_and_domain_indices_follow_math_bio_vla_order() -> None:
    expected = {"math": "01 · MATH", "bio": "02 · BIO", "vla": "03 · VLA"}
    for domain, domain_index in expected.items():
        page = render(BIO, f"view={domain}", math_data=MATH, vla_bundle=VLA)
        navigation = _navigation(page)

        assert navigation.index("01 MATH") < navigation.index("02 BIO")
        assert navigation.index("02 BIO") < navigation.index("03 VLA")
        assert domain_index in page


def test_workbench_hides_vla_when_its_bundle_is_absent(tmp_path: Path) -> None:
    missing = tmp_path / "vla" / "exp002"
    for query in ("view=bio", "view=math", "view=vla", "view=vla&case=C2", ""):
        page = render(BIO, query, math_runs=MATH_RUNS, vla_bundle=missing)
        navigation = _navigation(page)

        assert page.count("data-workbench-block=") == 3
        assert navigation.index("01 MATH") < navigation.index("02 BIO")
        assert "VLA" not in navigation
        assert "view=vla" not in navigation
        assert "data-run-domain=vla" not in page
    assert "01 · MATH" in render(BIO, "view=math", math_runs=MATH_RUNS, vla_bundle=None)
    vla_fallback = render(BIO, "view=vla", math_runs=MATH_RUNS, vla_bundle=missing)
    assert "data-run-domain=bio" in vla_fallback
    assert "02 · BIO" in vla_fallback


def test_bundle_registry_skips_a_missing_vla_root(tmp_path: Path) -> None:
    index = tmp_path / "index.json"
    shutil.copy(BUNDLES / "index.json", index)

    assert bundled_vla_bundle(index) is None
    assert bundled_vla_bundle(BUNDLES / "index.json") == (VLA.resolve() if HAS_VLA else None)
    registry = json.loads(index.read_text(encoding="utf-8"))
    del registry["domains"]["vla"]
    index.write_text(json.dumps(registry), encoding="utf-8")
    assert bundled_vla_bundle(index) is None


def test_http_server_serves_without_a_vla_bundle(tmp_path: Path) -> None:
    handler = partial(
        demo_app._Handler,
        runs_dir=BIO,
        math_data=None,
        math_runs=MATH_RUNS,
        vla_bundle=tmp_path / "missing",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    responses = {}
    try:
        for path in ("/?view=vla", "/vla-media/C2/agentic/episode.mp4"):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                responses[path] = (response.status, response.read().decode(errors="ignore"))
            finally:
                connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    status, page = responses["/?view=vla"]
    assert status == 200
    assert "VLA" not in _navigation(page)
    assert "data-run-domain=bio" in page
    assert responses["/vla-media/C2/agentic/episode.mp4"][0] == 404


@requires_vla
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
    page = render(
        BIO,
        f"view=bio&run={BIO_GENE_RUN}",
        math_data=MATH,
        vla_bundle=VLA,
    )

    assert "data-bio-replay" in page
    assert "data-bio-curve" in page
    assert "data-bio-slider" in page
    assert "EVOLUTION SCRUBBER" in page
    assert "LIVE VIRTUAL CELL RESPONSE" in page
    assert "01 · PERTURB" in page
    assert "LABEL-EFFICIENT GENE RANKING" in page
    assert "Candidate gene + basal K562 cell state" in page
    assert "LLM RE-RANK" in page
    assert "APPLICATION VALUE" in page
    assert "data-bio-locus-effect" in page
    assert "data-bio-locus-exons" in page
    assert "data-bio-field=locusCoordinate" in page
    assert "data-bio-response-matrix" in page
    assert "data-bio-field=cellActivity" in page
    assert "RAW VC RESPONSE MATRIX" in page
    assert "data-bio-pathway-response" in page
    assert "Animated pathway activity" in page
    assert "LLM OUTPUT TRAJECTORY" in page
    assert "Recall @ FDR" in page
    assert "STATE TOOL CALL" in page

    script = (files("alphacore_gui.replay") / "static" / "bio_replay.js").read_text()
    assert "ensureLocusExonSlots" in script
    assert "locusExons.innerHTML" not in script
    assert "void stage.offsetWidth" in script
    overview = page.split("data-workbench-block=01", 1)[1].split("data-workbench-block=02", 1)[0]
    replay = page.split("data-workbench-block=02", 1)[1].split("data-workbench-block=03", 1)[0]
    assert "LABEL-EFFICIENT GENE RANKING" in overview
    assert "LABEL-EFFICIENT GENE RANKING" not in replay


def test_bundled_gene_run_beats_its_matched_vc_baseline() -> None:
    page = render(BIO, f"view=bio&run={BIO_GENE_RUN}", math_data=MATH, vla_bundle=VLA)

    assert "15× EVOLUTION LOOP" in page
    assert "MATCHED CONTROL" in page
    assert "VC-Ridge · vc-ridge-b1f94b18f109" in page
    assert "1.000" in page
    assert "0.667" in page
    assert "+0.333" in page


def test_gene_and_drug_runs_share_one_bio_interface() -> None:
    pages = [
        render(BIO, f"view=bio&run={run}", math_data=MATH, vla_bundle=VLA)
        for run in (BIO_GENE_RUN, BIO_DRUG_EVOLUTION_RUN)
    ]

    for page in pages:
        assert page.count("data-workbench-block=") == 3
        assert "Task, workflow, and loop summary" in page
        assert "Media and LLM trajectory" in page
        assert "Proposals and statistics" in page
        assert "data-bio-replay-shell" in page
        assert "LIVE VIRTUAL CELL RESPONSE" in page
        assert "bio-live-grid" in page
        assert "bio-replay-media" in page
        assert "bio-live-stats" in page
        assert "vc-only baseline" in page.lower()
        assert "LLM OUTPUT TRAJECTORY" in page

    gene, drug = pages
    assert "CURRENT TOP-RANKED GENE" in gene
    assert "RDKIT 2D STRUCTURE" in drug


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


def test_bio_compares_accepted_head_with_strictly_matched_vc_baseline(
    tmp_path: Path,
) -> None:
    agent_dir = tmp_path / "agent"
    baseline_dir = tmp_path / "baseline"
    agent_dir.mkdir()
    baseline_dir.mkdir()
    agent = json.loads((BIO_GENE_RUN / "demo_run.json").read_text())
    agent["rounds"][-1]["metrics"] = {"recall_at_budget": 0.123, "recall_at_fdr": 0.123}
    (agent_dir / "demo_run.json").write_text(json.dumps(agent))
    baseline = {
        "schema_version": 1,
        "kind": "state_gene_discovery_vc_baseline",
        "run_id": "vc-ridge-fixture",
        "task": {
            "dataset": agent["task"]["dataset"],
            "phenotype": agent["task"]["phenotype"],
            "split": agent["task"]["split"],
            "candidate_count": agent["task"]["candidate_count"],
        },
        "method": {"name": "VC-Ridge", "revision": "fixture-v1"},
        "provenance": {
            "state_checkpoint_sha256": agent["provenance"]["state_checkpoint_sha256"],
            "perturbhd_revision": agent["provenance"]["perturbhd_revision"],
        },
        "metrics": {"recall_at_budget": 0.1, "recall_at_fdr": 0.2},
    }
    (baseline_dir / "vc_baseline_run.json").write_text(json.dumps(baseline))

    page = render(tmp_path, "view=bio")
    comparison = page.split("data-section=baseline", 1)[1].split("</section>", 1)[0]

    assert "AlphaApollo vs VC-only baseline" in page
    assert "ALPHAAPOLLO ACCEPTED HEAD" in page
    assert "data-bio-field=baselineDelta" in page
    assert '"baseline_recall_at_budget":0.1' in page
    assert "MATCHED CONTROL" in page
    assert "VC-Ridge · vc-ridge-fixture" in page
    assert "+0.900" in page
    assert "+0.467" in page
    assert "1.000" in comparison
    assert "0.123" not in comparison


def test_bio_does_not_compare_a_baseline_from_another_checkpoint(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    baseline_dir = tmp_path / "baseline"
    agent_dir.mkdir()
    baseline_dir.mkdir()
    agent = json.loads((BIO_GENE_RUN / "demo_run.json").read_text())
    (agent_dir / "demo_run.json").write_text(json.dumps(agent))
    (baseline_dir / "vc_baseline_run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "state_gene_discovery_vc_baseline",
                "run_id": "wrong-checkpoint",
                "task": {
                    "dataset": agent["task"]["dataset"],
                    "phenotype": agent["task"]["phenotype"],
                    "split": agent["task"]["split"],
                    "candidate_count": agent["task"]["candidate_count"],
                },
                "method": {"name": "VC-Ridge", "revision": "fixture-v1"},
                "provenance": {
                    "state_checkpoint_sha256": "different",
                    "perturbhd_revision": agent["provenance"]["perturbhd_revision"],
                },
                "metrics": {"recall_at_budget": 0.1, "recall_at_fdr": 0.2},
            }
        )
    )

    page = render(tmp_path, "view=bio")

    assert "BASELINE NOT ATTACHED" in page
    assert "wrong-checkpoint" not in page


def test_real_gpu4_drug_bundle_renders_response_and_receipts() -> None:
    page = render(BIO, f"view=bio&run={BIO_DRUG_RUN}", math_data=MATH, vla_bundle=VLA)

    assert "data-bio-drug-replay" in page
    assert "01 · PERTURB" in page
    assert "02 · VIRTUAL CELL" in page
    assert "03 · RESPONSE QUALITY" in page
    assert "LIVE VIRTUAL CELL RESPONSE" in page
    assert "CONDITION SCRUBBER" in page
    assert "VC FEATURE-RESPONSE PROFILE" in page
    assert "data-drug-profile-line" in page
    assert "data-drug-profile-point" in page
    assert "data-drug-matrix" not in page
    assert "VC-ONLY BASELINE" in page
    assert "LLM OUTPUT TRAJECTORY" in page
    assert "NVIDIA A800-SXM4-80GB" in page
    assert "REAL TAHOE TASK" in page
    assert "Bortezomib" in page
    assert "STATE-SIGNAL BASELINE" in page
    assert "0.273" in page
    assert "3/11 failures recovered" in page
    assert "top 5% · 37 conditions" in page
    assert "Which predictions should we verify first?" in page
    assert "NOT DRUG HIT DISCOVERY" in page
    assert "TARGET ALPHAAPOLLO LOOP" in page
    assert "CURRENT GPU4 ACCEPTANCE PATH" in page
    assert "No optimized ranking or measured lift is available" in page
    assert "Why AlphaApollo can improve over the VC-only baseline" in page
    assert "Rank once by STATE effect RMS" in page
    assert "Combine evidence, score, retain, and revise" in page
    assert "OBJECTIVE-ALIGNED" in page
    assert "MULTI-EVIDENCE" in page
    assert "ADAPTIVE & AUDITABLE" in page
    assert "superiority becomes factual" in page
    assert "MEASURED LIFT PENDING" in page
    assert "STATE VERIFIED" not in page
    assert "GPU-934b" not in page
    assert "/data2/" not in (BIO_DRUG_RUN / "demo_run.json").read_text()


def test_real_drug_evolution_renders_strict_lift_and_rdkit_structure() -> None:
    page = render(
        BIO,
        f"view=bio&run={BIO_DRUG_EVOLUTION_RUN}",
        math_data=MATH,
        vla_bundle=VLA,
    )

    assert "RDKIT 2D STRUCTURE · CANONICAL SMILES" in page
    assert "data-drug-field=formula" in page
    assert "GPT-5.6 SOL · HIGH · 15 ROUNDS" in page
    assert "MEASURED LIFT" in page
    assert "Δ +0.273" in page
    assert "6/11 failures recovered" in page
    assert "best 0.545" in page
    assert "drug-proposal-line" in page
    assert "drug-head-line" in page
    assert "--score:" not in page
    assert "NOT RUN" not in page
    assert "<img class=drug-molecule" in page
    script = (files("alphacore_gui.replay") / "static" / "bio_drug_replay.js").read_text()
    assert ".innerHTML" not in script
    assert "data:image/svg+xml" in script


def test_drug_adapter_rejects_evolution_without_strict_lift(tmp_path: Path) -> None:
    from examples.basic.replay.adapters.bio_drug import build_drug_view

    payload = json.loads((BIO_DRUG_EVOLUTION_RUN / "demo_run.json").read_text())
    payload["evolution"]["recall_at_5pct"] = payload["baseline"]["recall_at_5pct"]
    (tmp_path / "demo_run.json").write_text(json.dumps(payload))

    import pytest

    with pytest.raises(ValueError, match="strict lift"):
        build_drug_view(tmp_path)


def test_drug_adapter_rejects_baseline_that_disagrees_with_seed(tmp_path: Path) -> None:
    from examples.basic.replay.adapters.bio_drug import build_drug_view

    payload = json.loads((BIO_DRUG_EVOLUTION_RUN / "demo_run.json").read_text())
    payload["baseline"].update(hits_at_budget=0, recall_at_5pct=0.0)
    payload["evolution"].update(
        baseline_recall_at_5pct=0.0,
        delta=payload["evolution"]["recall_at_5pct"],
    )
    (tmp_path / "demo_run.json").write_text(json.dumps(payload))

    import pytest

    with pytest.raises(ValueError, match="strict lift"):
        build_drug_view(tmp_path)


def test_drug_adapter_rejects_active_svg_markup(tmp_path: Path) -> None:
    from examples.basic.replay.adapters.bio_drug import build_drug_view

    payload = json.loads((BIO_DRUG_EVOLUTION_RUN / "demo_run.json").read_text())
    payload["candidates"][0]["chemistry"]["structure_svg"] = (
        "<?xml version='1.0'?><svg onload='alert(1)'></svg>"
    )
    (tmp_path / "demo_run.json").write_text(json.dumps(payload))

    import pytest

    with pytest.raises(ValueError, match="unsafe RDKit SVG"):
        build_drug_view(tmp_path)


def test_drug_adapter_rejects_a_malformed_response_matrix(tmp_path: Path) -> None:
    from examples.basic.replay.adapters.bio_drug import build_drug_view

    payload = json.loads((BIO_DRUG_RUN / "demo_run.json").read_text())
    payload["candidates"][0]["gpu_forward"]["response_matrix"]["values"] = [[0.0]]
    (tmp_path / "demo_run.json").write_text(json.dumps(payload))

    import pytest

    with pytest.raises(ValueError, match="8 rows"):
        build_drug_view(tmp_path)


def test_math_registry_exposes_all_eight_task_owned_replays() -> None:
    views = [build_math_view(path) for path in MATH_RUNS]

    assert [view["task_slug"] for view in views] == [
        "steiner-scale",
        "warehouse-mapf",
        "non-obtuse-mesh",
        "jobshop",
        "cgal-remeshing",
        "matlab-topology",
        "sage-spectral",
        "knot-simplification",
    ]
    assert [view["task_type"] for view in views] == [
        "steiner",
        "mapf",
        "mesh",
        "jobshop",
        "cgal",
        "topology",
        "spectral",
        "knot",
    ]
    assert [len(view["steps"]) for view in views] == [10, 10, 12, 10, 8, 8, 8, 6]
    assert all(view["replay_cases"] for view in views)


def test_knot_replay_projects_trusted_gauss_evidence_into_the_math_contract(
    tmp_path: Path,
) -> None:
    state = {
        "pd": [[1, 2, 2, 1]],
        "zero_crossing_components": 0,
        "crossing_count": 1,
        "component_count": 1,
        "digest": "fixture",
    }
    solution = {
        "state": state,
        "crossing_count": 1,
        "component_count": 1,
        "oriented_gauss": ["+<1", "->1"],
        "pd_ambiguous": False,
        "moves": [{"operation": "R1_REMOVE", "crossing_index": 0}],
        "trace": [],
        "peak_crossing_count": 1,
        "regina_version": "7.4",
    }
    payload = {
        "schema_version": 1,
        "source": "test",
        "suite": {
            "task_id": "regina-monster-knot-simplification",
            "objective": "crossing_count",
        },
        "run": {
            "model": "fixture",
            "tool_call_attempts": 2,
            "executed_tool_calls": 1,
            "refused_tool_calls": 1,
            "submitted_certificate_steps": 1,
            "matched_certificate_steps": 1,
            "iterations": [
                {
                    "iteration": 1,
                    "agent_summary": "remove one crossing",
                    "algorithm": "R1 removal",
                    "valid": True,
                    "tool_call_attempts": 2,
                    "executed_tool_calls": 1,
                    "refused_tool_calls": 1,
                    "submitted_certificate_steps": 1,
                    "matched_certificate_steps": 1,
                    "certificate_tool_trace_matched": True,
                    "verifier_feedback": "Round 1 replayed successfully: matched-best.",
                }
            ],
        },
        "cases": [
            {
                "id": "monster",
                "initial_crossing_count": 1,
                "max_certificate_length": 2,
                "max_temporary_crossing_increase": 2,
                "solutions": [
                    {"iteration": 0, "status": "unanswered", "candidate": None, "best": solution},
                    {"iteration": 1, "status": "improved", "candidate": solution, "best": solution},
                ],
            }
        ],
    }
    path = tmp_path / "run-data.js"
    path.write_text(f"window.KNOT_SIMPLIFICATION_RUN={json.dumps(payload)};\n")

    view = build_math_view(path)

    assert view["task_type"] == "knot"
    assert view["replay_cases"][0]["solutions"][-1]["best"]["oriented_gauss"] == [
        "+<1",
        "->1",
    ]
    assert view["replay_cases"][0]["benchmark"]["baseline_score"] == 1.0
    assert view["tool_call_attempts"] == 2
    assert view["executed_tool_calls"] == 1
    assert view["refused_tool_calls"] == 1
    assert view["submitted_certificate_steps"] == 1
    assert view["matched_certificate_steps"] == 1
    assert view["steps"][0]["executed_tool_calls"] == 1
    assert view["steps"][0]["certificate_moves"] == [
        {"operation": "R1_REMOVE", "crossing_index": 0}
    ]
    assert "matched-best" in view["steps"][0]["verifier_feedback"]
    assert view["steps"][0]["certificate_tool_trace_matched"] is True

    def project_gauss(tokens: list[str]) -> object:
        malformed = json.loads(json.dumps(payload))
        for key in ("candidate", "best"):
            projected = malformed["cases"][0]["solutions"][-1][key]
            projected["crossing_count"] = 2
            projected["oriented_gauss"] = tokens
        path.write_text(f"window.KNOT_SIMPLIFICATION_RUN={json.dumps(malformed)};\n")
        projected_view = build_math_view(path)
        return projected_view["replay_cases"][0]["solutions"][-1]["candidate"]["oriented_gauss"]

    assert project_gauss(["+>1", "-<1", "+>1", "-<1"]) is None
    assert project_gauss(["+>1", "+<1", "->2", "-<2"]) is None


def test_knot_renderer_distinguishes_missing_gauss_data_from_zero_crossings() -> None:
    script = (files("alphacore_gui.replay") / "static" / "math_replay.js").read_text(
        encoding="utf-8"
    )

    assert (
        "const tokens = completeGaussTokens(solution.oriented_gauss, solution.crossing_count);"
    ) in script
    assert "solution.crossing_count === 0" in script
    assert '"GAUSS DATA UNAVAILABLE"' in script
    assert '"ZERO-CROSSING RETAINED STATE"' in script


def test_knot_gauss_helper_rejects_semantically_malformed_codes() -> None:
    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute the browser's Gauss validator")

    source = (files("alphacore_gui.replay") / "static" / "math_replay.js").read_text(
        encoding="utf-8"
    )
    helper_source = source[
        source.index("  function parseGaussToken") : source.index("\n  function drawKnot")
    ]
    cases = [
        {"tokens": ["+>1", "-<1", "+>2", "-<2"], "crossings": 2},
        {"tokens": ["+>1", "-<1", "+>1", "-<1"], "crossings": 2},
        {"tokens": ["+>1", "+<1", "->2", "-<2"], "crossings": 2},
    ]
    program = (
        f"{helper_source}\n"
        f"const cases = {json.dumps(cases)};\n"
        "console.log(JSON.stringify(cases.map("
        "(item) => completeGaussTokens(item.tokens, item.crossings).length)));\n"
    )

    result = subprocess.run(
        [node, "-e", program],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert json.loads(result.stdout) == [4, 0, 0]


def test_math_baselines_are_derived_from_the_recorded_verifier_scores() -> None:
    views = {view["task_slug"]: view for view in map(build_math_view, MATH_RUNS)}

    steiner = views["steiner-scale"]["replay_cases"][-1]["benchmark"]
    assert steiner["baseline_name"] == "Terminal-only MST"
    assert steiner["baseline_score"] == 1.0
    assert steiner["best_score"] < steiner["baseline_score"]
    assert steiner["state"] == "improved"

    mapf = [case["benchmark"] for case in views["warehouse-mapf"]["replay_cases"]]
    assert all(benchmark["baseline_iteration"] == 1 for benchmark in mapf)
    assert mapf[0]["status"] == "ALL CASES FEASIBLE"
    assert [benchmark["state"] for benchmark in mapf] == [
        "complete",
        "incomplete",
        "incomplete",
    ]
    assert mapf[-1]["best_score"] == 1454.0

    mesh = [case["benchmark"] for case in views["non-obtuse-mesh"]["replay_cases"]]
    assert all(benchmark["baseline_score"] > 0 for benchmark in mesh)
    assert all(benchmark["best_score"] == 0 for benchmark in mesh)
    assert all(benchmark["state"] == "complete" for benchmark in mesh)

    jobshop = views["jobshop"]["replay_cases"][-1]["benchmark"]
    assert jobshop["baseline_name"] == "Sequential first-fit"
    assert jobshop["baseline_score"] == 2296.0
    assert jobshop["best_score"] == 580.0
    assert jobshop["improvement_percent"] > 74.0

    cgal = views["cgal-remeshing"]["replay_cases"][0]["benchmark"]
    assert cgal["baseline_name"] == "Initialized 50k-face mesh"
    assert cgal["baseline_score"] == 2310
    assert cgal["best_score"] == 2203
    assert cgal["status"] == "BEAT INITIALIZED MESH"
    assert cgal["state"] == "improved"
    knot = views["knot-simplification"]["replay_cases"][0]["benchmark"]
    assert knot["baseline_name"] == "Original Monster diagram"
    assert knot["baseline_score"] == 10.0
    assert knot["best_score"] == 1.0
    assert knot["state"] == "improved"
    knot_view = views["knot-simplification"]
    assert knot_view["round_budget"] == 6
    assert knot_view["optimization_rounds"] == 6
    assert knot_view["valid_replays"] == 5
    assert knot_view["invalid_rounds"] == 1
    assert knot_view["retained_improvements"] == 5
    assert knot_view["tool_call_attempts"] == 26
    assert knot_view["executed_tool_calls"] == 21
    assert knot_view["successful_tool_calls"] == 21
    assert knot_view["failed_tool_calls"] == 0
    assert knot_view["refused_tool_calls"] == 5
    assert knot_view["unmatched_tool_calls"] == 0
    assert knot_view["submitted_certificate_steps"] == 8
    assert knot_view["matched_certificate_steps"] == 8
    assert [step["status"] for step in knot_view["steps"]] == [
        "improved",
        "improved",
        "invalid",
        "improved",
        "improved",
        "improved",
    ]
    assert [step["executed_tool_calls"] for step in knot_view["steps"]] == [4, 4, 4, 4, 3, 2]
    assert all(step["agent_seconds"] is None for step in knot_view["steps"])
    for iteration, step in enumerate(knot_view["steps"], start=1):
        assert step["tool_call_attempts"] == (
            step["executed_tool_calls"] + step["refused_tool_calls"] + step["unmatched_tool_calls"]
        )
        assert step["executed_tool_calls"] == (
            step["successful_tool_calls"] + step["failed_tool_calls"]
        )
        assert step["verifier_feedback"].startswith(f"Round {iteration} ")
    assert [step["certificate_tool_trace_matched"] for step in knot_view["steps"]] == [
        True,
        True,
        None,
        True,
        True,
        True,
    ]


def test_cgal_replay_shows_the_measured_monotonic_evolution() -> None:
    view = next(build_math_view(path) for path in MATH_RUNS if path.parent.name == "cgal-remeshing")
    solutions = view["replay_cases"][0]["solutions"]

    assert len(solutions) == 9  # initialized baseline plus eight recorded attempts
    assert [solution["status"] for solution in solutions[1:]] == ["improved"] * 8
    assert [
        solution["candidate"] and solution["candidate"]["bad_triangles"]
        for solution in solutions[1:]
    ] == [2292, 2232, 2229, 2218, 2211, 2209, 2208, 2203]
    assert [solution["best_score"] for solution in solutions] == [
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

    page = render(
        BIO,
        "view=math&task=cgal-remeshing",
        math_runs=MATH_RUNS,
        vla_bundle=VLA,
    )
    assert "METRIC-DRIVEN WIREFRAME · RECORDED VALUES ARE AUTHORITATIVE" in page
    assert "The retained mesh has 2,203 poor triangles" in page
    assert "a successful tool call produces one complete candidate mesh" in page
    assert all(f'id="math-step-{iteration}"' in page for iteration in range(1, 9))


def test_engine_workflow_replays_render_matlab_and_sage_states(tmp_path: Path) -> None:
    topology_problem = {
        "nelx": 4,
        "nely": 4,
        "volume_fraction": 0.38,
        "penalization": 2.5,
        "filter_radius": 2.2,
        "load_weights": [0.34, 0.33, 0.33],
    }
    topology_baseline = {
        "kind": "matlab_topology_state",
        "problem": topology_problem,
        "iteration": 0,
        "density": [[0.38] * 4 for _ in range(4)],
        "metrics": {
            "compliance": 100.0,
            "load_compliances": [110.0, 100.0, 90.0],
            "max_displacement": 1.0,
            "volume_fraction": 0.38,
            "gray_fraction": 1.0,
        },
        "constraints": {"material_ok": True},
    }
    topology_retained = json.loads(json.dumps(topology_baseline))
    topology_retained["iteration"] = 1
    topology_retained["metrics"]["compliance"] = 70.0
    topology_payload = {
        "schema_version": 1,
        "source": "alphaapollo_math_workflow",
        "task_id": "fixed-material-multiload-topology",
        "tool": "MATLAB Engine",
        "problem": topology_problem,
        "engine": {"source": "mathworks-matlab-engine", "revision": "R-test"},
        "baseline": topology_baseline,
        "retained_best": topology_retained["metrics"],
        "tool_calls": 2,
        "rounds": [
            {
                "iteration": 1,
                "agent_summary": "Redistribute toward high-sensitivity elements.",
                "strategy": {"algorithm": "bounded redistribution", "strategy": "redistribute"},
                "status": "improved",
                "candidate_metrics": topology_retained["metrics"],
                "candidate_snapshot": topology_retained,
                "retained_metrics": topology_retained["metrics"],
                "retained_snapshot": topology_retained,
                "agent_seconds": 1.0,
                "evaluation_seconds": 2.0,
                "error": None,
            }
        ],
        "run": {"run_id": "matlab-real", "model": "Codex", "agent_invocations": 1},
    }
    topology_path = tmp_path / "matlab.js"
    topology_path.write_text(
        f"window.ALPHAAPOLLO_MATH_RUN={json.dumps(topology_payload)};\n",
        encoding="utf-8",
    )

    topology = build_math_view(topology_path)
    assert topology["task_type"] == "topology"
    assert topology["representative_case"]["scale"] == 16
    assert topology["replay_cases"][0]["benchmark"]["improvement_percent"] == 30.0
    topology_page = render(BIO, "view=math", math_data=topology_path, vla_bundle=VLA)
    assert "data-math-task=topology" in topology_page
    assert "LIVE MATERIAL DENSITY" in topology_page
    assert "lower is better" in topology_page
    assert "LLM OUTPUT TRAJECTORY" in topology_page

    rejected_payload = json.loads(json.dumps(topology_payload))
    rejected_payload["rounds"][0].update(
        status="invalid",
        error="candidate topology is invalid",
        candidate_metrics=None,
        candidate_snapshot=None,
    )
    rejected_path = tmp_path / "matlab-rejected.js"
    rejected_path.write_text(
        f"window.ALPHAAPOLLO_MATH_RUN={json.dumps(rejected_payload)};\n",
        encoding="utf-8",
    )

    rejected = build_math_view(rejected_path)
    assert rejected["steps"][0]["valid"] is False
    rejected_solution = rejected["replay_cases"][0]["solutions"][1]
    assert rejected_solution["candidate_score"] == rejected_solution["best_score"]

    spectral_problem = {
        "node_count": 4,
        "edge_budget": 4,
        "max_degree": 3,
        "edges": [[0, 1], [1, 2], [2, 3], [0, 3]],
    }
    spectral_baseline = {
        "kind": "sage_spectral_state",
        "problem": spectral_problem,
        "iteration": 0,
        "edges": spectral_problem["edges"],
        "metrics": {
            "algebraic_connectivity": 0.2,
            "connected": True,
            "max_degree": 2,
            "weak_cut_size": 2,
            "fiedler_vector": [-0.5, -0.2, 0.2, 0.5],
        },
        "constraints": {"connected": True, "edge_budget_ok": True},
    }
    spectral_retained = json.loads(json.dumps(spectral_baseline))
    spectral_retained["iteration"] = 1
    spectral_retained["metrics"]["algebraic_connectivity"] = 0.3
    spectral_payload = {
        "schema_version": 1,
        "source": "alphaapollo_math_workflow",
        "task_id": "fixed-budget-spectral-network",
        "tool": "SageMath",
        "problem": spectral_problem,
        "engine": {"source": "sagemath-subprocess", "revision": "10.test"},
        "baseline": spectral_baseline,
        "retained_best": spectral_retained["metrics"],
        "tool_calls": 2,
        "rounds": [
            {
                "iteration": 1,
                "agent_summary": "Repair the measured weak cut.",
                "strategy": {"algorithm": "weak-cut repair", "strategy": "weak_cut"},
                "status": "improved",
                "candidate_metrics": spectral_retained["metrics"],
                "retained_metrics": spectral_retained["metrics"],
                "retained_snapshot": spectral_retained,
                "agent_seconds": 1.0,
                "evaluation_seconds": 2.0,
                "error": None,
            }
        ],
        "run": {"run_id": "sage-real", "model": "Codex", "agent_invocations": 1},
    }
    spectral_path = tmp_path / "sage.js"
    spectral_path.write_text(
        f"window.ALPHAAPOLLO_MATH_RUN={json.dumps(spectral_payload)};\n",
        encoding="utf-8",
    )

    spectral = build_math_view(spectral_path)
    assert spectral["task_type"] == "spectral"
    assert round(spectral["replay_cases"][0]["benchmark"]["improvement_percent"], 10) == 50.0
    spectral_page = render(BIO, "view=math", math_data=spectral_path, vla_bundle=VLA)
    assert "data-math-task=spectral" in spectral_page
    assert "LIVE SPECTRAL NETWORK" in spectral_page
    assert "higher is better" in spectral_page
    assert "HIGHER IS BETTER" in spectral_page
    assert "LLM OUTPUT TRAJECTORY" in spectral_page

    rejected_spectral = json.loads(json.dumps(spectral_payload))
    rejected_spectral["rounds"][0].update(
        status="invalid",
        error="candidate graph is disconnected",
        candidate_metrics=None,
        candidate_snapshot=None,
    )
    rejected_spectral_path = tmp_path / "sage-rejected.js"
    rejected_spectral_path.write_text(
        f"window.ALPHAAPOLLO_MATH_RUN={json.dumps(rejected_spectral)};\n",
        encoding="utf-8",
    )
    rejected_view = build_math_view(rejected_spectral_path)
    assert rejected_view["steps"][0]["valid"] is False
    rejected_spectral_solution = rejected_view["replay_cases"][0]["solutions"][1]
    assert rejected_spectral_solution["candidate_score"] == rejected_spectral_solution["best_score"]


def test_each_math_task_uses_the_shared_workbench_and_its_own_replay() -> None:
    expected = {
        "steiner-scale": (
            "steiner",
            "Connect every point with less wire",
            "Plan a lower-cost fiber backbone",
            "Terminal-only MST",
        ),
        "warehouse-mapf": (
            "mapf",
            "Move every robot without crashing",
            "Route a dense robot fleet through shared aisles",
            "Independent shortest paths",
        ),
        "non-obtuse-mesh": (
            "mesh",
            "Repair the mesh with fewer points",
            "Repair a mesh before running physical analysis",
            "No repair points",
        ),
        "jobshop": (
            "jobshop",
            "Finish every job sooner",
            "Schedule a flexible production line",
            "Sequential first-fit",
        ),
        "knot-simplification": (
            "knot",
            "Untangle a knot with checked local moves",
            "Reduce a knot diagram through certified local transformations",
            "Original Monster diagram",
        ),
        "cgal-remeshing": (
            "cgal",
            "Improve a 50,000-face surface mesh",
            "Prepare a scanned surface for reliable simulation",
            "Initialized 50k-face mesh",
        ),
        "matlab-topology": (
            "topology",
            "Grow a stiffer bridge with fixed material",
            "Design a bridge that stays stiff under multiple loads",
            "Uniform density field",
        ),
        "sage-spectral": (
            "spectral",
            "Remove weak links without adding edges",
            "Rewire a network so local failures are less likely to split it",
            "Initial fixed-budget graph",
        ),
    }

    for slug, (task_type, title, mission, baseline) in expected.items():
        page = render(
            BIO,
            f"view=math&task={slug}",
            math_runs=MATH_RUNS,
            vla_bundle=VLA,
        )

        assert page.count("data-workbench-block=") == 3
        assert f"Recorded optimization tasks · {len(expected)}" in page
        assert f"data-math-task={task_type}" in page
        assert title in page
        assert mission in page
        assert baseline in page
        assert "WHY ITERATION MATTERS" in page
        assert "BASELINE COMPARISON" in page
        assert "ALPHAAPOLLO BEST" in page
        assert "data-math-field=baselineScore" in page
        assert f"task={slug}" in page
        if slug == "knot-simplification":
            assert "agent tool runs" in page
            assert "tool attempts" in page
            assert "policy refusals" in page
            assert '<span>agent time</span><b class="">—</b>' in page
            assert "trusted Verifier independently replays" in page
            assert "AGENT-SUBMITTED CERTIFICATE" in page
            assert "EXACT VERIFIER FEEDBACK" in page
            assert "AGENT TOOL TRACE" in page
            assert "2 / 2 matched" in page
            assert "R2_REMOVE" in page
            assert "+ OVER · − UNDER · › LEFT→RIGHT · ‹ RIGHT→LEFT" in page
            assert 'aria-label="Previous replay round"' in page
            assert "Use arrow keys to pan" in page


def test_http_server_compresses_the_large_math_replay() -> None:
    handler = partial(
        demo_app._Handler,
        runs_dir=BIO,
        math_data=None,
        math_runs=MATH_RUNS,
        vla_bundle=VLA,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    try:
        connection.request(
            "GET",
            "/?view=math&task=warehouse-mapf",
            headers={"Accept-Encoding": "gzip"},
        )
        response = connection.getresponse()
        encoded = response.read()
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    decoded = gzip.decompress(encoded)
    assert response.status == 200
    assert response.getheader("Content-Encoding") == "gzip"
    assert response.getheader("Vary") == "Accept-Encoding"
    assert b"Route a dense robot fleet through shared aisles" in decoded
    assert len(encoded) < len(decoded) // 5
