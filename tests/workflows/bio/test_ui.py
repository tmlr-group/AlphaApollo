from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from alphaapollo.workflows.bio.ui.app import render
from alphaapollo.workflows.bio.ui.run_view import build_view, find_runs
from alphaapollo.workflows.bio.ui.state import Selection

REPO = Path(__file__).resolve().parents[3]

SCORES = {
    "pearson_delta": 0.9,
    "deg_overlap": 0.5,
    "effect_pred": 8.0,
    "effect_real": 9.0,
}


def write_run(run_dir: Path, history: list[dict], mode: str = "open") -> Path:
    """A run directory in the shape run_bio_loop.py writes."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "task": "gene",
                "vc": "fake",
                "proposer": "sonnet",
                "mode": mode,
                "system": "",
                "adata": "/data/gene_mini.h5ad",
                "pert_col": "gene",
                "control": "non-targeting",
                "candidates": 968,
                "history": history,
            }
        )
    )
    return run_dir


def scored(round_no: int, gene: str, **scores) -> dict:
    return {
        "round": round_no,
        "proposal": {"gene": gene, "reason": f"because of {gene}", "stop": False},
        "pert": gene,
        "status": "scored",
        "scores": {**SCORES, **scores},
        "meta": {"backend": "fake", "path": "/runs/pred.npy", "model_dir": "/models/k562"},
    }


def rejected(round_no: int, gene: str, reason: str) -> dict:
    return {
        "round": round_no,
        "proposal": {"gene": gene, "reason": "a guess", "stop": False},
        "pert": gene,
        "status": "rejected",
        "reason": reason,
    }


def test_view_reads_what_the_loop_actually_wrote(gene_adata: Path, tmp_path: Path):
    """The one test that would catch the run format and the view drifting apart."""
    out = tmp_path / "runs"
    done = subprocess.run(
        [
            sys.executable,
            "scripts/run_bio_loop.py",
            "--task",
            "gene",
            "--adata",
            str(gene_adata),
            "--vc",
            "fake",
            "--rounds",
            "3",
            "--out",
            str(out),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

    runs = find_runs(out)
    assert len(runs) == 1
    view = build_view(runs[0])
    assert view["tally"] == {"scored": 3, "spent": 3, "free": 0}
    assert view["objective"] == ("pearson_delta", "deg_overlap")
    assert [one["status"] for one in view["rounds"]] == ["scored"] * 3
    assert view["artifacts"], "the fake predictor's .npy files should be listed"

    page = render(out)
    assert view["run_id"] in page
    for one in view["rounds"]:
        assert one["pert"] in page


def test_a_refusal_for_membership_is_free_in_open_mode(tmp_path: Path):
    run = write_run(
        tmp_path / "a" / "gene",
        [
            rejected(0, "FOO", "not a candidate: 'FOO' is not scorable -- either the checkpoint"),
            scored(1, "RPL3"),
            rejected(2, "RPL3", "already tried in an earlier round"),
        ],
    )
    view = build_view(run)

    assert [one["status"] for one in view["rounds"]] == ["free", "scored", "rejected"]
    # Two rounds of the budget went: the miss did not.
    assert view["tally"] == {"scored": 1, "spent": 2, "free": 1}


def test_the_same_refusal_costs_a_round_in_listed_mode(tmp_path: Path):
    run = write_run(
        tmp_path / "b" / "gene",
        [rejected(0, "FOO", "not a candidate: no perturbation named 'FOO'")],
        mode="listed",
    )
    assert build_view(run)["tally"] == {"scored": 0, "spent": 1, "free": 0}


def test_the_leader_is_marked_per_objective_metric(tmp_path: Path):
    run = write_run(
        tmp_path / "c" / "gene",
        [scored(0, "AAA", effect_real=4.0), scored(1, "BBB", effect_real=40.0)],
    )
    view = build_view(run)

    assert [one["leads"] for one in view["rounds"]] == [[], ["effect_real"]]
    # Open mode optimises one metric, and it is shown first.
    assert [name for name, _, _ in view["rounds"][0]["metrics"]][0] == "effect_real"


def test_listed_mode_leads_on_both_metrics_rather_than_ranking_them(tmp_path: Path):
    run = write_run(
        tmp_path / "d" / "gene",
        [
            scored(0, "AAA", pearson_delta=0.99, deg_overlap=0.10),
            scored(1, "BBB", pearson_delta=0.10, deg_overlap=0.99),
        ],
        mode="listed",
    )
    view = build_view(run)

    assert [one["leads"] for one in view["rounds"]] == [["pearson_delta"], ["deg_overlap"]]


def test_a_proposal_missing_its_fields_shows_as_missing(tmp_path: Path):
    run = write_run(
        tmp_path / "e" / "gene",
        [
            {
                "round": 0,
                "proposal": {"reason": "unparseable reply (no JSON object in the reply)"},
                "pert": None,
                "status": "rejected",
                "reason": "proposal is missing gene",
            }
        ],
    )
    view = build_view(run)

    assert view["rounds"][0]["fields"] == [("gene", "--")]
    assert view["tally"]["free"] == 0, "a malformed reply is charged for"


def test_model_written_text_is_escaped(tmp_path: Path):
    run = tmp_path / "f" / "gene"
    write_run(run, [scored(0, "AAA")])
    summary = json.loads((run / "summary.json").read_text())
    summary["history"][0]["proposal"]["reason"] = "<script>alert('x')</script>"
    (run / "summary.json").write_text(json.dumps(summary))

    page = render(tmp_path)
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page


def test_the_run_query_cannot_reach_outside_the_runs_directory(tmp_path: Path):
    runs = [write_run(tmp_path / "g" / "gene", [scored(0, "AAA")])]

    assert Selection.read("run=../../../etc", runs).run == runs[0]
    assert Selection.read("run=" + str(runs[0]), runs).run == runs[0]
    assert Selection.read("", []).run is None


def test_an_empty_runs_directory_says_so(tmp_path: Path):
    page = render(tmp_path)

    assert "No" in page and "summary.json" in page
    assert str(tmp_path) in page
