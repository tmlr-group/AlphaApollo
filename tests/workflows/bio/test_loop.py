from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.workflows.bio import (
    fake_predict,
    make_task,
    random_proposer,
    render_context,
    to_pert_value,
)
from alphaapollo.workflows.bio.loop import run_loop, run_round

PACLITAXEL = {"drug": "Paclitaxel", "conc": 1.0, "unit": "uM"}


def scripted(*proposals: dict):
    """A proposer that reads from a fixed list, ignoring the context."""
    remaining = iter(proposals)
    return lambda context: next(remaining)


def counting(predict):
    calls = []

    def wrapped(task, pert, out_dir):
        calls.append(pert)
        return predict(task, pert, out_dir)

    wrapped.calls = calls
    return wrapped


def test_gene_loop_scores_every_round(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path)
    history = run_loop(
        task, random_proposer(task, seed=1), fake_predict, rounds=3, out_dir=tmp_path
    )

    assert len(history) == 3
    assert {record["status"] for record in history} == {"scored"}
    assert {record["pert"] for record in history} <= set(task.candidates)
    for record in history:
        assert set(record["scores"]) == {"pearson_delta", "deg_overlap"}


def test_molecular_loop_scores_every_round(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(
        task, random_proposer(task, seed=1), fake_predict, rounds=3, out_dir=tmp_path
    )

    assert len(history) == 3
    assert {record["status"] for record in history} == {"scored"}
    assert all(record["pert"].startswith("[('") for record in history)


def test_non_candidate_is_rejected_without_predicting(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    predict = counting(fake_predict)
    history = run_loop(
        task,
        scripted({"drug": "Aspirin", "conc": 1.0, "unit": "uM"}),
        predict,
        rounds=1,
        out_dir=tmp_path,
    )

    assert history[0]["status"] == "rejected"
    assert "not a candidate" in history[0]["reason"]
    assert history[0]["pert"] == "[('Aspirin', 1.0, 'uM')]"
    assert predict.calls == []


def test_wrong_concentration_is_rejected(molecular_adata: Path, tmp_path: Path):
    """The drug exists but at a dose the checkpoint never saw -- T2's own failure mode."""
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(
        task,
        scripted({"drug": "Paclitaxel", "conc": 99.0, "unit": "uM"}),
        fake_predict,
        rounds=1,
        out_dir=tmp_path,
    )

    assert history[0]["status"] == "rejected"
    assert "not a candidate" in history[0]["reason"]


def test_repeated_proposal_is_rejected(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    predict = counting(fake_predict)
    history = run_loop(task, scripted(PACLITAXEL, PACLITAXEL), predict, rounds=2, out_dir=tmp_path)

    assert [record["status"] for record in history] == ["scored", "rejected"]
    assert "already tried" in history[1]["reason"]
    assert predict.calls == ["[('Paclitaxel', 1.0, 'uM')]"]


def test_missing_field_is_rejected(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(
        task,
        scripted({"drug": "Paclitaxel", "unit": "uM"}),
        fake_predict,
        rounds=1,
        out_dir=tmp_path,
    )

    assert history[0]["status"] == "rejected"
    assert history[0]["reason"] == "proposal is missing conc"
    assert history[0]["pert"] is None


def test_stop_ends_the_loop_early(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(
        task,
        scripted(PACLITAXEL, {"stop": True}),
        fake_predict,
        rounds=5,
        out_dir=tmp_path,
    )

    assert len(history) == 1


def test_context_carries_candidates_and_history(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    assert "No rounds yet." in render_context(task, [])
    assert "drug=Paclitaxel  conc=1.0  unit=uM" in render_context(task, [])

    history = run_loop(task, scripted(PACLITAXEL), fake_predict, rounds=1, out_dir=tmp_path)
    context = render_context(task, history)
    assert "pearson_delta=" in context
    assert "drug=Paclitaxel  conc=1.0  unit=uM  ->  pearson_delta=" in context


def test_context_states_the_metrics_and_the_rules(gene_adata: Path, tmp_path: Path):
    """Both probe agents only knew which direction was better from their outer prompt."""
    context = render_context(make_task("gene", gene_adata, tmp_path), [])

    assert "higher is better" in context
    assert "read both" in context
    assert "no combined score" in context
    assert "already scored is rejected" in context
    assert "exactly as listed" in context


def test_molecular_context_never_shows_the_raw_literal(molecular_adata: Path, tmp_path: Path):
    """The stored literal reads as a repr accident; the LLM sees proposal fields instead."""
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(task, scripted(PACLITAXEL), fake_predict, rounds=1, out_dir=tmp_path)

    assert "[('" not in render_context(task, history)


def test_rejection_reason_reaches_the_next_context(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    history = run_loop(
        task,
        scripted({"drug": "Aspirin", "conc": 1.0, "unit": "uM"}),
        fake_predict,
        rounds=1,
        out_dir=tmp_path,
    )

    assert "rejected, not a candidate" in render_context(task, history)


def test_rounds_are_exhausted_by_rejections(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)
    bad = {"drug": "Aspirin", "conc": 1.0, "unit": "uM"}
    history = run_loop(task, scripted(bad, bad, bad), fake_predict, rounds=3, out_dir=tmp_path)

    assert len(history) == 3
    assert {record["status"] for record in history} == {"rejected"}


def test_an_integer_concentration_still_matches_a_candidate(molecular_adata: Path, tmp_path: Path):
    """An LLM writes conc: 1 rather than 1.0 often, and "1" != "1.0" in the literal."""
    task = make_task("molecular", molecular_adata, tmp_path)

    record = run_round(
        task, {"drug": "Paclitaxel", "conc": 1, "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    assert record["pert"] == "[('Paclitaxel', 1.0, 'uM')]"
    assert record["status"] == "scored"


def test_a_wrong_dose_names_the_doses_that_do_exist(molecular_adata: Path, tmp_path: Path):
    """Otherwise a planner reads the refusal as "this drug is unavailable" and drops it."""
    task = make_task("molecular", molecular_adata, tmp_path)

    record = run_round(
        task, {"drug": "Paclitaxel", "conc": 99.0, "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    assert record["status"] == "rejected"
    assert "Paclitaxel is listed at 1.0 uM" in record["reason"]


def test_an_unknown_drug_names_the_drugs_that_do_exist(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)

    record = run_round(
        task, {"drug": "Aspirin", "conc": 1.0, "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    assert "no drug named 'Aspirin'" in record["reason"]
    assert "Paclitaxel" in record["reason"]


def test_a_wrong_unit_is_reported_as_a_dose_problem(molecular_adata: Path, tmp_path: Path):
    task = make_task("molecular", molecular_adata, tmp_path)

    record = run_round(
        task, {"drug": "Paclitaxel", "conc": 1.0, "unit": "nM"}, [], fake_predict, out_dir=tmp_path
    )

    assert "Paclitaxel is listed at 1.0 uM" in record["reason"]


def test_an_unknown_gene_is_named_in_the_refusal(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path)

    record = run_round(task, {"gene": "NOTAGENE"}, [], fake_predict, out_dir=tmp_path)

    assert "no perturbation named 'NOTAGENE'" in record["reason"]


def test_run_round_dedupes_against_a_reloaded_history(molecular_adata: Path, tmp_path: Path):
    """The stepwise CLI hands back a history parsed from JSON, not the live objects."""
    task = make_task("molecular", molecular_adata, tmp_path)
    first = run_round(task, PACLITAXEL, [], fake_predict, out_dir=tmp_path)
    reloaded = json.loads(json.dumps([first], default=str))

    second = run_round(task, PACLITAXEL, reloaded, fake_predict, out_dir=tmp_path)

    assert first["status"] == "scored"
    assert second["status"] == "rejected"
    assert second["round"] == 1


def test_a_rejected_round_does_not_block_retrying_that_perturbation(
    molecular_adata: Path, tmp_path: Path
):
    """Only scored rounds consume a candidate; a malformed proposal must not burn one."""
    task = make_task("molecular", molecular_adata, tmp_path)
    rejected = run_round(
        task, {"drug": "Paclitaxel", "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    retried = run_round(task, PACLITAXEL, [rejected], fake_predict, out_dir=tmp_path)

    assert retried["status"] == "scored"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_proposer_only_proposes_candidates(molecular_adata: Path, tmp_path: Path, seed: int):
    task = make_task("molecular", molecular_adata, tmp_path)
    propose = random_proposer(task, seed=seed)

    assert to_pert_value(task, propose("")) in task.candidates
