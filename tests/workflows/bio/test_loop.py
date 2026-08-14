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
from alphaapollo.workflows.bio.loop import (
    MISS_BUDGET,
    SAMPLE_SIZE,
    _first_json_object,
    _sample,
    run_loop,
    run_round,
)
from tests.workflows.bio.conftest import write_adata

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
        assert set(record["scores"]) == {
            "pearson_delta",
            "deg_overlap",
            "effect_pred",
            "effect_real",
        }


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


# --- open mode: the candidate list is withheld and the goal changes ------------


def _adata_with(tmp_path: Path, count: int) -> Path:
    """A gene fixture carrying more perturbations than the context samples."""
    perts = ["non-targeting"] + [f"GENE{i:03d}" for i in range(count)]
    return write_adata(tmp_path / f"gene{count}.h5ad", "gene", perts, cells_per_pert=2)


def test_open_mode_withholds_the_candidates(gene_adata: Path, tmp_path: Path):
    """The fixture has 3 candidates, so SAMPLE_SIZE cannot hide the withholding."""
    task = make_task("gene", gene_adata, tmp_path, mode="open")
    context = render_context(task, [])

    assert "Candidates" not in context
    assert "Copy a candidate's values exactly" not in context
    # It still has to know how big the space it is proposing into is.
    assert f"Only {len(task.candidates)} are scorable here" in context
    assert "any human gene symbol" in context
    # And that missing the held-out half is free, or it will not risk a guess.
    assert "does not cost you a round" in context


def test_open_mode_shows_a_sample_not_the_set(tmp_path: Path):
    """Twelve of many is what makes the mode answerable; twelve of twelve is a menu."""
    many = make_task("gene", _adata_with(tmp_path, 40), tmp_path, mode="open")
    context = render_context(many, [])
    shown = [line.strip() for line in context.splitlines() if line.startswith("  G")]

    assert len(shown) == SAMPLE_SIZE
    assert set(shown) < set(many.candidates)
    assert "propose your own, rather than picking from these" in context


def test_the_sample_is_the_same_every_time(tmp_path: Path):
    """A context that reshuffles on every round is not a reproducible run."""
    task = make_task("gene", _adata_with(tmp_path, 40), tmp_path, mode="open")

    assert _sample(task) == _sample(task)


def test_open_mode_describes_the_molecular_space(molecular_adata: Path, tmp_path: Path):
    context = render_context(make_task("molecular", molecular_adata, tmp_path, mode="open"), [])

    assert "any small molecule at any dose" in context
    assert "Copy a candidate's values exactly" not in context


def test_open_mode_states_the_discovery_goal(gene_adata: Path, tmp_path: Path):
    context = render_context(make_task("gene", gene_adata, tmp_path, mode="open"), [])

    assert "moves the cell furthest from control" in context
    assert "effect_real" in context
    assert "maximising" in context
    # The fidelity metric stays, but demoted to a trust signal rather than the goal.
    assert "does not score your choice" in context


def test_open_mode_reports_effect_sizes_in_the_history(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path, mode="open")
    history = run_loop(task, scripted({"gene": "TP53"}), fake_predict, rounds=1, out_dir=tmp_path)

    context = render_context(task, history)
    assert "effect_real=" in context
    assert "effect_pred=" in context
    assert "deg_overlap=" not in context


def test_an_out_of_set_proposal_does_not_consume_a_round(tmp_path: Path):
    """Which half of the library got held out is a coin flip, not a mistake."""
    task = make_task("gene", _adata_with(tmp_path, 40), tmp_path, mode="open")
    history = run_loop(
        task,
        scripted({"gene": "NOPE"}, {"gene": "GENE001"}, {"gene": "GENE002"}),
        fake_predict,
        rounds=2,
        out_dir=tmp_path,
    )

    assert [record["status"] for record in history] == ["rejected", "scored", "scored"]


def test_a_repeat_still_consumes_a_round_in_open_mode(tmp_path: Path):
    """Unlike membership, a repeat is entirely the proposer's own doing."""
    task = make_task("gene", _adata_with(tmp_path, 40), tmp_path, mode="open")
    history = run_loop(
        task,
        scripted({"gene": "GENE001"}, {"gene": "GENE001"}, {"gene": "GENE002"}),
        fake_predict,
        rounds=2,
        out_dir=tmp_path,
    )

    assert [record["status"] for record in history] == ["scored", "rejected"]


def test_a_proposer_that_never_lands_stops_instead_of_fishing(tmp_path: Path):
    """Free retries must still be bounded, or a wrong-every-time proposer runs forever."""
    task = make_task("gene", _adata_with(tmp_path, 40), tmp_path, mode="open")
    history = run_loop(
        task,
        lambda context: {"gene": "NOPE"},
        fake_predict,
        rounds=3,
        out_dir=tmp_path,
    )

    assert len(history) == MISS_BUDGET * 3
    assert {record["status"] for record in history} == {"rejected"}


def test_listed_mode_still_charges_for_a_bad_candidate(molecular_adata: Path, tmp_path: Path):
    """There the list is right there, so proposing off it is the proposer's mistake."""
    task = make_task("molecular", molecular_adata, tmp_path)
    bad = {"drug": "Aspirin", "conc": 1.0, "unit": "uM"}
    history = run_loop(task, scripted(bad, bad), fake_predict, rounds=2, out_dir=tmp_path)

    assert len(history) == 2


def test_open_mode_refusal_does_not_leak_the_other_drugs(molecular_adata: Path, tmp_path: Path):
    """Listing the alternatives would hand back the menu the mode exists to withhold."""
    task = make_task("molecular", molecular_adata, tmp_path, mode="open")

    record = run_round(
        task, {"drug": "Aspirin", "conc": 1.0, "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    assert record["status"] == "rejected"
    assert "Paclitaxel" not in record["reason"]
    assert "Doxorubicin" not in record["reason"]
    assert "no scorable data for 'Aspirin'" in record["reason"]


def test_open_mode_still_names_the_doses_of_a_drug_the_proposer_raised(
    molecular_adata: Path, tmp_path: Path
):
    """That is feedback on its own proposal, not a peek at the others."""
    task = make_task("molecular", molecular_adata, tmp_path, mode="open")

    record = run_round(
        task, {"drug": "Paclitaxel", "conc": 99.0, "unit": "uM"}, [], fake_predict, out_dir=tmp_path
    )

    assert "only scorable at 1.0 uM" in record["reason"]


def test_open_mode_refusal_for_an_unknown_gene_names_no_others(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path, mode="open")

    record = run_round(task, {"gene": "NOTAGENE"}, [], fake_predict, out_dir=tmp_path)

    assert "'NOTAGENE' is not scorable" in record["reason"]
    assert "TP53" not in record["reason"]


def test_open_mode_validates_against_the_same_candidates(gene_adata: Path, tmp_path: Path):
    """Hiding the list must not widen what counts as scorable."""
    listed = make_task("gene", gene_adata, tmp_path)
    opened = make_task("gene", gene_adata, tmp_path, mode="open")

    assert listed.candidates == opened.candidates


def test_an_unknown_mode_is_refused(gene_adata: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="mode must be one of"):
        make_task("gene", gene_adata, tmp_path, mode="openended")


# --- the Claude proposer's reply parsing, without calling the CLI --------------


@pytest.mark.parametrize(
    "reply",
    [
        '{"gene": "TP53", "reason": "essential", "stop": false}',
        'Here is my pick:\n{"gene": "TP53", "reason": "essential", "stop": false}\nDone.',
        '```json\n{"gene": "TP53", "reason": "essential", "stop": false}\n```',
    ],
)
def test_a_wrapped_reply_still_yields_the_proposal(reply: str):
    assert _first_json_object(reply)["gene"] == "TP53"


def test_an_unparseable_reply_is_rejected_rather_than_raised(gene_adata: Path, tmp_path: Path):
    """Proposal legality is one of the things a run measures, so it must be recorded."""
    task = make_task("gene", gene_adata, tmp_path)
    proposal = {"reason": "unparseable reply (no JSON object in the reply)", "raw": "sorry!"}

    record = run_round(task, proposal, [], fake_predict, out_dir=tmp_path)

    assert record["status"] == "rejected"
    assert record["reason"] == "proposal is missing gene"


# --- the biological system, which the loop cannot read off the data ------------


def test_the_system_reaches_the_context(gene_adata: Path, tmp_path: Path):
    task = make_task("gene", gene_adata, tmp_path, system="K562, a CML line")

    assert "Biological system: K562, a CML line." in render_context(task, [])


def test_an_unstated_system_is_stated_as_unstated(molecular_adata: Path, tmp_path: Path):
    """Omitting it silently reads as 'the system does not matter', which is false."""
    context = render_context(make_task("molecular", molecular_adata, tmp_path, mode="open"), [])

    assert "Biological system: not stated." in context
    assert "do not assume a lineage" in context
