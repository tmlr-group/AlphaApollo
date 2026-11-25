"""Constructed partial-vocabulary contracts; no model or protected labels."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphaapollo.domains.bio.runtime.state_eligibility import (
    StateAxisAssessment,
    StateCoverageAssessment,
    StateEligibilityEvidence,
    StateEligibilityRow,
    StateLicenseAssessment,
    StateSplitAssessment,
)

ROOT = Path(__file__).resolve().parents[4] / "examples/bio/agent_state_comparison"
HEX = "a" * 64
SHA = "sha256:" + HEX


def save_lock(path, value):
    """Register both fixture files from known values before invoking the grader."""
    value.setdefault("content_version", 1)
    value.setdefault("capture_revision", "c" * 32)
    preflight = path.parent / "preflight.json"
    if preflight.exists():
        value.setdefault("preflight_content", json.loads(preflight.read_text()))
    for entry in value.get("episodes", []):
        if isinstance(entry, dict) and "directory" in entry:
            folder = path.parent / "episodes" / entry["directory"]
            entry.setdefault("receipt_content", json.loads((folder / "receipt.json").read_text()))
            entry.setdefault("scores_content", json.loads((folder / "scores.json").read_text()))
    payload = json.dumps(value, allow_nan=False, indent=2)
    path.write_text(payload)
    path.with_name("predictions.reference.json").write_text(payload)


@pytest.fixture
def composition(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import experiment_assets
    import experiment_config
    import grade_experiment
    import run_experiment

    return SimpleNamespace(
        assets=experiment_assets,
        config=experiment_config,
        grader=grade_experiment,
        runner=run_experiment,
    )


def eligibility(candidates, missing=()):
    passed = StateEligibilityEvidence(status="passed", reason="constructed", evidence=("fixture",))
    return StateEligibilityRow(
        model_id="constructed",
        model_spec_digest=HEX,
        public_mapping_digest=HEX,
        unit_id="constructed",
        task_package_digest=SHA,
        candidate_index_digest=SHA,
        status="ineligible" if missing else "eligible",
        reason="constructed coverage",
        coverage=StateCoverageAssessment(
            status="failed" if missing else "passed",
            required_perturbations=tuple(candidates),
            missing_perturbations=tuple(missing),
            model_perturbation_axis_digest=HEX,
            evidence=("fixture",),
            reason="constructed coverage",
        ),
        split_overlap=StateSplitAssessment(
            status="unresolved" if missing else "passed",
            unclassified=tuple(missing),
            test_members=tuple(g for g in candidates if g not in missing),
            evidence=("fixture",),
            reason="constructed membership",
        ),
        context=passed,
        input_contract=passed,
        axes=StateAxisAssessment(
            status="passed",
            gene_axis_digest=HEX,
            phenotype_axis_digest=SHA,
            phenotype_ids=("H",),
            evidence=("fixture",),
            reason="constructed",
        ),
        licenses=StateLicenseAssessment(
            status="passed",
            code="passed",
            model_weights="passed",
            input_data="passed",
            output="passed",
            evidence=("fixture",),
            reason="constructed",
        ),
    )


def test_502_candidates_with_170_unsupported_are_admitted_with_warning(composition):
    candidates = [f"P{i:03}" for i in range(502)]
    row = eligibility(candidates, candidates[332:])
    with pytest.warns(RuntimeWarning, match="332/502.*170 unsupported"):
        coverage = composition.assets.state_candidate_coverage(row, candidates)
    assert coverage["supported_candidate_ids"] == candidates[:332]
    assert coverage["unsupported_candidate_ids"] == candidates[332:]
    assert coverage["status"] == "partial"
    assert row.status == "ineligible"  # The generic all-coverage policy is unchanged.


def test_complete_coverage_preserves_order_without_warning(composition, recwarn):
    coverage = composition.assets.state_candidate_coverage(eligibility(["B", "A"]), ["B", "A"])
    assert coverage["supported_candidate_ids"] == ["B", "A"]
    assert coverage["unsupported_candidate_ids"] == []
    assert coverage["warning"] is None
    assert not recwarn


@pytest.mark.parametrize("gate", ["context", "input_contract", "axes", "licenses"])
def test_partial_coverage_does_not_relax_other_gates(composition, gate):
    row = eligibility(["A", "B"], ["B"])
    check = getattr(row, gate).model_copy(update={"status": "unresolved"})
    row = row.model_copy(update={gate: check})
    with pytest.raises(ValueError, match=gate):
        composition.assets.state_candidate_coverage(row, ["A", "B"])


@pytest.mark.parametrize("field", ["train_overlap", "validation_overlap", "unclassified"])
def test_supported_candidates_still_need_clean_split_membership(composition, field):
    row = eligibility(["A", "B"], ["B"])
    split = row.split_overlap.model_copy(update={field: ("A",)})
    with pytest.raises(ValueError, match="overlap|unresolved split"):
        composition.assets.state_candidate_coverage(
            row.model_copy(update={"split_overlap": split}), ["A", "B"]
        )


def test_zero_coverage_does_not_claim_a_state_arm(composition):
    with pytest.raises(ValueError, match="supports none"):
        composition.assets.state_candidate_coverage(eligibility(["A"], ["A"]), ["A"])


def test_unsupported_state_append_is_counted_and_database_remains_available(composition):
    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    executor = SimpleNamespace(
        execute=Mock(return_value=SimpleNamespace(exit_code=0, stdout="{}", stderr=""))
    )
    budget = composition.runner.ToolBudget(50)
    request = SimpleNamespace(tool_id="state_predict", arguments={"candidate_ids": ["B"]})
    output, code = composition.runner.execute_attempt(
        executor,
        request,
        None,
        budget,
        recipe,
        ["A", "B"],
        {"state_predict"},
        state_candidates=["A"],
    )
    assert code == 2 and output["candidate_ids"] == ["B"] and budget.used == 1
    executor.execute.assert_not_called()
    request.tool_id = "bio_database_retrieve"
    _, code = composition.runner.execute_attempt(
        executor,
        request,
        None,
        budget,
        recipe,
        ["A", "B"],
        {"bio_database_retrieve"},
        state_candidates=["A"],
    )
    assert code == 0 and budget.used == 2
    executor.execute.assert_called_once()


def test_scout_only_predicts_supported_but_final_scores_cover_every_candidate(
    composition, tmp_path, monkeypatch
):
    from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
    from alphaapollo.tool_execution.tools import ToolCatalog

    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    unit = {
        "unit_id": "constructed",
        "cell": "K562",
        "candidates": ["A", "B", "C"],
        "state_candidates": ["A", "C"],
        "examples": {"H": [{"pert": "TRAIN", "mean_diff": 0.2}]},
    }
    with pytest.warns(RuntimeWarning):
        unit["state_coverage"] = composition.assets.state_candidate_coverage(
            eligibility(unit["candidates"], ["B"]), unit["candidates"]
        )
    calls = []

    def execute(request, context):
        calls.append(request.arguments["candidate_ids"])
        return SimpleNamespace(
            exit_code=0, stderr="", stdout=json.dumps({"result": {"effects": {"A": 1.0, "C": 2.0}}})
        )

    executor = SimpleNamespace(
        catalog=ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id == "state_predict"),
        execute=execute,
    )
    ledger = SimpleNamespace(snapshot=lambda: {"calls": []})
    monkeypatch.setattr(
        composition.runner,
        "make_executor",
        lambda *a: (executor, ledger, "training", {"state_predict"}),
    )
    response = {
        "usage": {"prompt_tokens": 100, "total_tokens": 150},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"scores": {"A": 1, "B": 0.7, "C": 2}}),
                },
            }
        ],
    }
    monkeypatch.setattr(
        composition.runner, "urlopen", lambda *a, **kw: BytesIO(json.dumps(response).encode())
    )
    entry = composition.runner.run_episode(
        recipe,
        {"api_base": "https://constructed.test/v1", "db_config": None},
        unit,
        "H",
        "agent_state",
        tmp_path,
        threading.Lock(),
        threading.Semaphore(1),
        "constructed",
    )
    folder = tmp_path / "episodes" / entry["directory"]
    assert calls == [["A", "C"]]
    assert json.loads((folder / "scores.json").read_text()) == {"A": 1.0, "B": 0.7, "C": 2.0}
    prompt = json.loads(
        json.loads((folder / "model-input.json").read_text())["messages"][1]["content"]
    )
    assert prompt["candidates"] == ["A", "B", "C"]
    assert prompt["state_coverage"]["unsupported_candidate_ids"] == ["B"]
    assert (
        json.loads((folder / "receipt.json").read_text())["state_coverage"]["status"] == "partial"
    )


@dataclass
class ConstructedMetrics:
    recall_at_budget: float = 0.2
    recall_at_fdr: float = 0.3


@pytest.mark.parametrize(
    "tamper_scores", [False, "scores", "decimal", "capture", "preflight", "extra_episode_field"]
)
def test_grade_keeps_unsupported_candidates_in_scoring(
    composition, tmp_path, monkeypatch, tamper_scores
):
    """Complete grade path with constructed receipts and a harmless scorer stand-in."""
    from agent_prompt import agent_interface
    from alphadiana.scorer.bio import CandidateKey

    recipe = composition.config.load_recipe(ROOT / "k562.yaml")
    cfg = composition.config
    root = tmp_path / "run"
    root.mkdir()
    payload = b'{"constructed": "already-validated-by-mocked-asset-loader"}'
    snapshot = root / "readout-prechecks/constructed.json"
    snapshot.parent.mkdir()
    snapshot.write_bytes(payload)
    precheck = {"path": "readout-prechecks/constructed.json", "decision": json.loads(payload)}
    candidates, state_candidates = ["A", "B", "C"], ["A", "C"]
    hallmarks = [f"H{i}" for i in range(50)]
    unit = {
        "unit_id": "constructed",
        "cell": "K562",
        "rows": {h: [] for h in hallmarks},
        "candidates": candidates,
        "state_candidates": state_candidates,
        "evaluator": "constructed",
        "task": SimpleNamespace(
            package=SimpleNamespace(
                evaluation_index=tuple(CandidateKey(g, h) for h in hallmarks for g in candidates)
            )
        ),
    }
    current = {
        "evaluator_ledger_root": "constructed",
        "units": [{"unit_id": "constructed", "readout_precheck": precheck}],
    }
    original = {
        **current,
        "agent_interface_sha256": cfg.digest(
            {m: agent_interface(recipe, m) for m in recipe.methods}
        ),
        "runner_sha256": cfg.sha(ROOT / "run_experiment.py"),
        "implementation_sha256": {"experiment_assets.py": cfg.sha(ROOT / "experiment_assets.py")},
    }
    cfg.save(root / "preflight.json", original)
    entries = []
    for h in hallmarks:
        for method in recipe.methods:
            episode = ["constructed", h, method, 42]
            folder = root / "episodes" / cfg.digest(episode)
            folder.mkdir(parents=True)
            cfg.save(folder / "scores.json", {"A": 1.0, "B": 0.7, "C": 2.0})
            cfg.save(
                folder / "receipt.json",
                {
                    "status": "completed",
                    "episode": episode,
                    "total_tokens": 0,
                    "requests": [],
                    "tool_attempts": [],
                    "scores_sha256": cfg.sha(folder / "scores.json"),
                    "state_ledger": {
                        "calls": [
                            {
                                "status": "completed",
                                "candidate_ids": state_candidates,
                                "cells_per_candidate": 64,
                                "candidate_cells": 128,
                            }
                        ]
                    }
                    if method == "agent_state"
                    else None,
                },
            )
            entries.append(
                {
                    "episode": episode,
                    "directory": folder.name,
                    "receipt_sha256": cfg.sha(folder / "receipt.json"),
                }
            )
    save_lock(
        root / "predictions.lock.json",
        {
            "schema_version": 2,
            "status": "complete",
            "episodes": entries,
            "preflight_sha256": cfg.sha(root / "preflight.json"),
            "readout_prechecks": {"constructed": precheck},
        },
    )
    monkeypatch.setattr(
        composition.grader, "load_assets", lambda *a, **kw: ({}, [unit], None, current)
    )

    protected_calls = []

    def score(*, initial, final, controls):
        protected_calls.append(True)
        # RankingSubmission has already enforced the full 3 x 50 score population.
        assert len(initial.rows) == len(final.rows) == 150
        assert any(row.pert == "B" for row in final.rows)
        return SimpleNamespace(
            initial=ConstructedMetrics(), final=ConstructedMetrics(), receipt={"constructed": True}
        )

    import alphadiana.data_preprocess.bio.perturbhd.evaluator as evaluator

    monkeypatch.setattr(
        evaluator, "build_final_evaluator", lambda *a, **kw: SimpleNamespace(evaluate=score)
    )
    out = tmp_path / "grade"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grade",
            "--config",
            str(ROOT / "k562.yaml"),
            "--runtime",
            "constructed",
            "--run",
            str(root),
            "--out",
            str(out),
        ],
    )
    if tamper_scores:
        lock = json.loads((root / "predictions.lock.json").read_text())
        if tamper_scores in {"scores", "decimal"}:
            entry = entries[0]
            folder = root / "episodes" / entry["directory"]
            changed = json.loads((folder / "scores.json").read_text())
            changed["A"] = 0.1 if tamper_scores == "decimal" else changed["A"] + 0.1
            cfg.save(folder / "scores.json", changed)
            receipt = json.loads((folder / "receipt.json").read_text())
            receipt["scores_sha256"] = cfg.sha(folder / "scores.json")
            cfg.save(folder / "receipt.json", receipt)
            entry.update(receipt_content=receipt, receipt_sha256=cfg.sha(folder / "receipt.json"))
            if tamper_scores == "decimal":
                entry["scores_content"]["A"] = 0.1
            lock["episodes"] = entries
        elif tamper_scores == "extra_episode_field":
            lock["episodes"][0]["episode"].append("unexpected")
        elif tamper_scores == "capture":
            del lock["content_version"]
        else:
            lock["preflight_content"]["unexpected"] = True
        # Write this constructed capture directly: the helper intentionally fills
        # missing producer headers for unrelated positive fixture tests.
        text = json.dumps(lock, allow_nan=False, indent=2)
        if tamper_scores == "decimal":
            text = text.replace('"A": 0.1,', '"A": 0.10000000000000001,')
        for filename in ("predictions.lock.json", "predictions.reference.json"):
            (root / filename).write_text(text)
        with pytest.raises(ValueError):
            composition.grader.main()
        assert protected_calls == []
    else:
        composition.grader.main()
        assert json.loads((out / "acceptance.json").read_text())["status"] == "graded"
