"""Grade sealed historical predictions. This module alone reads TEST effects."""

import importlib.util

import numpy as np
import pandas as pd

from .assets import frozen, read, require, sealed_episodes, sha, verify_assets
from .prompts import scores_valid


def prediction_frames(root, episodes):
    config = frozen()
    axis = pd.MultiIndex.from_product(
        [config["candidate_ids"], config["phenotype_ids"]], names=["pert", "pheno"]
    ).sort_values()
    verify_assets(root, ["assets/priors.json"])
    frames = {}
    for arm in config["arms"]:
        subset = [e for e in episodes if e["arm"] == arm]
        require(
            len(subset) == 50 and {e["pheno"] for e in subset} == set(config["phenotype_ids"]),
            "Incomplete arm",
        )
        frames[arm] = [
            {"pert": r["gene"], "pheno": e["pheno"], "hit_score": r["hit_score"]}
            for e in subset
            for r in scores_valid(e["scores"], config["candidate_ids"])
        ]
        if arm != "R":
            for e in subset:
                require(
                    [r["gene"] for r in e["state_only_scores"]] == config["candidate_ids"],
                    "STATE axis mismatch",
                )
                require(
                    sum(r["target_cells"] for r in e["state_only_scores"]) == 960,
                    "STATE cell budget mismatch",
                )
            frames[arm + "-same-evidence-STATE"] = [
                {"pert": r["gene"], "pheno": e["pheno"], "hit_score": r["predicted_effect"]}
                for e in subset
                for r in e["state_only_scores"]
            ]
    priors = read(root / "assets/priors.json")
    require(set(priors) == set(config["phenotype_ids"]), "Incomplete priors")
    frames["Astra-prior"] = [
        {"pert": r["gene"], "pheno": pheno, "hit_score": r["hit_score"]}
        for pheno, rows in priors.items()
        for r in scores_valid(rows, config["candidate_ids"])
    ]
    for name, rows in frames.items():
        frame = pd.DataFrame(rows)
        require(
            len(frame) == 5000 and not frame.duplicated(["pert", "pheno"]).any(),
            "Invalid prediction pairs",
        )
        require(np.isfinite(frame.hit_score).all(), "Nonfinite predictions")
        indexed = frame.set_index(["pert", "pheno"])
        require(indexed.index.sort_values().equals(axis), "Prediction axis mismatch")
        frames[name] = indexed.loc[axis].reset_index()
    return frames, axis


def grade(root, evaluator, truth, output):
    # Validate predictions and pinned executable code BEFORE opening TEST labels.
    episodes = sealed_episodes(root)
    frames, axis = prediction_frames(root, episodes)
    config = frozen()
    require(sha(evaluator) == config["native_evaluator_sha256"], "Evaluator hash mismatch")
    require(sha(truth) == config["truth_sha256"], "Truth source hash mismatch")
    spec = importlib.util.spec_from_file_location("minicell_native_grader", evaluator)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    values = pd.read_parquet(truth, filters=[("split-1", "=", "test")])
    values = (
        values.set_index(["pert", "pheno"])
        .loc[axis]
        .reset_index()
        .rename(columns={"mean_diff": "effect"})
    )
    labels = native.insert_rank_hits(values, top_frac=0.02, ascending=False)[
        ["pert", "pheno", "hit"]
    ]
    require(
        (labels.groupby("pheno").hit.sum() == 2).all(),
        "Frozen truth must have two hits per Hallmark",
    )
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for name, frame in frames.items():
        budget = native.evaluate_hit_prioritization(frame, labels, [0.05])
        fdr = native.evaluate_hit_simulation(frame, labels, [0.2], tie_n_mc_samples=100, seed=0)
        require(len(budget) == len(fdr) == 50, "Incomplete grade")
        frame.to_parquet(output / (name + "-predictions.pq"), index=False)
        budget.to_csv(output / (name + "-budget.csv"), index=False)
        fdr.to_csv(output / (name + "-fdr.csv"), index=False)
        results.append(
            {
                "method": name,
                "recall_at_budget": float(budget.recall.mean()),
                "recall_at_fdr": float(fdr.recall.mean()),
            }
        )
    report = {
        "status": "complete",
        "results": results,
        "complete_sha256": sha(root / "collected/complete.json"),
    }
    import json

    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
