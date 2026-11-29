"""Re-score pinned completed baselines; never fit a model or alter predictions."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from ..assets import frozen, read, require, sha
from .common import save


def validate_predictions(frame):
    config = frozen()
    require(set(frame.columns) == {"pert", "pheno", "hit_score"}, "Unexpected prediction columns")
    require(
        len(frame) == 5000 and not frame.duplicated(["pert", "pheno"]).any(),
        "Missing or duplicate pairs",
    )
    require(np.isfinite(frame.hit_score).all(), "Nonfinite scores")
    axis = pd.MultiIndex.from_product(
        [config["candidate_ids"], config["phenotype_ids"]], names=["pert", "pheno"]
    ).sort_values()
    indexed = frame.set_index(["pert", "pheno"])
    require(indexed.index.sort_values().equals(axis), "Mini_Cell axis mismatch")
    return indexed.loc[axis].reset_index()


def grade(predictions, evaluator, truth, output):
    require(not output.exists(), "Output already exists")
    catalog = read(Path(__file__).with_name("predictions.json"))
    # Check every prediction before reading the private labels.
    frames = {}
    for name, entry in catalog.items():
        path = predictions / name
        require(sha(path) == entry["sha256"], "Prediction hash mismatch: " + name)
        frames[name] = validate_predictions(pd.read_parquet(path))
    config = frozen()
    require(sha(evaluator) == config["native_evaluator_sha256"], "Evaluator changed")
    require(sha(truth) == config["truth_sha256"], "Truth source changed")
    spec = importlib.util.spec_from_file_location("minicell_baseline_native", evaluator)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    axis = frames[next(iter(frames))][["pert", "pheno"]]
    observed = pd.read_parquet(truth, filters=[("split-1", "=", "test")]).rename(
        columns={"mean_diff": "effect"}
    )
    observed = axis.merge(observed, on=["pert", "pheno"], how="left", validate="one_to_one")
    require(np.isfinite(observed.effect).all(), "Missing truth")
    labels = native.insert_rank_hits(observed, top_frac=0.02, ascending=False)[
        ["pert", "pheno", "hit"]
    ]
    require((labels.groupby("pheno").hit.sum() == 2).all(), "Expected two hits")
    output.mkdir(parents=True)
    scores = []
    for name, frame in frames.items():
        budget = native.evaluate_hit_prioritization(frame, labels, [0.05])
        fdr = native.evaluate_hit_simulation(frame, labels, [0.2], tie_n_mc_samples=100, seed=0)
        require(len(budget) == len(fdr) == 50, "Incomplete grade")
        budget.to_csv(output / (name + "-budget.csv"), index=False)
        fdr.to_csv(output / (name + "-fdr.csv"), index=False)
        scores.append(
            {
                "method": catalog[name]["method"],
                "file": name,
                "budget": float(budget.recall.mean()),
                "fdr": float(fdr.recall.mean()),
            }
        )
    result = (
        pd.DataFrame(scores)
        .groupby("method", sort=True)
        .agg(budget=("budget", "mean"), fdr=("fdr", "mean"), repeats=("file", "count"))
        .reset_index()
    )
    require(
        len(result) == 7 and result.set_index("method").loc["Random-100", "repeats"] == 100,
        "Incomplete method groups",
    )
    report = {
        "status": "complete",
        "prediction_files": len(frames),
        "results": result.to_dict("records"),
        "new_training_runs": 0,
    }
    save(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "evaluator", "truth", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    import json

    print(json.dumps(grade(args.predictions, args.evaluator, args.truth, args.output), indent=2))


if __name__ == "__main__":
    main()
