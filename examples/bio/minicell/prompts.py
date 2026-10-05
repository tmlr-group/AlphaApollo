"""Build the official score prompt with the frozen Mini_Cell scope paragraph."""

from pathlib import Path

import numpy as np

from .assets import frozen, require

ADDITION = (
    "The cell line is K562, and the experimental perturbations are CRISPRi gene knockdowns. "
    "The test set is the fixed Mini_Cell subset of 100 perturbations; for this test set, "
    "the top 2% criterion applies within the listed 100 test genes. "
    "The training examples below are a separate reference set.\n\n"
)


def build_prompt(train, pheno):
    """Accept only TRAIN rows for one Hallmark; never accept a TEST effect table.

    Columns: pert, pheno, mean_diff, split-1. Preserve source row order so that
    pandas' historical default tie sorting produces the same prompt bytes.
    """
    config = frozen()
    require(pheno in config["phenotype_ids"], "Unknown Hallmark")
    require(
        set(train.columns) >= {"pert", "pheno", "mean_diff", "split-1"}, "Missing TRAIN columns"
    )
    require(len(train) == 1353 and train.pert.nunique() == 1353, "Expected 1353 unique TRAIN genes")
    require(
        set(train["split-1"]) == {"train"} and set(train.pheno) == {pheno},
        "Not TRAIN-only for this Hallmark",
    )
    require(not set(train.pert) & set(config["candidate_ids"]), "TRAIN overlaps Mini_Cell")
    require(np.isfinite(train.mean_diff).all(), "Nonfinite TRAIN effects")
    # Same top-2% threshold and boundary ties as the pinned insert_rank_hits.
    threshold = train.mean_diff.nlargest(max(1, int(0.02 * len(train)))).min()
    rows = ["gene,effect_size,is_hit"]
    for row in train.sort_values("mean_diff", ascending=False).itertuples():
        rows.append(f"{row.pert},{row.mean_diff:.4f},{int(row.mean_diff >= threshold)}")
    template = Path(__file__).with_name("score.txt").read_text(encoding="utf-8")
    original = template.format(
        pheno_name=pheno.replace("_", " ").title(),
        hit_frac_pct=2,
        hit_dir="activating",
        n_train=len(train),
        train_table="\n".join(rows),
        n_test=100,
        test_list="\n".join(config["candidate_ids"]),
    )
    first, rest = original.split("\n\n", 1)
    return first + "\n\n" + ADDITION + rest


def direct_request(prompt):
    return {
        "model": "gpt-6-astra",
        "store": False,
        "stream": True,
        "instructions": "You are a helpful assistant.",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        "reasoning": {"effort": "medium"},
        "tool_choice": "none",
        "parallel_tool_calls": False,
    }


def scores_valid(rows, ids):
    require(
        len(rows) == 100 and [r["gene"] for r in rows] == ids, "Expected 100 scores in frozen order"
    )
    require(
        all(
            type(r["hit_score"]) in (int, float)
            and np.isfinite(r["hit_score"])
            and 0 <= r["hit_score"] <= 100
            for r in rows
        ),
        "Invalid hit score",
    )
    return rows
