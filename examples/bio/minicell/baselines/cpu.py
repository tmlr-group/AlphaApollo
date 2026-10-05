"""Port of the completed cpu operator; run only through the explicit CLI."""

import ast
import importlib.metadata
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .common import (
    launch,
    read,
    require,
    save,
    setup,
    sha,
    verify_cpu_packet,
)


def official_function(HERE, filename, function_name):
    """Execute the pinned function unchanged, without unrelated dataset/cache imports."""
    path = HERE / filename
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    ]
    require(len(nodes) == 1, "Frozen baseline contract violated")
    namespace = {"np": np, "pd": pd, "RidgeCV": RidgeCV, "StandardScaler": StandardScaler}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function_name]


def main(root, prior=None, gpu=None):
    HERE = root
    resource = setup(root, gpu)
    require(prior is None, "CPU inputs must come from --root")
    verify_cpu_packet(root)
    start = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (32 * 1024**3, 32 * 1024**3))
    signal.alarm(7200)
    receipt = read(HERE / "input-receipt.json")
    protocol = read(HERE / "protocol.json")
    require(
        sha(HERE / "protocol.json") == receipt["protocol_sha256"],
        "Frozen baseline contract violated",
    )
    candidates, phenotypes = (protocol["candidate_ids"], protocol["phenotype_ids"])
    out = HERE / "fresh-predictions"
    out.mkdir(exist_ok=False)
    wide = pd.read_parquet(HERE / "gene-train.pq")
    y = pd.read_parquet(HERE / "hallmark-train.pq")
    embeddings = pd.read_parquet(HERE / "embeddings.pq")
    official_axis = read(HERE / "official-axis.json")
    require(not set(candidates).intersection(wide.index), "Frozen baseline contract violated")
    require(not set(candidates).intersection(y.index), "Frozen baseline contract violated")
    all_gene_train_ids = sorted(wide.index)
    gene_mean = wide.mean(axis=0)
    wide["split"] = "train"
    placeholders = pd.DataFrame(
        0.0, index=pd.Index(candidates, name="pert"), columns=wide.columns.drop("split")
    )
    placeholders["split"] = "test"
    wide = pd.concat([wide, placeholders]).sort_index()
    linear = official_function(HERE, "official_linear.py", "fit_and_predict")
    converter = official_function(HERE, "official_conversion.py", "fit_and_predict")
    print(
        json.dumps({"stage": "fit_genept_linear", "train": len(all_gene_train_ids), "test": 100}),
        flush=True,
    )
    predicted = linear(embeddings, wide)
    filtered = predicted[
        predicted.pert.isin(official_axis["eligible_perts"])
        & predicted.pheno.isin(official_axis["eligible_genes"])
    ]
    x = filtered.pivot(index="pert", columns="pheno", values="mean_diff_pred")
    splits = filtered[["pert", "split"]].drop_duplicates().set_index("pert")["split"]
    x_train = x.loc[splits[splits == "train"].index]
    x_test = x.loc[candidates]
    mapper_ids = sorted(set(x_train.index).intersection(y.index))
    require(not set(candidates).intersection(mapper_ids), "Frozen baseline contract violated")
    print(
        json.dumps(
            {
                "stage": "fit_hallmark_ridge",
                "training_rows": len(mapper_ids),
                "features": x_train.shape[1],
            }
        ),
        flush=True,
    )
    pathway = converter(x_train, y, x_test, "RidgeCV")
    exact_axis = pd.MultiIndex.from_product(
        [candidates, phenotypes], names=["pert", "pheno"]
    ).sort_values()

    def write_predictions(name, frame):
        require(
            frame.index.is_unique and frame.columns.is_unique, "Frozen baseline contract violated"
        )
        require(
            set(frame.index) == set(candidates) and set(frame.columns) == set(phenotypes),
            "Frozen baseline contract violated",
        )
        pred = (
            frame.rename_axis(index="pert", columns="pheno")
            .stack(future_stack=True)
            .rename("hit_score")
            .reindex(exact_axis)
            .reset_index()
        )
        require(
            len(pred) == 5000 and np.isfinite(pred.hit_score).all(),
            "Frozen baseline contract violated",
        )
        pred.to_parquet(out / f"{name}.pq", index=False)

    write_predictions("GenePT-Linear-RidgeCV", pathway)
    mean_train_ids = sorted(set(y.index).intersection(official_axis["eligible_perts"]))
    const_train = pd.DataFrame(
        0.0, index=pd.Index(mean_train_ids, name="pert"), columns=["constant"]
    )
    const_test = pd.DataFrame(0.0, index=x_test.index, columns=["constant"])
    write_predictions("Mean-constant", converter(const_train, y, const_test, "tabpfn_100pcs"))
    values = gene_mean.reindex(x.columns).to_numpy()
    mean_x_train = pd.DataFrame(
        np.tile(values, (len(mean_train_ids), 1)), index=const_train.index, columns=x.columns
    )
    mean_x_test = pd.DataFrame(np.tile(values, (100, 1)), index=x_test.index, columns=x.columns)
    write_predictions("Mean-RidgeCV", converter(mean_x_train, y, mean_x_test, "RidgeCV"))
    full_mean = pd.DataFrame(
        np.tile(y.mean(axis=0).to_numpy(), (100, 1)), index=x_test.index, columns=y.columns
    )
    write_predictions("Mean-full-TRAIN", full_mean)
    for seed in range(100):
        pred = exact_axis.to_frame(index=False)
        pred["hit_score"] = np.random.default_rng(seed).random(5000)
        pred.to_parquet(out / f"Random-{seed:03}.pq", index=False)
    training = {
        "gene_stage_train_ids": sorted(set(all_gene_train_ids).intersection(embeddings.index)),
        "gene_stage_feature_count": embeddings.shape[1],
        "gene_stage_target_count": len(wide.columns) - 1,
        "gene_stage_recipe": (
            "Official GenePT RidgeCV alphas(0.01,0.1,1,10); StandardScaler of "
            "TRAIN gene targets; inverse transform predictions."
        ),
        "hallmark_mapper_train_ids": mapper_ids,
        "hallmark_mapper_feature_count": x_train.shape[1],
        "hallmark_mapper_recipe": (
            "Official default RidgeCV on predicted TRAIN gene effects; no input StandardScaler."
        ),
        "mean_official_train_ids": mean_train_ids,
        "mean_full_train_ids": sorted(y.index),
        "random_seeds": list(range(100)),
        "test_response_access": "none; packet contains zero observed TEST response values",
    }
    for key, values in training.items():
        if key.endswith("_ids"):
            require(not set(values).intersection(candidates), "Frozen baseline contract violated")
    report = {
        "status": "complete",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha(HERE / "protocol.json"),
        "gpu_used": False,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "memory_limit_bytes": 32 * 1024**3,
        "wall_limit_seconds": 7200,
        "elapsed_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "training": training,
        "observed_test_labels_used": False,
        "operator_sha256": sha(Path(__file__)),
        "input_receipt_sha256": sha(HERE / "input-receipt.json"),
        "libraries": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]
        },
        "outputs_sha256": {p.name: sha(p) for p in sorted(out.glob("*.pq"))},
        "numerical_functions": (
            "Unmodified named functions extracted by AST from pinned official "
            "files; unrelated cache imports omitted."
        ),
    }
    save(out / "report.json", report)
    print(
        json.dumps(
            {
                "status": "complete",
                "elapsed_seconds": report["elapsed_seconds"],
                "outputs": len(report["outputs_sha256"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    launch(main, "cpu")
