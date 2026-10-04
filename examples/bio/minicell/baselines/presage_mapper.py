"Port of the completed presage_mapper operator; run only through the explicit CLI."

import ast
import importlib.metadata
import json
import signal
import time
from pathlib import Path

from .common import (
    identities,
    launch,
    read,
    require,
    save,
    setup,
    sha,
    verify_cpu_packet,
    verify_files,
    verify_protocol,
)


def main(root, prior=None, gpu=None):
    ROOT = root
    PRIOR = prior
    setup(root, gpu)
    verify_cpu_packet(prior)
    verify_protocol(root)
    verify_files(
        root, {"official_conversion.py": identities()["cpu_packet"]["official_conversion.py"]}
    )
    started = time.monotonic()
    signal.alarm(7200)
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from tqdm import tqdm

    torch.set_num_threads(8)
    np.random.seed(0)
    torch.manual_seed(0)
    protocol = read(ROOT / "protocol.json")
    training = read(ROOT / "training/complete.json")
    require(training["status"] == "complete", "Frozen baseline contract violated")
    require(
        training["protocol_sha256"] == sha(ROOT / "protocol.json"),
        "Frozen baseline contract violated",
    )
    require(
        training["observed_test_responses_in_training_or_inference"] is False,
        "Frozen baseline contract violated",
    )
    gene_path = ROOT / "training/gene-predictions.pq"
    require(
        sha(gene_path) == training["gene_predictions_sha256"], "Frozen baseline contract violated"
    )
    prior_receipt = read(PRIOR / "input-receipt.json")
    for name in ["hallmark-train.pq", "official-axis.json"]:
        require(
            sha(PRIOR / name) == prior_receipt["prepared_sha256"][name],
            "Frozen baseline contract violated",
        )
    axes = read(PRIOR / "official-axis.json")
    y = pd.read_parquet(PRIOR / "hallmark-train.pq")
    gene = pd.read_parquet(gene_path)
    candidates, phenotypes = (protocol["candidate_ids"], protocol["phenotype_ids"])
    require(set(candidates).issubset(axes["eligible_perts"]), "Frozen baseline contract violated")
    features = sorted(set(gene.columns).intersection(axes["eligible_genes"]))
    require(set(features) == set(axes["eligible_genes"]), "Frozen baseline contract violated")
    train_ids = sorted(
        set(training["train_ids"]).intersection(axes["eligible_perts"]).intersection(y.index)
    )
    require(not set(candidates).intersection(train_ids), "Frozen baseline contract violated")
    require(not set(candidates).intersection(y.index), "Frozen baseline contract violated")
    x_train = gene.loc[train_ids, features]
    x_test = gene.loc[candidates, features]
    y = y.loc[train_ids, phenotypes]
    tree = ast.parse((ROOT / "official_conversion.py").read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fit_and_predict"
    )
    scope = {"pd": pd, "np": np, "RidgeCV": RidgeCV, "PCA": PCA, "tqdm": tqdm}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "official_conversion.py", "exec"), scope)
    out = ROOT / "mapped-predictions"
    out.mkdir(exist_ok=True)
    require(not (out / "complete.json").exists(), "Mapping already complete")
    ckpt = ROOT / "tabpfn-v2.5-regressor-v2.5_default.ckpt"
    require(
        sha(ckpt) == "6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8",
        "Frozen baseline contract violated",
    )
    report = {
        "status": "running",
        "protocol_sha256": sha(ROOT / "protocol.json"),
        "training_receipt_sha256": sha(ROOT / "training/complete.json"),
        "gene_predictions_sha256": sha(gene_path),
        "mapper_train_ids": train_ids,
        "features": features,
        "test_ids": candidates,
        "phenotype_ids": phenotypes,
        "observed_test_labels_used": False,
        "operator_sha256": sha(Path(__file__)),
        "official_converter_sha256": sha(ROOT / "official_conversion.py"),
        "outputs_sha256": {},
        "libraries": {
            k: importlib.metadata.version(k)
            for k in ["torch", "numpy", "pandas", "scikit-learn", "tabpfn", "tabpfn-common-utils"]
        },
        "tabpfn_checkpoint_sha256": sha(ckpt),
        "rng_seed": 0,
        "rng_note": (
            "Official converter leaves PCA RNG unspecified; this run fixes "
            "NumPy and torch seed 0 for reproducibility. TabPFN constructor "
            "defaults are unchanged."
        ),
    }
    for strategy, name in [("RidgeCV", "PRESAGE-RidgeCV"), ("tabpfn_100pcs", "PRESAGE-TabPFN")]:
        print(
            json.dumps(
                {
                    "stage": name,
                    "train": len(train_ids),
                    "genes": len(features),
                    "test": len(candidates),
                    "hallmarks": len(phenotypes),
                }
            ),
            flush=True,
        )
        save(out / "progress.json", {"stage": name, "updated_epoch": time.time()})
        result = scope["fit_and_predict"](x_train, y, x_test, strategy)
        require(
            result.index.is_unique and result.columns.is_unique, "Frozen baseline contract violated"
        )
        require(
            set(result.index) == set(candidates) and set(result.columns) == set(phenotypes),
            "Frozen baseline contract violated",
        )
        frame = (
            result.rename_axis(index="pert", columns="pheno")
            .stack(future_stack=True)
            .rename("hit_score")
            .reset_index()
        )
        require(
            len(frame) == 5000
            and np.isfinite(frame.hit_score).all()
            and (not frame.duplicated(["pert", "pheno"]).any()),
            "Frozen baseline contract violated",
        )
        path = out / (name + ".pq")
        frame.sort_values(["pert", "pheno"]).to_parquet(path, index=False)
        report["outputs_sha256"][path.name] = sha(path)
        save(out / "progress-receipt.json", report)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        physical_gpu=5,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    save(out / "complete.json", report)
    print(json.dumps({"status": "complete", "seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    launch(main, "presage_mapper")
