"Port of the completed linear_tabpfn operator; run only through the explicit CLI."

import ast
import os
import signal
import time
from pathlib import Path

from .common import launch, read, require, save, setup, sha, verify_checkpoint, verify_cpu_packet


def main(root, prior=None, gpu=None):
    ROOT = root
    PRIOR = prior
    setup(root, gpu)
    verify_cpu_packet(prior)
    require(not (ROOT / "linear-complete.json").exists(), "Already complete")
    verify_checkpoint(ROOT)
    started = time.time()
    signal.alarm(7200)
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from tqdm import tqdm

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    require(
        sha(PRIOR / "protocol.json")
        == "5f2aa405a91b854c60ae8983694deb1bb4c79bb6475d0abb34d6edf658da25a8",
        "Frozen baseline contract violated",
    )
    cfg = read(PRIOR / "protocol.json")
    ids = cfg["candidate_ids"]
    phenos = cfg["phenotype_ids"]
    scope = dict(np=np, pd=pd, RidgeCV=RidgeCV, StandardScaler=StandardScaler, PCA=PCA, tqdm=tqdm)

    def function(name):
        node = next(
            n
            for n in ast.parse((PRIOR / name).read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "fit_and_predict"
        )
        ns = dict(scope)
        exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), ns)
        return ns["fit_and_predict"]

    y = pd.read_parquet(PRIOR / "hallmark-train.pq")
    wide = pd.read_parquet(PRIOR / "gene-train.pq")
    emb = pd.read_parquet(PRIOR / "embeddings.pq")
    require(
        not set(ids) & set(wide.index) and (not set(ids) & set(y.index)),
        "Frozen baseline contract violated",
    )
    wide["split"] = "train"
    zero = pd.DataFrame(0.0, index=pd.Index(ids, name="pert"), columns=wide.columns.drop("split"))
    zero["split"] = "test"
    wide = pd.concat([wide, zero]).sort_index()
    gene = function("official_linear.py")(emb, wide)
    axes = read(PRIOR / "official-axis.json")
    f = gene[gene.pert.isin(axes["eligible_perts"]) & gene.pheno.isin(axes["eligible_genes"])]
    x = f.pivot(index="pert", columns="pheno", values="mean_diff_pred")
    splits = f[["pert", "split"]].drop_duplicates().set_index("pert")["split"]
    tr = x.loc[splits[splits == "train"].index]
    te = x.loc[ids]
    mapper = function("official_conversion.py")
    ridge = mapper(tr, y, te, "RidgeCV").loc[ids, phenos]
    old = (
        pd.read_parquet(PRIOR / "fresh-predictions/GenePT-Linear-RidgeCV.pq")
        .pivot(index="pert", columns="pheno", values="hit_score")
        .loc[ids, phenos]
    )
    error = float(np.max(np.abs(ridge.to_numpy() - old.to_numpy())))
    np.testing.assert_allclose(ridge, old, rtol=1e-07, atol=1e-09)
    x.to_parquet(ROOT / "genept-gene-predictions.pq")
    save(
        ROOT / "status.json",
        {
            "stage": "TabPFN 50 Hallmarks",
            "started_epoch": started,
            "ridge_parity_max_abs": error,
            "observed_test_labels_used": False,
        },
    )
    print("TabPFN 50 Hallmarks", flush=True)
    result = mapper(tr, y, te, "tabpfn_100pcs").loc[ids, phenos]
    frame = (
        result.rename_axis(index="pert", columns="pheno")
        .stack(future_stack=True)
        .rename("hit_score")
        .reset_index()
    )
    require(
        len(frame) == 5000
        and (not frame.duplicated(["pert", "pheno"]).any())
        and np.isfinite(frame.hit_score).all(),
        "Frozen baseline contract violated",
    )
    out = ROOT / "GenePT-Linear-TabPFN.pq"
    frame.to_parquet(out, index=False)
    import importlib.metadata

    save(
        ROOT / "linear-complete.json",
        {
            "status": "complete",
            "started_epoch": started,
            "ended_epoch": time.time(),
            "output_sha256": sha(out),
            "protocol_sha256": sha(PRIOR / "protocol.json"),
            "operator_sha256": sha(Path(__file__)),
            "input_receipt_sha256": sha(PRIOR / "input-receipt.json"),
            "mapper_train_ids": sorted(set(tr.index) & set(y.index)),
            "gene_ids": list(tr.columns),
            "candidate_ids": ids,
            "phenotype_ids": phenos,
            "observed_test_labels_used": False,
            "ridge_parity_max_abs": error,
            "physical_gpu": gpu,
            "rng_seed": 0,
            "versions": {
                n: importlib.metadata.version(n)
                for n in ("numpy", "scikit-learn", "torch", "tabpfn")
            },
            "checkpoint_sha256": sha(
                Path(os.environ["TABPFN_MODEL_CACHE_DIR"])
                / "tabpfn-v2.5-regressor-v2.5_default.ckpt"
            ),
        },
    )


if __name__ == "__main__":
    launch(main, "linear_tabpfn")
