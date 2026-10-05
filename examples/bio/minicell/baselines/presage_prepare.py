"Port of the completed presage_prepare operator; run only through the explicit CLI."

import ast
import gc
import gzip
import json
import tarfile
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
    verify_presage_sources,
)


def main(root, prior=None, gpu=None):
    ROOT = root
    PRIOR = prior
    resource = setup(root, gpu)
    verify_presage_sources(root)
    verify_cpu_packet(prior)
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (96 * 1024**3, 96 * 1024**3))
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from scipy import sparse

    model_root = ROOT / "PRESAGE"
    prior = model_root / "sample_files/prior_files/sample.knowledge_experimental_v2.txt"
    expected = {
        line.strip().removeprefix("./") for line in prior.read_text().splitlines() if line.strip()
    }
    extracted = set()
    cache_receipt = read(ROOT / "cache.tar.gz.receipt.json")
    require(
        cache_receipt["sha256"] == identities()["cache.tar.gz_sha256"], "Cache identity changed"
    )
    require(cache_receipt["status"] == "verified", "Frozen baseline contract violated")
    require(
        sha(ROOT / "cache.tar.gz") == cache_receipt["sha256"], "Frozen baseline contract violated"
    )
    with tarfile.open(ROOT / "cache.tar.gz", "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name in expected or name in [
                "cache/configs/singles_config.json",
                "cache/configs/singles_config.json.gz",
            ]:
                require(member.isfile(), "Frozen baseline contract violated")
                content = archive.extractfile(member).read()
                if name.startswith("cache/configs/"):
                    if name.endswith(".gz"):
                        content = gzip.decompress(content)
                    target = model_root / "configs/singles_config.json"
                else:
                    target = model_root / name
                    extracted.add(name)
                require(
                    target.resolve().is_relative_to(model_root.resolve()),
                    "Archive path escapes model root",
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    require(extracted == expected, sorted(expected - extracted))
    require(
        (model_root / "configs/singles_config.json").exists(), "Frozen baseline contract violated"
    )
    save(
        ROOT / "knowledge-inputs.json", {name: sha(model_root / name) for name in sorted(expected)}
    )
    print(
        json.dumps(
            {
                "stage": "knowledge_assets_verified",
                "embeddings": len(extracted),
                "config": read(model_root / "configs/singles_config.json"),
            }
        ),
        flush=True,
    )
    raw_path = ROOT / "K562_essential_raw_singlecell_01.h5ad"
    raw_receipt = read(ROOT / (raw_path.name + ".receipt.json"))
    require(
        raw_receipt["sha256"] == identities()["K562_essential_raw_singlecell_01.h5ad_sha256"],
        "Raw identity changed",
    )
    require(
        raw_receipt["status"] == "verified" and sha(raw_path) == raw_receipt["sha256"],
        "Frozen baseline contract violated",
    )
    protocol = read(ROOT / "protocol.json")
    splits = read(ROOT / "official-splits.json")
    metadata = read(ROOT / "reference-metadata.json")
    print(json.dumps({"stage": "loading_exact_raw_k562"}), flush=True)
    data = ad.read_h5ad(raw_path)
    data.X = sparse.csr_matrix(data.X)
    tree = ast.parse((ROOT / "official_preprocess.py").read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_raw_adata"
    )
    namespace = {"sc": sc}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "official_preprocess.py", "exec"),
        namespace,
    )
    data = namespace["preprocess_raw_adata"](data, filtered_genes=None)
    print(
        json.dumps({"stage": "official_preprocessing_complete", "shape": list(data.shape)}),
        flush=True,
    )
    gene_names = data.var["gene_name"].astype(str).to_numpy()
    require(
        set(gene_names) == set(metadata["gene_names"]),
        "Published feature axis differs after preprocessing",
    )
    perts = data.obs["gene"].astype(str).replace({"non-targeting": "control"}).to_numpy()
    full_perturbation_order = list(pd.unique(perts))
    counts = pd.Series(perts).value_counts()
    checked_ids = splits["train"] + splits["val"] + ["control"]
    count_errors = {
        p: [int(counts.get(p, 0)), metadata["cell_counts"].get("ctrl" if p == "control" else p)]
        for p in checked_ids
        if int(counts.get(p, 0)) != metadata["cell_counts"].get("ctrl" if p == "control" else p)
    }
    require(not count_errors, count_errors)
    keep = np.isin(perts, checked_ids)
    data = data[keep].copy()
    perts = perts[keep]
    require(
        not set(perts).intersection(protocol["candidate_ids"]), "Frozen baseline contract violated"
    )
    unique_genes = ~pd.Index(gene_names).duplicated(keep=False)
    dense = data[:, unique_genes].X.toarray()
    frame = pd.DataFrame(dense, index=perts, columns=gene_names[unique_genes])
    means = frame.groupby(level=0).mean()
    delta = means - means.loc["control"]
    references = [("train", PRIOR / "gene-train.pq"), ("val", ROOT / "gene-val-reference.pq")]
    checks = {}
    for label, path in references:
        expected_frame = pd.read_parquet(path)
        expected_frame.index = expected_frame.index.astype(str).str.replace(
            "^ctrl$", "control", regex=True
        )
        expected_frame.columns = expected_frame.columns.astype(str)
        observed = delta.loc[expected_frame.index, expected_frame.columns].to_numpy()
        expected_values = expected_frame.to_numpy()
        max_diff = float(np.abs(observed - expected_values).max())
        np.testing.assert_allclose(observed, expected_values, rtol=1e-05, atol=2e-05)
        checks[label] = {
            "perturbations": len(expected_frame),
            "genes": expected_frame.shape[1],
            "max_absolute_difference": max_diff,
            "reference_sha256": sha(path),
        }
    del dense, frame, means, delta
    gc.collect()
    data.var.index = pd.Index(gene_names, name="gene_name")
    data.var_names_make_unique()
    data.var["measured_gene"] = True
    data.var["gene_name"] = data.var.index
    missing = [p for p in full_perturbation_order if p not in set(data.var_names)]
    variables = pd.concat(
        [
            data.var[["gene_name", "measured_gene"]],
            pd.DataFrame({"gene_name": missing, "measured_gene": False}, index=missing),
        ]
    )
    observations = pd.DataFrame(
        {"perturbation": perts, "nperts": np.where(perts == "control", 0, 1)},
        index=data.obs_names.astype(str),
    )
    matrix = sparse.hstack(
        [data.X, sparse.csr_matrix((len(perts), len(missing)), dtype=np.float32)], format="csr"
    ).astype(np.float32)
    frozen = ad.AnnData(X=matrix, obs=observations, var=variables)
    output = ROOT / "prepared"
    output.mkdir(exist_ok=False)
    frozen.write_h5ad(output / "train-val.h5ad")
    save(
        output / "splits.json",
        {"train": splits["train"], "val": splits["val"], "test": protocol["candidate_ids"]},
    )
    save(
        output / "gene-axis.json",
        {
            "genes": list(frozen.var_names),
            "measured": frozen.var.measured_gene.tolist(),
            "full_benchmark_perturbation_ids": full_perturbation_order,
        },
    )
    receipt = {
        "status": "verified",
        "protocol_sha256": sha(ROOT / "protocol.json"),
        "operator_sha256": sha(Path(__file__)),
        "prepared_sha256": {p.name: sha(p) for p in output.iterdir() if p.is_file()},
        "raw_sha256": raw_receipt["sha256"],
        "cache_sha256": cache_receipt["sha256"],
        "shape": list(frozen.shape),
        "train_perturbations": len(splits["train"]),
        "val_perturbations": len(splits["val"]),
        "test_observed_cells_in_model_input": 0,
        "published_train_val_gene_effect_checks": checks,
        "feature_panel": (
            "Official full-benchmark HVG preprocessing, verified against the "
            "previously published gene axis. Model fitting and model-derived "
            "PCA use TRAIN only; validation uses VAL only."
        ),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    save(output / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    launch(main, "presage_prepare")
