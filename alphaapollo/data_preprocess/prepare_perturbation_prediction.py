"""Prepare OpenProblems perturbation prediction data for AlphaApollo evolution.

The original AlphaApollo preprocessing scripts normalize a dataset into a
parquet file where each row is one problem and `env_kwargs` carries the fields
used by the environment.  This task is different from math datasets because the
large objects are AnnData matrices, so the parquet row stores validated file
paths and compact metadata instead of embedding the matrices.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import anndata as ad
import numpy as np
import pandas as pd

try:
    from verl.utils.hdfs_io import copy, makedirs
except Exception:  # pragma: no cover - HDFS is optional for this task.
    copy = None
    makedirs = None


ABILITY = "perturbation_prediction"
DATA_SOURCE = "openproblems/perturbation_prediction"
DEFAULT_LAYER = "clipped_sign_log10_pval"

LOG = logging.getLogger(__name__)


def _abs(path: Path) -> str:
    return str(path.expanduser().resolve())


def _file_info(path: Path) -> Dict[str, Any]:
    return {
        "path": _abs(path),
        "size_bytes": path.stat().st_size,
        "size_mib": round(path.stat().st_size / 1024 / 1024, 4),
    }


def _value_counts(series: pd.Series) -> Dict[str, int]:
    counts = series.value_counts(dropna=False)
    return {str(k): int(v) for k, v in counts.items()}


def _target_stats(adata: ad.AnnData, layer: str) -> Dict[str, Any]:
    matrix = np.asarray(adata.layers[layer], dtype=np.float64)
    finite = np.isfinite(matrix)
    values = matrix[finite]
    quantile_points = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    quantiles = np.quantile(values, quantile_points).tolist()
    return {
        "dtype": str(matrix.dtype),
        "finite_fraction": float(finite.mean()),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "quantiles": {
            str(q): float(v) for q, v in zip(quantile_points, quantiles)
        },
    }


def _strip_debug_payload(adata: ad.AnnData) -> None:
    """Remove large fields that are not needed for the prediction task subset."""
    for key in ["single_cell_obs"]:
        if key in adata.uns:
            del adata.uns[key]


def _validate_required_files(data_dir: Path) -> Tuple[Path, Path, Path]:
    train_h5ad = data_dir / "de_train.h5ad"
    test_h5ad = data_dir / "de_test.h5ad"
    id_map_csv = data_dir / "id_map.csv"
    missing = [str(p) for p in (train_h5ad, test_h5ad, id_map_csv) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required OpenProblems files: {missing}")
    return train_h5ad, test_h5ad, id_map_csv


def validate_dataset(
    train: ad.AnnData,
    test: ad.AnnData,
    id_map: pd.DataFrame,
    *,
    layer: str,
) -> Dict[str, Any]:
    if layer not in train.layers:
        raise ValueError(f"Layer {layer!r} not found in train layers: {list(train.layers.keys())}")
    if layer not in test.layers:
        raise ValueError(f"Layer {layer!r} not found in test layers: {list(test.layers.keys())}")
    if train.n_vars != test.n_vars:
        raise ValueError(f"Train/test gene counts differ: {train.n_vars} vs {test.n_vars}")
    if list(train.var_names) != list(test.var_names):
        raise ValueError("Train/test gene order differs; prediction columns would be ambiguous.")

    required_id_cols = {"id", "cell_type", "sm_name"}
    missing_cols = sorted(required_id_cols - set(id_map.columns))
    if missing_cols:
        raise ValueError(f"id_map.csv missing required columns: {missing_cols}")
    if len(id_map) != test.n_obs:
        raise ValueError(f"id_map rows ({len(id_map)}) != de_test rows ({test.n_obs})")

    id_pairs = id_map[["cell_type", "sm_name"]].reset_index(drop=True)
    test_pairs = test.obs[["cell_type", "sm_name"]].reset_index(drop=True)
    id_map_aligned = bool((id_pairs == test_pairs).all().all())
    if not id_map_aligned:
        raise ValueError("id_map order does not align with de_test.obs cell_type/sm_name order.")

    train_pairs = set(map(tuple, train.obs[["cell_type", "sm_name"]].to_numpy()))
    test_pairs_set = set(map(tuple, id_map[["cell_type", "sm_name"]].to_numpy()))
    train_compounds = set(map(str, train.obs["sm_name"].unique()))
    test_compounds = set(map(str, id_map["sm_name"].unique()))
    train_cell_types = set(map(str, train.obs["cell_type"].unique()))
    test_cell_types = set(map(str, id_map["cell_type"].unique()))

    return {
        "id_map_aligned_to_de_test": id_map_aligned,
        "train_pair_count": len(train_pairs),
        "test_pair_count": len(test_pairs_set),
        "train_test_pair_overlap": len(train_pairs & test_pairs_set),
        "test_compounds_missing_from_train": sorted(test_compounds - train_compounds),
        "test_cell_types_missing_from_train": sorted(test_cell_types - train_cell_types),
    }


def build_summary(
    data_dir: Path,
    train_h5ad: Path,
    test_h5ad: Path,
    id_map_csv: Path,
    train: ad.AnnData,
    test: ad.AnnData,
    id_map: pd.DataFrame,
    *,
    layer: str,
) -> Dict[str, Any]:
    validation = validate_dataset(train, test, id_map, layer=layer)
    train_obs = train.obs.copy()

    return {
        "data_source": DATA_SOURCE,
        "data_dir": _abs(data_dir),
        "target_layer": layer,
        "prediction_layer": "prediction",
        "files": {
            "de_train_h5ad": _file_info(train_h5ad),
            "de_test_h5ad": _file_info(test_h5ad),
            "id_map_csv": _file_info(id_map_csv),
        },
        "shapes": {
            "train": [int(train.n_obs), int(train.n_vars)],
            "test": [int(test.n_obs), int(test.n_vars)],
            "id_map": [int(id_map.shape[0]), int(id_map.shape[1])],
        },
        "obs_columns": {
            "train": list(map(str, train.obs.columns)),
        },
        "var_columns": {
            "train": list(map(str, train.var.columns)),
        },
        "layers": {
            "train": list(map(str, train.layers.keys())),
        },
        "genes": {
            "count": int(train.n_vars),
            "first_20": list(map(str, train.var_names[:20])),
        },
        "train_obs": {
            "cell_type_counts": _value_counts(train_obs["cell_type"]),
            "split_counts": _value_counts(train_obs["split"]),
            "control_counts": _value_counts(train_obs["control"]),
            "unique_cell_types": sorted(map(str, train_obs["cell_type"].unique())),
            "unique_compounds": int(train_obs["sm_name"].nunique()),
            "smiles_missing": int(train_obs["SMILES"].isna().sum()),
        },
        "id_map": {
            "columns": list(map(str, id_map.columns)),
            "head": id_map.head(10).to_dict(orient="records"),
            "unique_cell_types": sorted(map(str, id_map["cell_type"].unique())),
            "unique_compounds": int(id_map["sm_name"].nunique()),
            "id_min": int(id_map["id"].min()),
            "id_max": int(id_map["id"].max()),
        },
        "target_stats": {
            "train": _target_stats(train, layer),
        },
        "validation": validation,
        "visibility": {
            "policy_visible": True,
            "contains_test_labels_or_test_target_stats": False,
            "note": "This summary is safe to show to the policy agent. de_test.h5ad remains checker-only.",
        },
    }


def build_checker_summary(
    test: ad.AnnData,
    *,
    layer: str,
    public_summary_path: Path,
) -> Dict[str, Any]:
    """Build checker-only metadata that may include hidden test target stats."""
    test_obs = test.obs.copy()
    return {
        "data_source": DATA_SOURCE,
        "target_layer": layer,
        "public_summary_path": _abs(public_summary_path),
        "test_obs": {
            "cell_type_counts": _value_counts(test_obs["cell_type"]),
            "split_counts": _value_counts(test_obs["split"]),
            "control_counts": _value_counts(test_obs["control"]),
            "unique_cell_types": sorted(map(str, test_obs["cell_type"].unique())),
            "unique_compounds": int(test_obs["sm_name"].nunique()),
        },
        "target_stats": {
            "test": _target_stats(test, layer),
        },
        "visibility": {
            "policy_visible": False,
            "contains_test_labels_or_test_target_stats": True,
            "note": "Checker-only diagnostic metadata. Do not expose this file to policy code.",
        },
    }


def write_debug_subset(
    output_dir: Path,
    train: ad.AnnData,
    test: ad.AnnData,
    id_map: pd.DataFrame,
    *,
    n_test_rows: int,
    n_genes: int,
    max_train_rows: int,
) -> Dict[str, Any]:
    debug_dir = output_dir / "debug_subset"
    debug_dir.mkdir(parents=True, exist_ok=True)

    gene_n = min(max(1, n_genes), train.n_vars)
    test_n = min(max(1, n_test_rows), test.n_obs)
    train_n = train.n_obs if max_train_rows <= 0 else min(max_train_rows, train.n_obs)

    train_subset = train[:train_n, :gene_n].copy()
    test_subset = test[:test_n, :gene_n].copy()
    id_subset = id_map.iloc[:test_n].copy()
    _strip_debug_payload(train_subset)
    _strip_debug_payload(test_subset)

    train_subset_path = debug_dir / "de_train.h5ad"
    test_subset_path = debug_dir / "de_test.h5ad"
    id_subset_path = debug_dir / "id_map.csv"

    train_subset.write_h5ad(train_subset_path)
    test_subset.write_h5ad(test_subset_path)
    id_subset.to_csv(id_subset_path, index=False)

    return {
        "debug_dir": _abs(debug_dir),
        "train_h5ad": _abs(train_subset_path),
        "test_h5ad": _abs(test_subset_path),
        "id_map_csv": _abs(id_subset_path),
        "train_shape": [int(train_subset.n_obs), int(train_subset.n_vars)],
        "test_shape": [int(test_subset.n_obs), int(test_subset.n_vars)],
        "id_map_shape": [int(id_subset.shape[0]), int(id_subset.shape[1])],
    }


def build_question(summary: Dict[str, Any], *, use_debug: bool = False) -> str:
    shape_key = "debug subset" if use_debug else "full benchmark"
    test_rows = summary["shapes"]["test"][0]
    genes = summary["shapes"]["test"][1]
    return (
        "OpenProblems Perturbation Prediction task. "
        f"Use de_train.h5ad and id_map.csv to predict {test_rows} unseen "
        f"cell_type-compound combinations for {genes} genes on the {shape_key}. "
        f"The target layer is {summary['target_layer']!r}; output an AnnData file "
        "with layers['prediction'] aligned to id_map row order and training gene order. "
        "Do not read de_test.h5ad in policy code; it is reserved for the checker."
    )


def build_record(
    *,
    split: str,
    index: int,
    data_dir: Path,
    train_h5ad: Path,
    test_h5ad: Path,
    id_map_csv: Path,
    summary_path: Path,
    output_dir: Path,
    summary: Dict[str, Any],
    use_debug: bool,
) -> Dict[str, Any]:
    question = build_question(summary, use_debug=use_debug)
    env_kwargs = {
        "question": question,
        "ground_truth": "",
        "gt_traj": "",
        "data_source": DATA_SOURCE,
        "data_dir": _abs(data_dir),
        "train_h5ad": _abs(train_h5ad),
        "test_h5ad": _abs(test_h5ad),
        "id_map_csv": _abs(id_map_csv),
        "dataset_summary_path": _abs(summary_path),
        "output_dir": _abs(output_dir),
        "target_layer": summary["target_layer"],
        "prediction_layer": summary["prediction_layer"],
        "use_debug": use_debug,
        "n_train_obs": int(summary["shapes"]["train"][0]),
        "n_test_obs": int(summary["shapes"]["test"][0]),
        "n_genes": int(summary["shapes"]["test"][1]),
    }
    extra_info = {
        "split": split,
        "index": index,
        "question": question,
        "ground_truth": "",
        "gt_traj": "",
        "data_source": DATA_SOURCE,
        **env_kwargs,
    }
    metadata = {
        "task": "OpenProblems Perturbation Prediction",
        "benchmark_version": "v1.0.0",
        "summary_path": _abs(summary_path),
        "train_shape": summary["shapes"]["train"],
        "test_shape": summary["shapes"]["test"],
        "id_map_shape": summary["shapes"]["id_map"],
        "target_layer": summary["target_layer"],
        "use_debug": use_debug,
    }
    return {
        "data_source": DATA_SOURCE,
        "prompt": [
            {
                "role": "system",
                "content": "You are an AlphaApollo scientific discovery agent.",
            },
            {"role": "user", "content": question},
        ],
        "ability": ABILITY,
        "reward_model": {
            "style": "rule",
            "ground_truth": "",
            "target_layer": summary["target_layer"],
            "metric": "mean_rowwise_pearson",
        },
        "extra_info": extra_info,
        "metadata": metadata,
        "env_kwargs": env_kwargs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare OpenProblems perturbation prediction resources for AlphaApollo."
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing de_train.h5ad, de_test.h5ad, and id_map.csv.",
    )
    parser.add_argument(
        "--local_dir",
        default="./data",
        help="Output root for processed parquet and metadata.",
    )
    parser.add_argument(
        "--dataset_name",
        default="perturbation_prediction",
        help="Subdirectory name under local_dir.",
    )
    parser.add_argument(
        "--layer",
        default=DEFAULT_LAYER,
        help="Differential expression layer to predict.",
    )
    parser.add_argument(
        "--debug_n_test_rows",
        type=int,
        default=16,
        help="Number of test rows in the debug subset.",
    )
    parser.add_argument(
        "--debug_n_genes",
        type=int,
        default=256,
        help="Number of genes in the debug subset.",
    )
    parser.add_argument(
        "--debug_max_train_rows",
        type=int,
        default=0,
        help="Max train rows in debug subset; 0 means keep all train rows.",
    )
    parser.add_argument(
        "--hdfs_dir",
        default=None,
        help="Optional HDFS directory to mirror processed output.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    data_dir = Path(args.data_dir).expanduser().resolve()
    output_dir = Path(args.local_dir).expanduser().resolve() / args.dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    train_h5ad, test_h5ad, id_map_csv = _validate_required_files(data_dir)
    LOG.info("Reading OpenProblems data from %s", data_dir)
    train = ad.read_h5ad(train_h5ad)
    test = ad.read_h5ad(test_h5ad)
    id_map = pd.read_csv(id_map_csv)

    summary = build_summary(
        data_dir,
        train_h5ad,
        test_h5ad,
        id_map_csv,
        train,
        test,
        id_map,
        layer=args.layer,
    )

    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    checker_summary = build_checker_summary(
        test,
        layer=args.layer,
        public_summary_path=summary_path,
    )
    checker_summary_path = output_dir / "checker_dataset_summary.json"
    checker_summary_path.write_text(
        json.dumps(checker_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    debug_info = write_debug_subset(
        output_dir,
        train,
        test,
        id_map,
        n_test_rows=args.debug_n_test_rows,
        n_genes=args.debug_n_genes,
        max_train_rows=args.debug_max_train_rows,
    )
    debug_train = ad.read_h5ad(debug_info["train_h5ad"])
    debug_test = ad.read_h5ad(debug_info["test_h5ad"])
    debug_id_map = pd.read_csv(debug_info["id_map_csv"])
    debug_summary = build_summary(
        Path(debug_info["debug_dir"]),
        Path(debug_info["train_h5ad"]),
        Path(debug_info["test_h5ad"]),
        Path(debug_info["id_map_csv"]),
        debug_train,
        debug_test,
        debug_id_map,
        layer=args.layer,
    )
    debug_summary["debug_source"] = debug_info
    debug_summary_path = output_dir / "debug_dataset_summary.json"
    debug_summary_path.write_text(
        json.dumps(debug_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    debug_checker_summary = build_checker_summary(
        debug_test,
        layer=args.layer,
        public_summary_path=debug_summary_path,
    )
    debug_checker_summary["debug_source"] = debug_info
    debug_checker_summary_path = output_dir / "debug_checker_dataset_summary.json"
    debug_checker_summary_path.write_text(
        json.dumps(debug_checker_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    full_record = build_record(
        split="test",
        index=0,
        data_dir=data_dir,
        train_h5ad=train_h5ad,
        test_h5ad=test_h5ad,
        id_map_csv=id_map_csv,
        summary_path=summary_path,
        output_dir=output_dir / "runs",
        summary=summary,
        use_debug=False,
    )
    debug_record = build_record(
        split="debug",
        index=0,
        data_dir=Path(debug_info["debug_dir"]),
        train_h5ad=Path(debug_info["train_h5ad"]),
        test_h5ad=Path(debug_info["test_h5ad"]),
        id_map_csv=Path(debug_info["id_map_csv"]),
        summary_path=debug_summary_path,
        output_dir=output_dir / "debug_runs",
        summary=debug_summary,
        use_debug=True,
    )

    full_parquet = output_dir / "test.parquet"
    debug_parquet = output_dir / "debug.parquet"
    pd.DataFrame.from_records([full_record]).to_parquet(full_parquet, index=False)
    pd.DataFrame.from_records([debug_record]).to_parquet(debug_parquet, index=False)

    module_result = {
        "output_dir": _abs(output_dir),
        "full_parquet": _abs(full_parquet),
        "debug_parquet": _abs(debug_parquet),
        "dataset_summary": _abs(summary_path),
        "checker_dataset_summary": _abs(checker_summary_path),
        "debug_dataset_summary": _abs(debug_summary_path),
        "debug_checker_dataset_summary": _abs(debug_checker_summary_path),
        "debug_subset": debug_info,
        "full_shapes": summary["shapes"],
        "validation": summary["validation"],
    }
    module_result_path = output_dir / "prepare_result.json"
    module_result_path.write_text(
        json.dumps(module_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(module_result, ensure_ascii=False, indent=2))

    if args.hdfs_dir:
        if copy is None or makedirs is None:
            raise RuntimeError("HDFS copy requested, but verl.utils.hdfs_io is unavailable.")
        makedirs(args.hdfs_dir)
        copy(src=str(output_dir), dst=args.hdfs_dir)
        LOG.info("Copied processed perturbation data to HDFS: %s", args.hdfs_dir)


if __name__ == "__main__":
    main()
