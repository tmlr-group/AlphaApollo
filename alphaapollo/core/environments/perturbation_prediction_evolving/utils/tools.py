import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd

from alphaapollo.core.environments.perturbation_prediction_evolving.utils.checker import (
    _compute_metrics,
    check_perturbation_prediction,
)


BASELINE_METHODS = {
    "zeros",
    "global_mean",
    "cell_type_mean",
    "compound_mean",
    "additive_mean",
}
MODEL_TYPES = {"linear", "ridge"}

try:
    from sklearn.linear_model import LinearRegression, Ridge

    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - sklearn is optional at runtime.
    LinearRegression = None
    Ridge = None
    SKLEARN_AVAILABLE = False


def parse_tool_payload(tool_input: str | Dict[str, Any] | None) -> Dict[str, Any]:
    if tool_input is None:
        return {}
    if isinstance(tool_input, dict):
        return dict(tool_input)
    text = str(tool_input).strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"tool input must be a JSON object: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("tool input must be a JSON object")
    return payload


def compact_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _as_float_matrix(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def _value_counts(series: pd.Series, limit: int = 20) -> Dict[str, int]:
    counts = series.value_counts(dropna=False).head(limit)
    return {str(k): int(v) for k, v in counts.items()}


def _target_stats(matrix: np.ndarray) -> Dict[str, Any]:
    finite = np.isfinite(matrix)
    values = matrix[finite]
    if values.size == 0:
        return {"finite_fraction": 0.0}
    quantiles = np.quantile(values, [0.0, 0.05, 0.5, 0.95, 1.0])
    return {
        "finite_fraction": float(finite.mean()),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "quantiles": {
            "0.0": float(quantiles[0]),
            "0.05": float(quantiles[1]),
            "0.5": float(quantiles[2]),
            "0.95": float(quantiles[3]),
            "1.0": float(quantiles[4]),
        },
    }


def _safe_name(value: str, default: str) -> str:
    text = str(value or default).strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = text.strip("._")
    return text or default


def _load_train_and_id_map(
    train_h5ad: str,
    id_map_csv: str,
    target_layer: str,
) -> Tuple[ad.AnnData, pd.DataFrame, np.ndarray]:
    train = ad.read_h5ad(train_h5ad)
    if target_layer not in train.layers:
        raise ValueError(f"target layer {target_layer!r} not found in train_h5ad")
    id_map = pd.read_csv(id_map_csv)
    y_train = _as_float_matrix(train.layers[target_layer])
    return train, id_map, y_train


def _build_smiles_map(train_obs: pd.DataFrame) -> Dict[str, str]:
    if "SMILES" not in train_obs.columns:
        return {}
    mapping = {}
    for _, row in train_obs[["sm_name", "SMILES"]].dropna().iterrows():
        mapping.setdefault(str(row["sm_name"]), str(row["SMILES"]))
    return mapping


def _smiles_basic_features(smiles: str) -> List[float]:
    text = smiles or ""
    length = max(len(text), 1)
    return [
        len(text) / 100.0,
        text.count("C") / length,
        text.count("N") / length,
        text.count("O") / length,
        text.count("S") / length,
        text.count("F") / length,
        text.count("Cl") / length,
        text.count("Br") / length,
        sum(ch.isdigit() for ch in text) / length,
        sum(ch in "=#" for ch in text) / length,
    ]


def _feature_spec(features: Sequence[str] | None) -> List[str]:
    if not features:
        return ["cell_type_onehot", "compound_onehot"]
    aliases = {
        "cell_type": "cell_type_onehot",
        "compound": "compound_onehot",
        "sm_name": "compound_onehot",
    }
    return [aliases.get(str(item), str(item)) for item in features]


def _feature_matrix(
    rows: pd.DataFrame,
    *,
    cell_types: Sequence[str],
    compounds: Sequence[str],
    smiles_map: Dict[str, str],
    features: Sequence[str] | None,
) -> np.ndarray:
    feature_names = _feature_spec(features)
    matrices: List[np.ndarray] = [np.ones((len(rows), 1), dtype=np.float64)]

    if "cell_type_onehot" in feature_names:
        lookup = {value: idx for idx, value in enumerate(cell_types)}
        block = np.zeros((len(rows), len(cell_types)), dtype=np.float64)
        for i, value in enumerate(rows["cell_type"].astype(str)):
            idx = lookup.get(value)
            if idx is not None:
                block[i, idx] = 1.0
        matrices.append(block)

    if "compound_onehot" in feature_names:
        lookup = {value: idx for idx, value in enumerate(compounds)}
        block = np.zeros((len(rows), len(compounds)), dtype=np.float64)
        for i, value in enumerate(rows["sm_name"].astype(str)):
            idx = lookup.get(value)
            if idx is not None:
                block[i, idx] = 1.0
        matrices.append(block)

    if "smiles_basic" in feature_names:
        block = np.asarray(
            [
                _smiles_basic_features(smiles_map.get(str(sm_name), ""))
                for sm_name in rows["sm_name"].astype(str)
            ],
            dtype=np.float64,
        )
        matrices.append(block)

    return np.concatenate(matrices, axis=1)


def _group_means(obs: pd.DataFrame, y: np.ndarray, column: str) -> Dict[str, np.ndarray]:
    return {
        str(key): y[list(indices)].mean(axis=0)
        for key, indices in obs.groupby(column, observed=False).groups.items()
    }


def _predict_baseline(
    train_obs: pd.DataFrame,
    y_train: np.ndarray,
    target_rows: pd.DataFrame,
    method: str,
) -> np.ndarray:
    method = method.lower()
    n_targets = int(target_rows.shape[0])
    n_genes = int(y_train.shape[1])
    global_mean = y_train.mean(axis=0)

    if method == "zeros":
        return np.zeros((n_targets, n_genes), dtype=np.float64)
    if method == "global_mean":
        return np.vstack([global_mean] * n_targets)

    cell_means = _group_means(train_obs, y_train, "cell_type")
    compound_means = _group_means(train_obs, y_train, "sm_name")
    predictions = []
    for _, row in target_rows.iterrows():
        cell = str(row["cell_type"])
        compound = str(row["sm_name"])
        if method == "cell_type_mean":
            pred = cell_means.get(cell, global_mean)
        elif method == "compound_mean":
            pred = compound_means.get(compound, global_mean)
        elif method == "additive_mean":
            has_cell = cell in cell_means
            has_compound = compound in compound_means
            if has_cell and has_compound:
                pred = compound_means[compound] + cell_means[cell] - global_mean
            elif has_compound:
                pred = compound_means[compound]
            elif has_cell:
                pred = cell_means[cell]
            else:
                pred = global_mean
        else:
            raise ValueError(f"unknown baseline method {method!r}; available: {sorted(BASELINE_METHODS)}")
        predictions.append(pred)
    return np.vstack(predictions).astype(np.float64)


def _fit_predict_linear_model(
    train_obs: pd.DataFrame,
    y_train: np.ndarray,
    target_rows: pd.DataFrame,
    *,
    model_type: str,
    alpha: float,
    features: Sequence[str] | None,
    clip_range: Sequence[float] | None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    model_type = model_type.lower()
    if model_type not in MODEL_TYPES:
        raise ValueError(f"unknown model_type {model_type!r}; available: {sorted(MODEL_TYPES)}")

    cell_types = sorted(map(str, train_obs["cell_type"].unique()))
    compounds = sorted(map(str, train_obs["sm_name"].unique()))
    smiles_map = _build_smiles_map(train_obs)
    x_train = _feature_matrix(
        train_obs,
        cell_types=cell_types,
        compounds=compounds,
        smiles_map=smiles_map,
        features=features,
    )
    x_test = _feature_matrix(
        target_rows,
        cell_types=cell_types,
        compounds=compounds,
        smiles_map=smiles_map,
        features=features,
    )

    backend = "numpy"
    if SKLEARN_AVAILABLE:
        backend = "sklearn"
        if model_type == "linear":
            model = LinearRegression(fit_intercept=False)
        else:
            model = Ridge(alpha=float(alpha), fit_intercept=False)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
    else:
        if model_type == "linear":
            coef, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
        else:
            reg = float(alpha) * np.eye(x_train.shape[1], dtype=np.float64)
            reg[0, 0] = 0.0
            lhs = x_train.T @ x_train + reg
            rhs = x_train.T @ y_train
            try:
                coef = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.pinv(lhs) @ rhs
        prediction = x_test @ coef
    if clip_range is not None:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        prediction = np.clip(prediction, lo, hi)

    model_info = {
        "model_type": model_type,
        "alpha": float(alpha),
        "features": _feature_spec(features),
        "n_features": int(x_train.shape[1]),
        "n_train_rows": int(x_train.shape[0]),
        "backend": backend,
    }
    return prediction.astype(np.float64), model_info


def _write_prediction_h5ad(
    prediction: np.ndarray,
    *,
    train: ad.AnnData,
    id_map: pd.DataFrame,
    output_dir: str,
    output_name: str,
    method_id: str,
    prediction_layer: str = "prediction",
) -> str:
    out_dir = Path(output_dir or ".").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    file_name = _safe_name(output_name, f"{method_id}.h5ad")
    if not file_name.endswith(".h5ad"):
        file_name += ".h5ad"
    out_path = out_dir / file_name

    obs = pd.DataFrame(
        {
            "cell_type": id_map["cell_type"].astype(str).to_numpy(),
            "sm_name": id_map["sm_name"].astype(str).to_numpy(),
        },
        index=id_map["id"].astype(str),
    )
    var = pd.DataFrame(index=train.var_names.copy())
    output = ad.AnnData(
        X=np.zeros_like(prediction, dtype=np.float64),
        obs=obs,
        var=var,
        layers={prediction_layer: prediction.astype(np.float64)},
        uns={
            "dataset_id": train.uns.get("dataset_id", "openproblems_perturbation_prediction"),
            "method_id": method_id,
        },
    )
    output.write_h5ad(out_path)
    return str(out_path)


def _maybe_check(
    payload: Dict[str, Any],
    *,
    train_h5ad: str,
    test_h5ad: str,
    id_map_csv: str,
    target_layer: str,
    prediction_layer: str,
    reward_metric: str,
    require_obs_names: bool,
    strict_finite: bool,
) -> None:
    if not bool(payload.pop("run_checker", False)):
        return
    result = check_perturbation_prediction(
        {"prediction_file": payload["prediction_file"]},
        train_h5ad=train_h5ad,
        test_h5ad=test_h5ad,
        id_map_csv=id_map_csv,
        target_layer=target_layer,
        prediction_layer=prediction_layer,
        reward_metric=reward_metric,
        require_obs_names=require_obs_names,
        strict_finite=strict_finite,
    )
    payload["checker_result"] = result.to_dict()


def perturbation_data_summary(
    *,
    train_h5ad: str,
    id_map_csv: str,
    target_layer: str,
    dataset_summary_path: str = "",
    show_examples: int = 5,
    show_genes: int = 10,
) -> Dict[str, Any]:
    train = ad.read_h5ad(train_h5ad)
    id_map = pd.read_csv(id_map_csv)
    if target_layer not in train.layers:
        raise ValueError(f"target layer {target_layer!r} not found in train_h5ad")
    y_train = _as_float_matrix(train.layers[target_layer])

    summary = {
        "status": "success",
        "train_shape": [int(train.n_obs), int(train.n_vars)],
        "test_request_shape": [int(id_map.shape[0]), int(train.n_vars)],
        "target_layer": target_layer,
        "obs_columns": list(map(str, train.obs.columns)),
        "layers": list(map(str, train.layers.keys())),
        "genes_first": list(map(str, train.var_names[: max(0, int(show_genes))])),
        "train_cell_type_counts": _value_counts(train.obs["cell_type"]),
        "train_unique_compounds": int(train.obs["sm_name"].nunique()),
        "id_map_columns": list(map(str, id_map.columns)),
        "id_map_head": id_map.head(max(0, int(show_examples))).to_dict(orient="records"),
        "target_stats_train": _target_stats(y_train),
        "safe_for_policy": True,
        "notes": "This summary uses train_h5ad and id_map_csv only; it does not inspect hidden test labels.",
    }
    if dataset_summary_path and Path(dataset_summary_path).exists():
        summary["dataset_summary_path"] = dataset_summary_path
    return summary


def perturbation_baseline(
    *,
    train_h5ad: str,
    test_h5ad: str,
    id_map_csv: str,
    output_dir: str,
    target_layer: str,
    prediction_layer: str,
    reward_metric: str,
    require_obs_names: bool,
    strict_finite: bool,
    method: str = "additive_mean",
    output_name: str = "",
    run_checker: bool = False,
) -> Dict[str, Any]:
    train, id_map, y_train = _load_train_and_id_map(train_h5ad, id_map_csv, target_layer)
    method = method.lower()
    prediction = _predict_baseline(train.obs.reset_index(drop=True), y_train, id_map, method)
    method_id = f"baseline_{method}"
    prediction_file = _write_prediction_h5ad(
        prediction,
        train=train,
        id_map=id_map,
        output_dir=output_dir,
        output_name=output_name or f"{method_id}.h5ad",
        method_id=method_id,
        prediction_layer=prediction_layer,
    )
    result = {
        "status": "success",
        "tool_name": "perturbation_baseline",
        "method_name": method_id,
        "prediction_file": prediction_file,
        "shape": [int(prediction.shape[0]), int(prediction.shape[1])],
        "run_checker": bool(run_checker),
    }
    _maybe_check(
        result,
        train_h5ad=train_h5ad,
        test_h5ad=test_h5ad,
        id_map_csv=id_map_csv,
        target_layer=target_layer,
        prediction_layer=prediction_layer,
        reward_metric=reward_metric,
        require_obs_names=require_obs_names,
        strict_finite=strict_finite,
    )
    return result


def _select_holdout_indices(
    obs: pd.DataFrame,
    *,
    split_by: str,
    n_holdout: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_rows = int(obs.shape[0])
    n_holdout = max(1, min(int(n_holdout), max(1, n_rows - 1)))
    split_by = str(split_by or "random").lower()

    if split_by in {"compound", "sm_name"}:
        values = np.array(sorted(map(str, obs["sm_name"].unique())))
        rng.shuffle(values)
        chosen: List[int] = []
        for value in values:
            chosen.extend(obs.index[obs["sm_name"].astype(str) == value].tolist())
            if len(chosen) >= n_holdout:
                break
        return np.array(sorted(set(chosen[:n_holdout])), dtype=int)

    if split_by in {"cell_type", "cell"}:
        values = np.array(sorted(map(str, obs["cell_type"].unique())))
        rng.shuffle(values)
        chosen = []
        for value in values:
            chosen.extend(obs.index[obs["cell_type"].astype(str) == value].tolist())
            if len(chosen) >= n_holdout:
                break
        return np.array(sorted(set(chosen[:n_holdout])), dtype=int)

    return np.sort(rng.choice(n_rows, size=n_holdout, replace=False))


def _predict_method_on_rows(
    train_obs: pd.DataFrame,
    y_train: np.ndarray,
    target_rows: pd.DataFrame,
    *,
    method: str,
    model_type: str,
    alpha: float,
    features: Sequence[str] | None,
    clip_range: Sequence[float] | None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    method = (method or "").lower()
    if method in BASELINE_METHODS:
        pred = _predict_baseline(train_obs, y_train, target_rows, method)
        return pred, {"method_type": "baseline", "method": method}
    pred, model_info = _fit_predict_linear_model(
        train_obs,
        y_train,
        target_rows,
        model_type=model_type or method or "ridge",
        alpha=alpha,
        features=features,
        clip_range=clip_range,
    )
    model_info["method_type"] = "model"
    return pred, model_info


def perturbation_validate(
    *,
    train_h5ad: str,
    id_map_csv: str,
    target_layer: str,
    method: str = "additive_mean",
    model_type: str = "ridge",
    alpha: float = 1.0,
    features: Sequence[str] | None = None,
    split_by: str = "random",
    n_holdout: int = 64,
    seed: int = 0,
    clip_range: Sequence[float] | None = (-4.0, 4.0),
) -> Dict[str, Any]:
    train, _id_map, y = _load_train_and_id_map(train_h5ad, id_map_csv, target_layer)
    obs = train.obs.reset_index(drop=True).copy()
    holdout_idx = _select_holdout_indices(obs, split_by=split_by, n_holdout=n_holdout, seed=seed)
    train_mask = np.ones(obs.shape[0], dtype=bool)
    train_mask[holdout_idx] = False
    if not bool(train_mask.any()):
        raise ValueError("validation split leaves no training rows")

    fit_obs = obs.loc[train_mask].reset_index(drop=True)
    fit_y = y[train_mask]
    val_obs = obs.loc[holdout_idx].reset_index(drop=True)
    val_y = y[holdout_idx]
    pred, method_info = _predict_method_on_rows(
        fit_obs,
        fit_y,
        val_obs,
        method=method,
        model_type=model_type,
        alpha=float(alpha),
        features=features,
        clip_range=clip_range,
    )
    metrics = _compute_metrics(val_y, pred)
    return {
        "status": "success",
        "tool_name": "perturbation_validate",
        "method_info": method_info,
        "split_by": split_by,
        "seed": int(seed),
        "n_fit_rows": int(fit_obs.shape[0]),
        "n_holdout_rows": int(val_obs.shape[0]),
        "metrics": metrics,
        "notes": "Validation uses train_h5ad only; hidden test labels are not used.",
    }


def perturbation_model(
    *,
    train_h5ad: str,
    test_h5ad: str,
    id_map_csv: str,
    output_dir: str,
    target_layer: str,
    prediction_layer: str,
    reward_metric: str,
    require_obs_names: bool,
    strict_finite: bool,
    model_type: str = "ridge",
    alpha: float = 1.0,
    features: Sequence[str] | None = None,
    output_name: str = "",
    clip_range: Sequence[float] | None = (-4.0, 4.0),
    run_checker: bool = False,
) -> Dict[str, Any]:
    train, id_map, y_train = _load_train_and_id_map(train_h5ad, id_map_csv, target_layer)
    prediction, model_info = _fit_predict_linear_model(
        train.obs.reset_index(drop=True),
        y_train,
        id_map,
        model_type=model_type,
        alpha=float(alpha),
        features=features,
        clip_range=clip_range,
    )
    method_id = f"{model_info['model_type']}_{'_'.join(model_info['features'])}_alpha{float(alpha):g}"
    method_id = _safe_name(method_id, "perturbation_model")
    prediction_file = _write_prediction_h5ad(
        prediction,
        train=train,
        id_map=id_map,
        output_dir=output_dir,
        output_name=output_name or f"{method_id}.h5ad",
        method_id=method_id,
        prediction_layer=prediction_layer,
    )
    result = {
        "status": "success",
        "tool_name": "perturbation_model",
        "method_name": method_id,
        "model_info": model_info,
        "prediction_file": prediction_file,
        "shape": [int(prediction.shape[0]), int(prediction.shape[1])],
        "run_checker": bool(run_checker),
    }
    _maybe_check(
        result,
        train_h5ad=train_h5ad,
        test_h5ad=test_h5ad,
        id_map_csv=id_map_csv,
        target_layer=target_layer,
        prediction_layer=prediction_layer,
        reward_metric=reward_metric,
        require_obs_names=require_obs_names,
        strict_finite=strict_finite,
    )
    return result
