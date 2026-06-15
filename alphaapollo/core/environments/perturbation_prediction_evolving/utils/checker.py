import ast
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import anndata as ad
    from scipy import stats
except ImportError as _e:
    raise ImportError(
        "perturbation_prediction_evolving requires 'anndata' and 'scipy'. "
        "Install them with: pip install anndata scipy"
    ) from _e


ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


@dataclass
class PerturbationPredictionResult:
    valid: bool
    score: float
    reward_metric: str
    metrics: Dict[str, float] = field(default_factory=dict)
    prediction_file: str = ""
    n_obs: int = 0
    n_vars: int = 0
    expected_n_obs: int = 0
    expected_n_vars: int = 0
    prediction_layer: str = "prediction"
    target_layer: str = "clipped_sign_log10_pval"
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_answer_segment(solution_str: str) -> str:
    if not solution_str:
        return ""
    matches = list(ANSWER_RE.finditer(solution_str))
    if matches:
        return matches[-1].group(1).strip()
    return solution_str.strip()


def _load_structured_payload(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("empty answer")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"answer is not valid JSON or Python literal: {exc}") from exc


def extract_prediction_file(solution: Any) -> str:
    """Extract prediction_file from model text, JSON payload, or direct path."""
    if isinstance(solution, (str, Path)):
        text = extract_answer_segment(str(solution))
        if not text:
            raise ValueError("empty prediction file answer")

        path_like = Path(text).suffix.lower() == ".h5ad" or "/" in text
        if path_like and not text.lstrip().startswith(("{", "[")):
            return text

        payload = _load_structured_payload(text)
    else:
        payload = solution

    if isinstance(payload, dict):
        for key in ("prediction_file", "prediction", "file", "path", "output"):
            value = payload.get(key)
            if value:
                return str(value)
        raise ValueError("object answer must contain a prediction_file field")

    raise ValueError("answer must be a prediction_file JSON object or h5ad path")


def _as_dense_float_matrix(matrix: Any, *, name: str) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}")
    return arr


def _mean_rowwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_centered = y_true - y_true.mean(axis=1, keepdims=True)
    pred_centered = y_pred - y_pred.mean(axis=1, keepdims=True)
    numerator = np.sum(true_centered * pred_centered, axis=1)
    denominator = np.sqrt(
        np.sum(true_centered * true_centered, axis=1)
        * np.sum(pred_centered * pred_centered, axis=1)
    )
    values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )
    values = np.where(np.isfinite(values), values, 0.0)
    return float(np.mean(values))


def _mean_rowwise_cosine(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    numerator = np.sum(y_true * y_pred, axis=1)
    denominator = np.linalg.norm(y_true, axis=1) * np.linalg.norm(y_pred, axis=1)
    values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )
    values = np.where(np.isfinite(values), values, 0.0)
    return float(np.mean(values))


def _mean_rowwise_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    correlations: List[float] = []
    for true_row, pred_row in zip(y_true, y_pred):
        corr = stats.spearmanr(true_row, pred_row).correlation
        if corr is None or not math.isfinite(float(corr)):
            corr = 0.0
        correlations.append(float(corr))
    return float(np.mean(correlations)) if correlations else 0.0


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rowwise_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=1))
    rowwise_mae = np.mean(np.abs(y_true - y_pred), axis=1)
    return {
        "mean_rowwise_pearson": _mean_rowwise_pearson(y_true, y_pred),
        "mean_rowwise_spearman": _mean_rowwise_spearman(y_true, y_pred),
        "mean_rowwise_cosine": _mean_rowwise_cosine(y_true, y_pred),
        "mean_rowwise_rmse": float(np.mean(rowwise_rmse)),
        "mean_rowwise_mae": float(np.mean(rowwise_mae)),
    }


def _build_invalid_result(
    *,
    reward_metric: str,
    prediction_layer: str,
    target_layer: str,
    expected_n_obs: int = 0,
    expected_n_vars: int = 0,
    prediction_file: str = "",
    violations: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
) -> PerturbationPredictionResult:
    return PerturbationPredictionResult(
        valid=False,
        score=0.0,
        reward_metric=reward_metric,
        prediction_file=prediction_file,
        expected_n_obs=expected_n_obs,
        expected_n_vars=expected_n_vars,
        prediction_layer=prediction_layer,
        target_layer=target_layer,
        violations=violations or [],
        warnings=warnings or [],
    )


def check_perturbation_prediction(
    solution: Any,
    *,
    train_h5ad: str,
    test_h5ad: str,
    id_map_csv: str,
    target_layer: str = "clipped_sign_log10_pval",
    prediction_layer: str = "prediction",
    reward_metric: str = "mean_rowwise_pearson",
    require_obs_names: bool = True,
    strict_finite: bool = True,
) -> PerturbationPredictionResult:
    """Check an OpenProblems perturbation prediction artifact.

    The policy-visible task should only expose train_h5ad and id_map_csv.  This
    checker receives test_h5ad separately and uses it as hidden labels.
    """
    warnings: List[str] = []
    violations: List[str] = []

    try:
        prediction_file = extract_prediction_file(solution)
    except ValueError as exc:
        return _build_invalid_result(
            reward_metric=reward_metric,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            violations=[str(exc)],
        )

    prediction_path = Path(prediction_file).expanduser()
    prediction_file_str = str(prediction_path)
    if not prediction_path.exists():
        return _build_invalid_result(
            reward_metric=reward_metric,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            prediction_file=prediction_file_str,
            violations=[f"prediction_file does not exist: {prediction_file_str}"],
        )

    try:
        _train_backed = ad.read_h5ad(train_h5ad, backed="r")
        _test_backed = ad.read_h5ad(test_h5ad, backed="r")
        # Convert to in-memory immediately so file handles are released promptly.
        train = _train_backed.to_memory()
        test = _test_backed.to_memory()
        _train_backed.file.close()
        _test_backed.file.close()
        id_map = pd.read_csv(id_map_csv)
    except Exception as exc:
        return _build_invalid_result(
            reward_metric=reward_metric,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            prediction_file=prediction_file_str,
            violations=[f"failed to load reference files: {exc}"],
        )

    expected_n_obs = int(id_map.shape[0])
    expected_n_vars = int(train.n_vars)

    try:
        prediction = ad.read_h5ad(prediction_path)
    except Exception as exc:
        return _build_invalid_result(
            reward_metric=reward_metric,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            prediction_file=prediction_file_str,
            expected_n_obs=expected_n_obs,
            expected_n_vars=expected_n_vars,
            violations=[f"failed to read prediction h5ad: {exc}"],
        )

    n_obs = int(prediction.n_obs)
    n_vars = int(prediction.n_vars)

    if prediction_layer not in prediction.layers:
        violations.append(
            f"prediction layer {prediction_layer!r} not found; available layers: {list(prediction.layers.keys())}"
        )
    if target_layer not in test.layers:
        violations.append(
            f"target layer {target_layer!r} not found in test_h5ad; available layers: {list(test.layers.keys())}"
        )
    if train.n_vars != test.n_vars:
        violations.append(f"train/test gene counts differ: {train.n_vars} vs {test.n_vars}")
    elif list(train.var_names) != list(test.var_names):
        violations.append("train/test gene order differs")

    if n_obs != expected_n_obs or n_vars != expected_n_vars:
        violations.append(
            f"prediction shape {(n_obs, n_vars)} != expected {(expected_n_obs, expected_n_vars)}"
        )

    if n_vars == expected_n_vars and list(prediction.var_names) != list(train.var_names):
        violations.append("prediction.var_names do not match train_h5ad.var_names exactly")

    if "id" not in id_map.columns:
        violations.append("id_map_csv must contain an id column")
    else:
        expected_obs_names = list(map(str, id_map["id"].tolist()))
        actual_obs_names = list(map(str, prediction.obs_names.tolist()))
        if actual_obs_names != expected_obs_names:
            message = "prediction.obs_names do not match id_map['id'] exactly"
            if require_obs_names:
                violations.append(message)
            else:
                warnings.append(message)

    for key in ("dataset_id", "method_id"):
        if key not in prediction.uns:
            warnings.append(f"prediction.uns missing optional official metadata {key!r}")

    if violations:
        return PerturbationPredictionResult(
            valid=False,
            score=0.0,
            reward_metric=reward_metric,
            prediction_file=prediction_file_str,
            n_obs=n_obs,
            n_vars=n_vars,
            expected_n_obs=expected_n_obs,
            expected_n_vars=expected_n_vars,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            violations=violations,
            warnings=warnings,
        )

    try:
        y_true = _as_dense_float_matrix(test.layers[target_layer], name=f"test.layers[{target_layer!r}]")
        y_pred = _as_dense_float_matrix(
            prediction.layers[prediction_layer],
            name=f"prediction.layers[{prediction_layer!r}]",
        )
    except Exception as exc:
        return PerturbationPredictionResult(
            valid=False,
            score=0.0,
            reward_metric=reward_metric,
            prediction_file=prediction_file_str,
            n_obs=n_obs,
            n_vars=n_vars,
            expected_n_obs=expected_n_obs,
            expected_n_vars=expected_n_vars,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            violations=[str(exc)],
            warnings=warnings,
        )

    true_finite = np.isfinite(y_true)
    pred_finite = np.isfinite(y_pred)
    if not bool(true_finite.all()):
        violations.append("target matrix contains non-finite values")
    if not bool(pred_finite.all()):
        count = int((~pred_finite).sum())
        message = f"prediction matrix contains {count} non-finite values"
        if strict_finite:
            violations.append(message)
        else:
            warnings.append(message + "; replaced with 0 for metrics")
            y_pred = np.where(pred_finite, y_pred, 0.0)

    if violations:
        return PerturbationPredictionResult(
            valid=False,
            score=0.0,
            reward_metric=reward_metric,
            prediction_file=prediction_file_str,
            n_obs=n_obs,
            n_vars=n_vars,
            expected_n_obs=expected_n_obs,
            expected_n_vars=expected_n_vars,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            violations=violations,
            warnings=warnings,
        )

    metrics = _compute_metrics(y_true, y_pred)
    if reward_metric not in metrics:
        return PerturbationPredictionResult(
            valid=False,
            score=0.0,
            reward_metric=reward_metric,
            metrics=metrics,
            prediction_file=prediction_file_str,
            n_obs=n_obs,
            n_vars=n_vars,
            expected_n_obs=expected_n_obs,
            expected_n_vars=expected_n_vars,
            prediction_layer=prediction_layer,
            target_layer=target_layer,
            violations=[f"unknown reward_metric {reward_metric!r}; available metrics: {sorted(metrics)}"],
            warnings=warnings,
        )

    return PerturbationPredictionResult(
        valid=True,
        score=float(metrics[reward_metric]),
        reward_metric=reward_metric,
        metrics=metrics,
        prediction_file=prediction_file_str,
        n_obs=n_obs,
        n_vars=n_vars,
        expected_n_obs=expected_n_obs,
        expected_n_vars=expected_n_vars,
        prediction_layer=prediction_layer,
        target_layer=target_layer,
        violations=[],
        warnings=warnings,
    )


def compute_score(
    solution_str: str,
    *,
    train_h5ad: str,
    test_h5ad: str,
    id_map_csv: str,
    target_layer: str = "clipped_sign_log10_pval",
    prediction_layer: str = "prediction",
    reward_metric: str = "mean_rowwise_pearson",
) -> float:
    return check_perturbation_prediction(
        solution_str,
        train_h5ad=train_h5ad,
        test_h5ad=test_h5ad,
        id_map_csv=id_map_csv,
        target_layer=target_layer,
        prediction_layer=prediction_layer,
        reward_metric=reward_metric,
    ).score


def format_checker_report(result: PerturbationPredictionResult) -> str:
    payload = result.to_dict()
    payload["metrics"] = {
        key: round(float(value), 8) for key, value in payload.get("metrics", {}).items()
    }
    return json.dumps(payload, ensure_ascii=False)

