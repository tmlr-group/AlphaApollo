"""Read TEST labels after sealing, and publish per-task Diana records."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from alphadiana.scorer.bio import metrics, models
from alphadiana.scorer.bio.models import RankingRow, RankingSubmission

from examples.bio.pi_audit import export_diana_attempt, publish_diana_run

from .config import SPLITS, Evaluation, FrozenRankingConfig, sha256
from .evidence import load_candidate_axes
from .runtime import LEGACY_METHOD, METHOD, task_id, write_json

PRIMARY = "recall_at_budget"
METRICS = (PRIMARY, "recall_at_fdr")


@dataclass(frozen=True)
class SplitPredictions:
    ids: list[str]
    hallmarks: list[str]
    scores: dict[str, np.ndarray]
    axis: list[str]


def _load_effects(path: Path, parquet_member: str | None) -> pd.DataFrame:
    source: Path | io.BytesIO = path
    if parquet_member is not None:
        with zipfile.ZipFile(path) as archive:
            source = io.BytesIO(archive.read(parquet_member))
    return pd.read_parquet(source, columns=["pert", "pheno", "mean_diff", *SPLITS])


def _truth(
    effects, split: str, ids: list[str], axis: list[str], hallmarks: list[str], hit_fraction: float
):
    """Label hits per Hallmark on the full official axis, then keep the scored Hallmarks."""
    test = effects.loc[effects[split] == "test"]
    if (
        len(test) != len(ids) * len(axis)
        or set(test["pert"]) != set(ids)
        or set(test["pheno"]) != set(axis)
        or not np.isfinite(test["mean_diff"].to_numpy()).all()
    ):
        raise ValueError(f"{split} ranking does not match the official test axis")
    effects_matrix = test.pivot(index="pert", columns="pheno", values="mean_diff").loc[
        ids, hallmarks
    ]
    count = max(1, int(len(ids) * hit_fraction))
    thresholds = np.sort(effects_matrix.to_numpy(), axis=0)[-count]
    hits = effects_matrix.to_numpy() >= thresholds
    return {
        (gene, h): bool(hits[i, j]) for j, h in enumerate(hallmarks) for i, gene in enumerate(ids)
    }


def _load_predictions(
    config: FrozenRankingConfig, root: Path, output: Path, seal: dict, resolved: dict
) -> dict[str, SplitPredictions]:
    predictions = {}
    expected_method = METHOD if seal["schema_version"] == 2 else LEGACY_METHOD
    for split in config.selected_splits:
        settings = config.splits[split]
        candidate_digest = resolved["splits"][split]["candidate_index"]["sha256"]
        if candidate_digest != settings.candidate_index.sha256:
            raise ValueError(f"{split} candidate index differs from the sealed binding")
        ids, axis = load_candidate_axes(settings, root, split)
        hallmarks = config.select_hallmarks(split, axis)
        if config.subset is not None and seal["subset"]["hallmarks"][split] != list(hallmarks):
            raise ValueError(f"{split} Hallmark subset differs from the sealed selection")
        entry = seal["splits"][split]
        path = output / f"{split}-predictions.npz"
        methods = [expected_method, "state_refit"]
        if entry["methods"] != methods or entry["sha256"] != sha256(path):
            raise ValueError(f"{split} predictions do not match the seal")
        with np.load(path, allow_pickle=False) as archive:
            if archive["ids"].tolist() != list(ids) or archive["hallmarks"].tolist() != list(
                hallmarks
            ):
                raise ValueError(
                    f"{split} predictions differ from the ordered candidate or Hallmark axis"
                )
            scores = {}
            for method in methods:
                matrix = archive[method]
                if (
                    matrix.shape != (len(ids), len(hallmarks))
                    or matrix.dtype.kind not in "iuf"
                    or not np.isfinite(matrix).all()
                ):
                    raise ValueError(f"{split} {method} has invalid prediction scores")
                scores[method] = matrix
        predictions[split] = SplitPredictions(list(ids), list(hallmarks), scores, list(axis))
    return predictions


def _grade_splits(
    settings: Evaluation, predictions: dict[str, SplitPredictions], effects: pd.DataFrame
) -> list[dict]:
    results = []
    for split, prediction in predictions.items():
        ids, hallmarks = prediction.ids, prediction.hallmarks
        labels = _truth(effects, split, ids, prediction.axis, hallmarks, settings.hit_fraction)
        for method, scores in prediction.scores.items():
            rows = [
                RankingRow(gene, h, float(scores[i, j]))
                for j, h in enumerate(hallmarks)
                for i, gene in enumerate(ids)
            ]
            evaluated = metrics.evaluate_perturb_hd_details(
                RankingSubmission.validate(rows, list(labels)),
                labels,
                budget=settings.budget_fraction,
                fdr=settings.fdr_target,
                tie_permutations=settings.tie_permutations,
                seed=settings.tie_seed,
            )
            results.extend(
                {
                    "task_id": task_id(split, hallmark),
                    "split": split,
                    "hallmark": hallmark,
                    "method": method,
                    "candidates": len(ids),
                    "metrics": {key: getattr(score, key) for key in METRICS},
                }
                for hallmark, score in evaluated.per_phenotype.items()
            )
    return results


def _publish(output: Path, destination: Path, seal: dict, results: list[dict], pi: dict) -> Path:
    def records(artifacts):
        directory = seal["audit_directory"]
        pi_method = next(iter(seal["splits"].values()))["methods"][0]
        audit_by_task = {}
        if directory is not None:
            for session in sorted((output / directory).glob("pi-*")):
                row = export_diana_attempt(session, artifacts)
                task = row["task_id"]
                if task in audit_by_task:
                    raise ValueError(f"duplicate Pi audit for {task}")
                audit_by_task[task] = row
            expected = {task["task_id"] for task in results if task["method"] == pi_method}
            if set(audit_by_task) != expected:
                raise ValueError("Pi audits do not match the scored Apollo tasks")
        rows = []
        for task in results:
            task_key, method = task["task_id"], task["method"]
            if method == pi_method and task_key in audit_by_task:
                row = audit_by_task[task_key]
            else:
                attempt = f"{method}-{task_key}"
                row = {
                    "task_id": task_key,
                    "attempt_id": attempt,
                    "execution_id": attempt,
                    "sample_index": 0,
                    "artifact_manifest": {"files": {}},
                }
            if method == pi_method:
                metadata = row.setdefault("metadata", {})
                metadata["pi"] = pi
                task = {**task, "pi": pi}
            row.update(
                agent_name=method,
                score_status="valid_scored",
                score=task["metrics"][PRIMARY],
                score_metadata={
                    "score_contract": {
                        "schema_version": 1,
                        "kind": "continuous",
                        "primary_metric": PRIMARY,
                    },
                    "metrics": task["metrics"],
                },
            )
            evaluation = Path(row["attempt_id"]) / "bio-evaluation.json"
            (artifacts / evaluation.parent).mkdir(mode=0o700, exist_ok=True)
            write_json(artifacts / evaluation, task)
            row["artifact_manifest"]["files"]["bio_evaluation"] = evaluation.as_posix()
            rows.append(row)
        return rows

    return publish_diana_run(seal["run_id"], destination, records)


def grade(config: FrozenRankingConfig, root: Path, output: Path) -> tuple[Path, Path | None]:
    seal_path = output / "prediction-seal.json"
    seal = json.loads(seal_path.read_text())
    resolved_path = output / "resolved-config.json"
    schema = seal["schema_version"]
    complete = "scoring requires a complete seal and its original resolved configuration"
    if schema not in (1, 2) or seal["config_sha256"] != sha256(resolved_path):
        raise ValueError(complete)
    resolved = json.loads(resolved_path.read_text())
    subset = None if config.subset is None else config.subset.model_dump(mode="json")
    if resolved.get("subset") != subset or ("subset" in seal) != (subset is not None):
        raise ValueError(
            "grading requires the same subset as the sealed predictions; copy the subset "
            "block from resolved-config.json into the grading configuration"
        )
    if set(seal["splits"]) != set(config.selected_splits):
        raise ValueError(complete)
    protocol = config.scoring_protocol.model_dump(mode="json")
    sealed_protocol = (
        resolved["scoring_protocol"]
        if schema == 2
        else {key: resolved["evaluation"][key] for key in protocol}
    )
    if sealed_protocol != protocol or seal["pi_version"] != resolved["runtime"]["pi_version"]:
        raise ValueError("scoring requires the sealed metric policy and original Pi version")
    original_runtime = resolved["runtime"]
    provider, _, model_id = original_runtime["model"].partition("/")
    pi = {
        "version": seal["pi_version"],
        "provider": provider,
        "model_id": model_id,
        "identity_observed": schema == 2,
        "reasoning_effort": original_runtime["reasoning_effort"],
        "served_checkpoint_revision": original_runtime.get("served_checkpoint_revision"),
        "role": "evidence receipts and finalization",
        "ranker": "frozen TRAIN mapper",
    }
    if schema == 2:
        profile = seal["pi_profile"]
        if profile["provider"] != provider or profile["model_id"] != model_id:
            raise ValueError("the sealed Pi profile differs from the original runtime model")
        pi["profile"] = profile

    predictions = _load_predictions(config, root, output, seal, resolved)
    settings = config.evaluation
    if settings.effects is None:
        raise ValueError("--grade-only requires evaluation.effects in the operator configuration")
    metrics_path = Path(metrics.__file__)
    metrics_digest = sha256(metrics_path)
    if settings.scorer_sha256 not in (None, metrics_digest):
        raise ValueError(f"Diana {metrics_path.name} does not match evaluation.scorer_sha256")
    effects_binding = {
        "sha256": settings.effects.sha256,
        "parquet_member": settings.parquet_member,
    }
    report = output / "diana-results.json"
    previous = json.loads(report.read_text()) if report.exists() else None
    if previous is not None:
        if "effects" not in previous:
            raise ValueError("existing Diana results predate the separate TEST effects binding")
        if previous["effects"] != effects_binding:
            raise ValueError("the TEST effects binding differs from the existing Diana results")

    effects = _load_effects(settings.effects.resolve(root), settings.parquet_member)
    results = _grade_splits(settings, predictions, effects)
    summary = {}
    for group in (*predictions, "all"):
        summary[group] = {}
        for method in seal["splits"][config.selected_splits[0]]["methods"]:
            rows = [r for r in results if r["method"] == method and group in ("all", r["split"])]
            summary[group][method] = {
                "tasks": len(rows),
                **{key: mean(r["metrics"][key] for r in rows) for key in METRICS},
            }
    content = {
        "seal_sha256": sha256(seal_path),
        **({} if subset is None else {"subset": seal["subset"]}),
        "protocol": protocol,
        "effects": effects_binding,
        "pi": pi,
        "scorer": {
            "package": "alphadiana",
            "version": version("alphadiana"),
            "metrics_file": metrics_path.name,
            "metrics_sha256": metrics_digest,
            "submission_module_sha256": sha256(Path(models.__file__)),
            "hit_module_sha256": sha256(Path(__file__)),
            "submission_validator": "alphadiana.scorer.bio.models.RankingSubmission.validate",
            "metric_entrypoint": "alphadiana.scorer.bio.metrics.evaluate_perturb_hd_details",
            "hit_construction": f"{__name__}._truth",
        },
        "summary": summary,
        "tasks": results,
    }
    if previous is not None:
        if previous != content:
            raise ValueError("existing Diana results differ from this scoring run")
    else:
        write_json(report, content)
    exported = (
        _publish(
            output,
            (root / Path(settings.diana_results_dir).expanduser()).resolve(),
            seal,
            results,
            pi,
        )
        if settings.diana_results_dir is not None
        else None
    )
    return report, exported
