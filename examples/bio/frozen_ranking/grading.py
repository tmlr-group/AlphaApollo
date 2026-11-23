"""Read TEST labels after sealing, and publish per-task Diana records."""

from __future__ import annotations

import io
import json
import zipfile
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from alphadiana.scorer.bio import metrics
from alphadiana.scorer.bio.models import RankingRow, RankingSubmission

from examples.bio.pi_audit import export_diana_attempt, publish_diana_run

from .config import SPLITS, Evaluation, FrozenRankingConfig, sha256
from .runtime import METHOD, task_id, write_json

PRIMARY = "recall_at_budget"
METRICS = (PRIMARY, "recall_at_fdr")


def validate_evaluation(settings: Evaluation, root: Path) -> None:
    if (
        settings.scorer_sha256 is not None
        and sha256(Path(metrics.__file__)) != settings.scorer_sha256
    ):
        raise ValueError("installed Diana scorer does not match evaluation.scorer_sha256")
    if not (root / Path(settings.effects.path).expanduser()).is_file():
        raise FileNotFoundError(f"Diana evaluation effects are missing: {settings.effects.path}")


def _load_effects(settings: Evaluation, root: Path) -> pd.DataFrame:
    path = settings.effects.resolve(root)
    if settings.parquet_member is not None:
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(settings.parquet_member)
        path = io.BytesIO(raw)
    return pd.read_parquet(path, columns=["pert", "pheno", "mean_diff", *SPLITS])


def _truth(effects, split: str, ids: list[str], hallmarks: list[str], hit_fraction: float):
    test = effects.loc[effects[split] == "test"]
    if (
        len(ids) != 502
        or len(hallmarks) != 50
        or len(test) != len(ids) * len(hallmarks)
        or set(test["pert"]) != set(ids)
        or set(test["pheno"]) != set(hallmarks)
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


def _grade_splits(config: FrozenRankingConfig, output: Path, seal: dict, effects) -> list[dict]:
    settings = config.evaluation
    results = []
    for split in SPLITS:
        with np.load(output / f"{split}-predictions.npz", allow_pickle=False) as archive:
            ids, hallmarks = archive["ids"].tolist(), archive["hallmarks"].tolist()
            labels = _truth(effects, split, ids, hallmarks, settings.hit_fraction)
            for method in seal["splits"][split]["methods"]:
                scores = archive[method]
                if scores.shape != (len(ids), len(hallmarks)) or not np.isfinite(scores).all():
                    raise ValueError(f"{split} {method} has invalid prediction scores")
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


def _publish(output: Path, destination: Path, seal: dict, results: list[dict]) -> Path:
    def records(artifacts):
        directory = seal["audit_directory"]
        audit_by_task = {}
        if directory is not None:
            for session in sorted((output / directory).glob("pi-*")):
                row = export_diana_attempt(session, artifacts)
                task = row["task_id"]
                if task in audit_by_task:
                    raise ValueError(f"duplicate Pi audit for {task}")
                audit_by_task[task] = row
            expected = {task["task_id"] for task in results if task["method"] == METHOD}
            if set(audit_by_task) != expected:
                raise ValueError("Pi audits do not match the scored Apollo tasks")
        rows = []
        for task in results:
            task_key, method = task["task_id"], task["method"]
            if method == METHOD and task_key in audit_by_task:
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
    resolved = output / "resolved-config.json"
    if (
        seal["schema_version"] != 1
        or seal["pi_version"] != config.runtime.pi_version
        or set(seal["splits"]) != set(SPLITS)
        or seal["config_sha256"] != sha256(resolved)
        or json.loads(resolved.read_text()) != config.model_dump(mode="json")
    ):
        raise ValueError("scoring requires a complete seal and matching configuration")
    for split in SPLITS:
        entry = seal["splits"][split]
        if entry["methods"] != [METHOD, "state_refit"] or entry["sha256"] != sha256(
            output / f"{split}-predictions.npz"
        ):
            raise ValueError(f"{split} predictions do not match the seal")
    validate_evaluation(config.evaluation, root)
    results = _grade_splits(config, output, seal, _load_effects(config.evaluation, root))
    summary = {}
    for group in (*SPLITS, "all"):
        summary[group] = {}
        for method in seal["splits"][SPLITS[0]]["methods"]:
            rows = [r for r in results if r["method"] == method and group in ("all", r["split"])]
            summary[group][method] = {
                "tasks": len(rows),
                **{key: mean(r["metrics"][key] for r in rows) for key in METRICS},
            }
    report = output / "diana-results.json"
    content = {
        "seal_sha256": sha256(seal_path),
        "protocol": config.evaluation.model_dump(mode="json"),
        "scorer": {
            "package": "alphadiana",
            "version": version("alphadiana"),
            "sha256": sha256(Path(metrics.__file__)),
        },
        "summary": summary,
        "tasks": results,
    }
    if report.exists():
        if json.loads(report.read_text()) != content:
            raise ValueError("existing Diana results differ from this scoring run")
    else:
        write_json(report, content)
    exported = (
        _publish(
            output,
            (root / Path(config.evaluation.diana_results_dir).expanduser()).resolve(),
            seal,
            results,
        )
        if config.evaluation.diana_results_dir is not None
        else None
    )
    return report, exported
