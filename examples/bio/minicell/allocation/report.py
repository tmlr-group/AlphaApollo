"""Complete-matrix sealing and isolated, pinned native Mini_Cell grading."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from examples.bio.minicell.assets import frozen, require, sha

from .config import digest, read, save, task_matrix
from .experiment import episode_cost


def collect(config, runs, stage, output, reuse=None, *, queue=None):
    runs, output = Path(runs), Path(output)
    from .audit import audit_collection, audit_episode

    require(
        config.engineering_acceptance is None,
        "engineering acceptance cannot enter scientific collections",
    )
    # New schedules bind the actual queue. Direct single-episode runs can supply
    # it explicitly; older canonical-layout schedules remain readable.
    schedule = runs / "schedule.json"
    if schedule.exists():
        scheduled = read(schedule)
        require(scheduled["config_sha256"] == config.identity(), "scheduled config differs")
        recorded_queue = scheduled.get("provider_queue")
        if recorded_queue is not None:
            require(
                queue is None or str(Path(queue).resolve()) == recorded_queue,
                "collection provider queue differs from schedule",
            )
            queue = recorded_queue
    canonical_layout = runs.name == "runs" and runs.parent.name == stage
    if queue is None and canonical_layout:
        queue = runs.parent / "queue"
    provider_queues = {stage: str(Path(queue).resolve())} if queue is not None else {}
    records = []
    for task in task_matrix(config, stage):
        root = runs / task["arm"] / str(task["repeat"]) / task["phenotype"]
        record = {**task, "status": "missing", "candidate_cells": None}
        if root.exists():
            audit_episode(root)
        if (root / "ledger.json").exists():
            record["candidate_cells"] = sum(
                c["candidate_cells"] for c in read(root / "ledger.json")["calls"]
            )
        if (root / "seal.json").exists():
            seal = read(root / "seal.json")
            for path, expected in seal["files"].items():
                resolved = (root / path).resolve()
                require(
                    resolved.is_relative_to(root.resolve()) and sha(resolved) == expected,
                    "episode seal changed",
                )
            result = read(root / "predictions.json")
            require(
                all(result[k] == v for k, v in task.items())
                and result["config_sha256"] == config.identity(),
                "task identity differs",
            )
            require(
                [r["candidate_id"] for r in result["scores"]] == frozen()["candidate_ids"],
                "prediction axis differs",
            )
            require(all(np.isfinite(r["effect"]) for r in result["scores"]), "nonfinite prediction")
            require(
                result["logical_candidate_cells"] == 1200 and result["logical_state_calls"] == 11,
                "task budget differs",
            )
            record.update(
                status="complete",
                result=result,
                seal_sha256=sha(root / "seal.json"),
                evidence_root=str(root.resolve()),
            )
        elif list((root / "failures").glob("*.json")):
            record["status"] = "failed"
        records.append(record)
        record["cost"] = result["cost"] if record["status"] == "complete" else episode_cost(root)
    reused = []
    if reuse is not None:
        require(stage == "ablation", "only ablation reuses A/T main tasks")
        parent = read_collection(reuse)
        require(
            parent["config_sha256"] == config.identity()
            and parent["stage"] == "main"
            and parent["completed"] == parent["expected"] == 600,
            "reuse requires a complete, identical main run",
        )
        audit = audit_collection(config, reuse)
        require(
            audit == read(Path(reuse).with_suffix(".audit.json")),
            "main evidence changed after collection",
        )
        reused = [
            dict(r, reused_from=sha(reuse)) for r in parent["records"] if r["arm"] in {"A", "T"}
        ]
        require(len(reused) == 300, "missing A/T reuse tasks")
        records += reused
        if "provider_queues" in parent:
            provider_queues.update(parent["provider_queues"])
        elif parent.get("run_root"):
            provider_queues["main"] = str(Path(parent["run_root"]) / "main" / "queue")
    result = {
        "config_sha256": config.identity(),
        "stage": stage,
        "run_root": str(runs.resolve().parent.parent if canonical_layout else runs.resolve()),
        "provider_queues": provider_queues,
        "expected": len(records),
        "completed": sum(r["status"] == "complete" for r in records),
        "records": records,
        "reused": len(reused),
        "cost": {
            kind: {
                "known_success_tokens": sum(
                    r["cost"]["known_success_tokens"]
                    for r in records
                    if ("reused_from" in r) == is_reused
                ),
                "tool_attempts": sum(
                    sum(r["cost"]["tool_attempts"].values())
                    for r in records
                    if ("reused_from" in r) == is_reused
                ),
            }
            for kind, is_reused in [("new_tasks", False), ("reused_tasks", True)]
        },
    }
    if output.exists():
        require(
            read(output) == result, "refusing to overwrite a collection; use a new snapshot path"
        )
    else:
        save(output, result)
    save(output.with_suffix(".seal.json"), {"collection_sha256": sha(output)})
    audit = audit_collection(config, output)
    audit_path = output.with_suffix(".audit.json")
    if audit_path.exists():
        require(read(audit_path) == audit, "evidence changed after collection")
    else:
        save(audit_path, audit)
    return result


def read_collection(path):
    path = Path(path)
    require(
        read(path.with_suffix(".seal.json")) == {"collection_sha256": sha(path)},
        "collection changed after sealing",
    )
    return read(path)


def grade(config, collection, evaluator, truth, output):
    """This command is the only allocation entry point that accepts TEST labels."""
    collection, output = Path(collection), Path(output)
    batch = read_collection(collection)
    require(config.engineering_acceptance is None, "engineering acceptance cannot be graded")
    require(batch["config_sha256"] == config.identity(), "collection config differs")
    require(batch["stage"] in {"main", "ablation"}, "pilot never opens TEST grading")
    tasks = task_matrix(config, batch["stage"])
    if batch["stage"] == "ablation":
        require(batch["reused"] == 300, "ablation comparison requires sealed main A/T tasks")
        tasks += [t for t in task_matrix(config, "main") if t["arm"] in {"A", "T"}]
    require(
        batch["completed"] == batch["expected"] == len(tasks),
        "cannot grade incomplete batch",
    )
    expected = {digest(t) for t in tasks}
    actual = [digest({k: r[k] for k in ["phenotype", "repeat", "arm"]}) for r in batch["records"]]
    require(len(actual) == len(set(actual)) and set(actual) == expected, "batch task index differs")
    require(
        not any(r["result"]["synthetic"] for r in batch["records"]),
        "synthetic fixture cannot produce benchmark results",
    )
    from .audit import audit_collection

    audited = audit_collection(config, collection)
    require(audited == read(collection.with_suffix(".audit.json")), "collected evidence changed")
    require(sha(evaluator) == frozen()["native_evaluator_sha256"], "native evaluator changed")
    protected_roots = list(batch.get("provider_queues", {}).values())
    if batch.get("run_root"):
        protected_roots.append(batch["run_root"])
    for protected_root in protected_roots:
        controller = Path(protected_root).resolve()
        require(
            not any(
                Path(p).resolve().is_relative_to(controller) for p in (truth, evaluator, output)
            ),
            "TEST labels and grading outputs must stay outside the controller run root",
        )
    require(sha(truth) == frozen()["truth_sha256"], "TEST source changed")
    require(not output.exists(), "grading already started; inspect its receipt, do not rescore")
    output.mkdir(parents=True)
    save(
        output / "started.json",
        {
            "collection_sha256": sha(collection),
            "config_sha256": config.identity(),
            "evaluator_sha256": sha(evaluator),
            "truth_sha256": sha(truth),
        },
    )
    spec = importlib.util.spec_from_file_location("minicell_allocation_native", evaluator)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    values = pd.read_parquet(truth, filters=[("split-1", "=", "test")])
    axis = pd.MultiIndex.from_product(
        [frozen()["candidate_ids"], frozen()["phenotype_ids"]], names=["pert", "pheno"]
    )
    values = (
        values.set_index(["pert", "pheno"])
        .loc[axis]
        .reset_index()
        .rename(columns={"mean_diff": "effect"})
    )
    labels = native.insert_rank_hits(values, top_frac=0.02, ascending=False)[
        ["pert", "pheno", "hit"]
    ]
    measurements = []
    for arm in sorted({r["arm"] for r in batch["records"]}):
        for repeat in range(3):
            subset = [r for r in batch["records"] if r["arm"] == arm and r["repeat"] == repeat]
            frame = pd.DataFrame(
                [
                    {
                        "pert": row["candidate_id"],
                        "pheno": r["phenotype"],
                        "hit_score": row["effect"],
                    }
                    for r in subset
                    for row in r["result"]["scores"]
                ]
            )
            require(
                len(frame) == 5000 and not frame.duplicated(["pert", "pheno"]).any(),
                "prediction pairs differ",
            )
            budget = native.evaluate_hit_prioritization(frame, labels, [0.05])
            fdr = native.evaluate_hit_simulation(frame, labels, [0.2], tie_n_mc_samples=100, seed=0)
            for metric, result in [("recall_at_budget", budget), ("recall_at_fdr", fdr)]:
                require(
                    len(result) == 50 and np.isfinite(result.recall).all(),
                    "incomplete native grade",
                )
                for row in result.itertuples():
                    measurements.append(
                        {
                            "arm": arm,
                            "repeat": repeat,
                            "phenotype": row.pheno,
                            "metric": metric,
                            "value": float(row.recall),
                        }
                    )
    frame = pd.DataFrame(measurements)
    frame.to_csv(output / "per-task.csv", index=False)
    frame.groupby(["arm", "repeat", "metric"]).value.mean().reset_index().to_csv(
        output / "per-repeat.csv", index=False
    )
    summary, paired = summarize(frame, config.bootstrap_seed)
    report = {
        "summary": summary,
        "paired": paired,
        "interpretation": "exploratory; phenotype bootstrap is not biological replication",
        "complete_tasks": batch["completed"],
        "collection_sha256": sha(collection),
        "cost": batch["cost"],
        "unknown_provider_usage": "consult shared transport usage.json; not assumed zero",
    }
    save(output / "artifact-audit.json", audited)
    save(output / "report.json", report)
    return report


def summarize(frame, bootstrap_seed):
    means = frame.groupby(["arm", "metric"]).value.mean().unstack()
    repeat_sd = (
        frame.groupby(["arm", "repeat", "metric"])
        .value.mean()
        .groupby(["arm", "metric"])
        .std()
        .unstack()
    )
    summary = means.join(repeat_sd.add_suffix("_repeat_sd")).reset_index().to_dict("records")
    paired = []
    wide = frame.groupby(["arm", "phenotype", "metric"]).value.mean().unstack("arm")
    rng = np.random.default_rng(bootstrap_seed)
    for name, weights in [
        ("G-F", {"G": 1, "F": -1}),
        ("A-G", {"A": 1, "G": -1}),
        ("T-A", {"T": 1, "A": -1}),
        ("A_analysis-A", {"A_analysis": 1, "A": -1}),
        ("A_database-A", {"A_database": 1, "A": -1}),
        ("T-A_analysis", {"T": 1, "A_analysis": -1}),
        ("T-A_database", {"T": 1, "A_database": -1}),
        ("T-A_analysis-A_database+A", {"T": 1, "A_analysis": -1, "A_database": -1, "A": 1}),
    ]:
        if not set(weights).issubset(wide.columns):
            continue
        differences = sum(weight * wide[arm] for arm, weight in weights.items())
        for metric in ["recall_at_budget", "recall_at_fdr"]:
            delta = differences.xs(metric, level="metric").to_numpy()
            boot = rng.choice(delta, size=(2000, len(delta)), replace=True).mean(axis=1)
            paired.append(
                {
                    "contrast": name,
                    "metric": metric,
                    "mean": float(delta.mean()),
                    "phenotype_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
                }
            )
    return summary, paired
