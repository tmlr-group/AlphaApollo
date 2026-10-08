"""Prepare, run and collect bounded Mini_Cell studies from one YAML recipe."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
import uuid
from pathlib import Path

from .audit import (
    audit_collection,
    canonical_assets,
    canonical_bank_prompts,
    canonical_train,
)
from .config import load_study
from .runtime import source_identity
from .yaml_config import load_yaml


def publish(path, value):
    from examples.bio.minicell.allocation.config import read, save

    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"refusing to replace a frozen file: {path}")
    else:
        save(path, value)


def recipe_identity(study):
    from examples.bio.minicell.allocation.config import digest

    return {
        "study": study.model_dump(mode="json"),
        "runtime_files": source_identity(study.checkout),
        "study_sha256": digest(study.model_dump(mode="json")),
    }


def paths(study):
    root = Path(study.run_root)
    return root, root / "bank", root / "pilot-selection.json", root / "database-preparation.json"


def read_runtime(study):
    from examples.bio.minicell.allocation.config import Config, read
    from examples.bio.minicell.assets import sha

    root, _, _, _ = paths(study)
    if read(root / "recipe.lock.json") != recipe_identity(study):
        raise ValueError("study, executable scripts or runtime identity changed")
    cfg = Config.model_validate(load_yaml(root / "resolved-run.yaml"))
    expected = read(root / "ready.json")
    if (
        cfg.identity() != expected["config_sha256"]
        or sha(root / "resolved-run.yaml") != expected["resolved_yaml_sha256"]
    ):
        raise ValueError("resolved runtime configuration changed")
    return cfg


def verified_bank(study, cfg):
    from examples.bio.minicell.allocation.bank import Bank
    from examples.bio.minicell.allocation.config import read
    from examples.bio.minicell.allocation.preflight import check
    from examples.bio.minicell.assets import sha

    _, bank_path, selection, _ = paths(study)
    if read(selection)["train_sha256"] != sha(study.inputs.train_parquet):
        raise ValueError("pilot TRAIN source changed after preparation")
    bank = Bank(bank_path, cfg.bank_manifest_sha256, study.inputs.state_source)
    canonical_bank_prompts(bank, study.inputs.historical_assets)
    check(cfg, bank, selection)
    return bank


def prepare(study):
    import pandas as pd
    import yaml

    from examples.bio.minicell.allocation.bank import export_bank
    from examples.bio.minicell.allocation.config import Config, read, select_pilot
    from examples.bio.minicell.allocation.preflight import configure, warm_cache
    from examples.bio.minicell.assets import sha

    if platform.system() != "Linux":
        raise ValueError("the allocation runner and sandbox require Linux")
    root, bank_path, selection, preparation = paths(study)
    publish(root / "recipe.lock.json", recipe_identity(study))
    canonical_assets(study.inputs.historical_assets)
    # Verify actual TRAIN evidence, not the presence of marker words in a prompt.
    train = pd.read_parquet(study.inputs.train_parquet)
    publish(
        root / "train-context-audit.json", canonical_train(train, study.inputs.historical_assets)
    )
    if not (bank_path / "manifest.json").exists():
        export_bank(study.inputs.state_source, study.inputs.historical_assets, bank_path)
    if not selection.exists():
        select_pilot(study.inputs.train_parquet, selection)
    if read(selection)["train_sha256"] != sha(study.inputs.train_parquet):
        raise ValueError("pilot TRAIN source changed")
    if not preparation.exists():
        warm_cache(study.retrieval, preparation)
    acquisition = root / "acquisition.json"
    publish(acquisition, study.retrieval.model_dump(mode="json"))
    generated = root / "configured.json"
    if not generated.exists():
        configure(
            bank=bank_path,
            selection=selection,
            gmt=study.inputs.hallmark_gmt,
            image=study.inputs.analysis_image,
            retrieval_config=acquisition,
            preparation=preparation,
            model=study.planner.model,
            provider=study.planner.provider_identity,
            total_tokens=study.planner.max_total_tokens,
            request_tokens=study.planner.max_request_tokens,
            output=generated,
            reasoning_effort=study.planner.reasoning_effort,
        )
    raw = read(generated)
    raw.update(study.allocation.model_dump())
    raw["planner"] = study.planner.model_dump()
    cfg = Config.model_validate(raw)
    resolved = root / "resolved-run.yaml"
    serialized = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    if resolved.exists():
        if resolved.read_text() != serialized:
            raise ValueError("resolved YAML changed; use a new study directory")
    else:
        with resolved.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
    bank = verified_bank(study, cfg)
    result = {
        "status": "ready",
        "config_sha256": cfg.identity(),
        "resolved_yaml_sha256": sha(resolved),
        "train_sha256": sha(study.inputs.train_parquet),
        "active_sources": cfg.active_database_sources,
        "new_gpu_calls": 0,
        "candidate_count": len(bank.ids),
        "phenotype_count": len(bank.phenotypes),
    }
    publish(root / "ready.json", result)
    return result


def transport(study, cfg, queue):
    from .transport import service_https

    return service_https(queue, cfg, study.execution.provider_endpoint)


def execute(study, action, stage):
    from examples.bio.minicell.allocation.batch import run_batch
    from examples.bio.minicell.allocation.config import read, task_matrix
    from examples.bio.minicell.allocation.report import collect
    from examples.bio.minicell.allocation.transport import usage

    if action == "prepare":
        return prepare(study)
    if action == "validate":
        return {
            "status": "schema_and_runtime_verified",
            "planned_tasks": {"pilot": 60, "main": 600, "ablation_new": 300},
        }
    cfg = read_runtime(study)
    root = Path(study.run_root)
    stage_root = root / stage
    tasks = task_matrix(cfg, stage)
    if action == "transport":
        return transport(study, cfg, stage_root / "queue")
    if action == "audit":
        return audit_collection(cfg, stage_root / "collection.json", root)
    if action == "matrix":
        verified_bank(study, cfg)
        publish(stage_root / "tasks.json", {"config_sha256": cfg.identity(), "tasks": tasks})
        return {"status": "matrix_written", "tasks": len(tasks)}
    if action == "run":
        bank = verified_bank(study, cfg)
        schedule = read(stage_root / "tasks.json")
        if schedule != {"config_sha256": cfg.identity(), "tasks": tasks}:
            raise ValueError("task schedule changed")
        result = run_batch(
            cfg, bank, stage_root / "runs", tasks, stage_root / "queue", study.execution.task_limit
        )
        return result
    if action == "collect":
        final_output = stage_root / "collection.json"
        output = stage_root / "collection-snapshots" / (uuid.uuid4().hex + ".json")
        reuse = root / "main" / "collection.json" if stage == "ablation" else None
        if final_output.exists():
            return {"status": "collection_audited", **audit_collection(cfg, final_output, root)}
        result = collect(cfg, stage_root / "runs", stage, output, reuse)
        audit = read(output.with_suffix(".audit.json"))
        if result["completed"] != result["expected"]:
            raise ValueError(
                f"collection is incomplete; failed/missing records retained at {output}"
            )
        # Preserve the exact sealed bytes; only complete snapshots get the stable grading path.
        shutil.copyfile(output, final_output)
        shutil.copyfile(output.with_suffix(".seal.json"), final_output.with_suffix(".seal.json"))
        publish(stage_root / "collection.audit.json", audit)
        publish(stage_root / "collection.costs.json", usage(stage_root / "queue", cfg))
        return {
            "status": "collection_audited",
            "completed": result["completed"],
            "reused": result["reused"],
        }
    verified_bank(study, cfg)
    return {"status": "inputs_verified", "active_sources": cfg.active_database_sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "main", "ablation"), default="pilot")
    parser.add_argument(
        "action",
        choices=("validate", "prepare", "check", "matrix", "run", "transport", "collect", "audit"),
    )
    args = parser.parse_args()
    study = load_study(args.config)
    from examples.bio.minicell.allocation.config import save

    receipt = Path(study.run_root) / "command-receipts" / (uuid.uuid4().hex + ".json")
    record = {"action": args.action, "stage": args.stage, "started_at": time.time()}
    try:
        result = execute(study, args.action, args.stage)
        record.update(status="completed", result=result)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        record["finished_at"] = time.time()
        save(receipt, record)


if __name__ == "__main__":
    main()
