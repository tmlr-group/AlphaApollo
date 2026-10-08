"""Warm exact public candidate queries once; publish a content-bound replay cache."""

import argparse
import json
import os
from pathlib import Path

import yaml
from experiment_config import CELLS, load_recipe, require, save, sha


def main():
    from alphaapollo.common.execution.tools.bio.database_retrieval import (
        DatabaseRetrievalConfig,
        DatabaseRetrieveInput,
        DatabaseRetriever,
        preflight_databases,
    )
    from alphaapollo.data_preprocess.bio.perturbhd.dataloader import (
        PerturbHDDatasetConfig,
        load_perturbhd_tasks,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--freeze-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recipe = load_recipe(args.config)
    tasks = {
        t.unit_id: t
        for t in load_perturbhd_tasks(PerturbHDDatasetConfig(args.freeze_root.resolve()))
    }
    selected = [
        tasks[f"{CELLS[cell]}-seed{recipe.dataset.official_split}"] for cell in recipe.dataset.cells
    ]
    genes = sorted({key.pert for task in selected for key in task.package.evaluation_index})
    args.out.mkdir(parents=True, exist_ok=False)
    config = DatabaseRetrievalConfig.model_validate(
        {
            "cache_dir": str(args.out / "cache"),
            "mode": "live",
            "species": 9606,
            "max_attempts": 1,
            "sources": {
                source: {"enabled": True, "requests_per_second": 1.0}
                for source in recipe.database.sources
            },
        }
    )
    active = preflight_databases(config, args.out / "source-preflight.json")
    require(
        active["active_sources"] == recipe.database.sources, "a required database is unavailable"
    )
    retriever = DatabaseRetriever(config, recipe.database.sources)
    for start in range(0, len(genes), recipe.database.max_candidates):
        result = retriever.retrieve(
            DatabaseRetrieveInput(
                candidate_ids=genes[start : start + recipe.database.max_candidates],
                sources=recipe.database.sources,
                max_records_per_candidate=recipe.database.max_records,
            )
        )
        require(
            all(row["status"] != "unavailable" for row in result["results"]),
            "public query unavailable",
        )
        completed = min(start + recipe.database.max_candidates, len(genes))
        print(
            f"Prepared {completed}/{len(genes)} genes",
            flush=True,
        )
    # Verify network-free replay before publishing the snapshot identity.
    replay = DatabaseRetriever(
        config.model_copy(update={"mode": "replay"}), recipe.database.sources
    )
    for start in range(0, len(genes), recipe.database.max_candidates):
        replay.retrieve(
            DatabaseRetrieveInput(
                candidate_ids=genes[start : start + recipe.database.max_candidates],
                sources=recipe.database.sources,
                max_records_per_candidate=recipe.database.max_records,
            )
        )
    snapshot = {
        "cache": {
            "path": "cache/retrieval.sqlite3",
            "sha256": sha(args.out / "cache/retrieval.sqlite3"),
        },
        "sources": recipe.database.sources,
        "species": 9606,
    }
    (args.out / "snapshot.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
    save(
        args.out / "acceptance.json",
        {
            "status": "snapshot_ready",
            "candidates": len(genes),
            "sources": recipe.database.sources,
            "snapshot_sha256": sha(args.out / "snapshot.yaml"),
        },
    )
    print(json.dumps({"status": "snapshot_ready", "snapshot": str(args.out / "snapshot.yaml")}))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "blocked_or_failed", "reason": str(exc)}))
        raise SystemExit(2) from exc
