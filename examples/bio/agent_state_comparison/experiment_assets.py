"""Offline scientific preflight; no TEST outcomes, optimizer, or external API."""

from __future__ import annotations

import json
from pathlib import Path

from experiment_config import (
    CELLS,
    bound_file,
    chat_completions_url,
    digest,
    read_yaml,
    require,
    sha,
)


def load_assets(recipe, runtime_path, *, check_database=True):
    import anndata as ad
    import numpy as np

    from alphaapollo.common.execution.bio.state_eligibility import (
        assess_state_eligibility,
        load_reviewed_state_models,
    )
    from alphaapollo.common.execution.tools.bio.database_retrieval import (
        DatabaseRetrievalConfig,
        DatabaseRetrieveInput,
        DatabaseRetriever,
    )
    from alphaapollo.common.grader.bio import load_packaged_bio_grading_config
    from alphaapollo.data_preprocess.bio.perturbhd.contracts import (
        PerturbHDSplitManifest,
        PerturbHDTaskBinding,
        load_contract,
    )
    from alphaapollo.data_preprocess.bio.perturbhd.dataloader import (
        PerturbHDDatasetConfig,
        load_perturbhd_tasks,
    )
    from alphaapollo.data_preprocess.bio.perturbhd.evaluator import build_final_evaluator
    from examples.bio.tool_config import AnalysisToolConfig

    runtime_path = Path(runtime_path).resolve()
    runtime = read_yaml(runtime_path)
    require(
        set(runtime) - {"state_execution"}
        == {
            "freeze_root",
            "bindings_root",
            "review_inventory",
            "unit_assets",
            "database_snapshot",
            "evaluator_ledger_root",
            "api_base",
            "api_key_env",
        },
        "runtime binding has missing or unsupported fields",
    )
    from alphaapollo.common.execution.tools.bio.state_runtime import StateExecutionSettings

    StateExecutionSettings.model_validate(runtime.get("state_execution", {}))
    base = runtime_path.parent

    def path(key):
        return (base / runtime[key]).resolve()

    chat_completions_url(runtime["api_base"])
    require(
        isinstance(runtime["api_key_env"], str) and runtime["api_key_env"].isidentifier(),
        "api_key_env must name the environment variable containing the API key",
    )
    require(
        recipe.agent.model != "REPLACE_WITH_MODEL_ID"
        and not runtime["api_base"].split("/")[2].endswith(".example"),
        "replace the example API base and model ID before preflight or inference",
    )
    tasks = {
        t.unit_id: t for t in load_perturbhd_tasks(PerturbHDDatasetConfig(path("freeze_root")))
    }
    models = {
        m.model_spec.id: m
        for m in load_reviewed_state_models(
            path("bindings_root"), review_inventory_path=path("review_inventory")
        )
    }
    units = read_yaml(path("unit_assets"))
    snapshot_path = bound_file(runtime["database_snapshot"], base)
    snapshot = read_yaml(snapshot_path)
    require(set(snapshot) == {"cache", "sources", "species"}, "invalid database snapshot binding")
    cache_file = bound_file(snapshot["cache"], snapshot_path.parent)
    require(
        cache_file.name == "retrieval.sqlite3", "snapshot cache must use its canonical SQLite name"
    )
    require(
        snapshot["sources"] == recipe.database.sources and snapshot["species"] == 9606,
        "both arms must use the recipe's identical human database sources",
    )
    db_config = DatabaseRetrievalConfig.model_validate(
        {
            "cache_dir": str(cache_file.parent),
            "mode": "replay",
            "species": 9606,
            "max_attempts": 1,
            "sources": {
                s: {"enabled": True, "requests_per_second": 1.0} for s in snapshot["sources"]
            },
        }
    )
    db = DatabaseRetriever(db_config, snapshot["sources"])
    results, records = [], []
    for cell in recipe.dataset.cells:
        ident = f"{CELLS[cell]}-seed{recipe.dataset.official_split}"
        task = tasks[ident]
        spec = units[cell]
        require(
            set(spec)
            == {
                "model_id",
                "gpu",
                "basal",
                "readout",
                "train_examples",
                "train_prediction",
                "analysis",
            },
            f"invalid unit assets for {cell}",
        )
        model = models[spec["model_id"]]
        eligibility = assess_state_eligibility(model, task)
        # Fail on overlap, missing candidates, unreviewed projection or unresolved provenance.
        require(
            eligibility.status == "eligible",
            f"{ident}: STATE {eligibility.status}: {eligibility.reason}",
        )
        unit_root = path("freeze_root") / "units" / ident
        evaluator_path = unit_root / "private" / "evaluator-image" / "evaluator_binding.json"
        # Inspect availability without claiming TEST or starting any paid work.
        evaluator = build_final_evaluator(
            task,
            evaluator_path,
            path("evaluator_ledger_root"),
            config=load_packaged_bio_grading_config(),
        )
        require(
            not evaluator.ledger.consumed(evaluator.scope),
            f"{ident}: protected TEST scope already consumed; inference and grading are blocked",
        )
        task_binding = load_contract(unit_root / "task_binding.json", PerturbHDTaskBinding)
        split = load_contract(unit_root / task_binding.split_manifest.path, PerturbHDSplitManifest)
        require(split.digest == task.freeze_unit.split_manifest_digest, "split changed")
        train_ids = {m.perturbation for m in split.members if m.split == "train"}
        rows = {}
        for token, key in zip(task.row_tokens, task.package.evaluation_index, strict=True):
            rows.setdefault(key.pheno, []).append(
                {"row_id": token, "pert": key.pert, "pheno": key.pheno}
            )
        require(len(rows) == 50, "a complete unit requires 50 Hallmarks")
        candidates = list(dict.fromkeys(key.pert for key in task.package.evaluation_index))
        require(set(candidates) <= set(split.test_perturbations), "candidate outside official TEST")
        require(
            all({r["pert"] for r in group} == set(candidates) for group in rows.values()),
            "this runner requires the same complete candidate axis for all 50 Hallmarks",
        )
        file_base = path("unit_assets").parent
        files = {
            name: bound_file(spec[name], file_base)
            for name in ("basal", "readout", "train_examples", "train_prediction", "analysis")
        }
        readout = json.loads(files["readout"].read_text())
        require(
            readout["schema_version"] == 1 and readout["refit"] is False,
            "readout must be a frozen existing-head export",
        )
        require(
            model.phenotype_projection_digest == "sha256:" + sha(files["readout"]),
            "readout is not the independently reviewed projection",
        )
        require(
            readout["unit_id"] == ident
            and readout["task_package_digest"] == task.package.digest
            and readout["split_digest"] == split.digest
            and readout["model_spec_digest"] == model.model_spec.digest,
            "readout task/split/checkpoint identity mismatch",
        )
        require(
            readout["train_candidate_ids"] and set(readout["train_candidate_ids"]) <= train_ids,
            "readout training membership must lie entirely in official TRAIN",
        )
        genes = list(model.public_mapping.gene_axis)
        require(
            readout["feature_ids"] == genes and set(readout["mappings"]) == set(rows),
            "readout must cover the reviewed expression axis and every Hallmark",
        )
        for hallmark, mapping in readout["mappings"].items():
            coefficients = np.asarray(mapping["coefficients"], dtype=float)
            require(
                coefficients.shape == (len(genes),)
                and np.isfinite(coefficients).all()
                and np.isfinite(mapping["intercept"]),
                "invalid frozen readout coefficients",
            )
            mapping.update(
                phenotype=hallmark,
                feature_ids=genes,
                train_candidate_ids=readout["train_candidate_ids"],
                checkpoint_sha256=model.binding.checkpoint_sha256,
            )
            mapping["digest"] = digest(mapping)
        basal = ad.read_h5ad(files["basal"])
        require(
            basal.shape == (64, len(genes)) and basal.var_names.tolist() == genes,
            "formal basal matrix requires 64 cells on the reviewed STATE expression axis",
        )
        require(
            set(basal.obs["gene"].astype(str)) == {"non-targeting"}
            and set(basal.obs["cell_line"].astype(str)) == {cell.lower()},
            "basal context/control mismatch",
        )
        values = basal.X.data if hasattr(basal.X, "toarray") else basal.X
        require(np.isfinite(values).all(), "nonfinite basal matrix")
        training = ad.read_h5ad(files["train_prediction"])
        public_train = sorted(set(training.obs["gene"].astype(str)) - {"non-targeting"})
        require(
            public_train
            and set(public_train) <= train_ids
            and training.var_names.tolist() == genes
            and set(training.obs["cell_line"].astype(str)) == {cell.lower()}
            and "non-targeting" in set(training.obs["gene"].astype(str)),
            "public training predictions contain the wrong split, context or axis",
        )
        examples = json.loads(files["train_examples"].read_text())
        require(set(examples) == set(rows), "TRAIN examples must cover every Hallmark")
        for values in examples.values():
            require(
                values
                and all(
                    set(r) == {"pert", "mean_diff"}
                    and r["pert"] in train_ids
                    and type(r["mean_diff"]) in (int, float)
                    and np.isfinite(r["mean_diff"])
                    for r in values
                ),
                "invalid or non-TRAIN public examples",
            )
        analysis = AnalysisToolConfig.model_validate(read_yaml(files["analysis"]))
        require(
            analysis.max_result_bytes <= recipe.tools.max_observation_bytes,
            "analysis output exceeds the model observation budget",
        )
        if check_database:
            for start in range(0, len(candidates), recipe.database.max_candidates):
                evidence = db.retrieve(
                    DatabaseRetrieveInput(
                        candidate_ids=candidates[start : start + recipe.database.max_candidates],
                        sources=recipe.database.sources,
                        max_records_per_candidate=recipe.database.max_records,
                    )
                )
                require(
                    all(r["status"] != "unavailable" for r in evidence["results"]),
                    "snapshot misses a required candidate/source query; warm it before inference",
                )
        results.append(
            {
                "cell": cell,
                "unit_id": ident,
                "task": task,
                "rows": rows,
                "candidates": candidates,
                "files": files,
                "model": model,
                "readout": readout,
                "examples": examples,
                "analysis": analysis,
                "public_train": public_train,
                "gpu": str(spec["gpu"]),
                "evaluator": evaluator_path,
            }
        )
        records.append(
            {
                "cell": cell,
                "unit_id": ident,
                "candidates": len(candidates),
                "hallmarks": 50,
                "episodes": 100,
                "state_eligibility": eligibility.model_dump(mode="json"),
                "files": {k: sha(v) for k, v in files.items()},
                "binding": model.binding.model_dump(mode="json"),
            }
        )
    receipt = {
        "status": "preflight_passed",
        "recipe": recipe.model_dump(),
        "units": records,
        "runtime_sha256": sha(runtime_path),
        "unit_assets_sha256": sha(path("unit_assets")),
        "review_inventory_sha256": sha(path("review_inventory")),
        "database_sha256": sha(cache_file),
        "database_sources": recipe.database.sources,
        "episodes": recipe.episodes,
        "evaluator_ledger_root": str(path("evaluator_ledger_root")),
        "test_evaluated": False,
    }
    return runtime, results, db_config, receipt
