"""Offline scientific preflight; no TEST outcomes, optimizer, or external API."""

from __future__ import annotations

import json
import warnings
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


def load_assets(recipe, runtime_path, *, check_database=True, locked_prechecks=None):
    import anndata as ad
    import numpy as np
    from alphadiana.data_preprocess.bio.perturbhd.contracts import (
        PerturbHDSplitManifest,
        PerturbHDTaskBinding,
        load_contract,
    )
    from alphadiana.data_preprocess.bio.perturbhd.dataloader import (
        PerturbHDDatasetConfig,
        load_perturbhd_tasks,
    )
    from alphadiana.data_preprocess.bio.perturbhd.evaluator import build_final_evaluator
    from alphadiana.scorer.bio import load_packaged_bio_grading_config

    from alphaapollo.domains.bio.runtime.state_eligibility import (
        assess_state_eligibility,
        load_reviewed_state_models,
    )
    from alphaapollo.domains.bio.tools.database_retrieval import (
        DatabaseRetrievalConfig,
        DatabaseRetrieveInput,
        DatabaseRetriever,
    )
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
    from alphaapollo.domains.bio.tools.state_runtime import StateExecutionSettings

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
                "precheck_spec",
                "precheck_decision",
            },
            f"invalid unit assets for {cell}",
        )
        model = models[spec["model_id"]]
        eligibility = assess_state_eligibility(model, task)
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
        coverage = state_candidate_coverage(eligibility, candidates)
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
        expected = dict(
            task_id=ident,
            task_package_digest=task.package.digest,
            split_digest=split.digest,
            model_spec_digest=model.model_spec.digest,
            checkpoint_sha256="sha256:" + model.binding.checkpoint_sha256,
            readout_sha256=model.phenotype_projection_digest,
            feature_ids=tuple(genes),
            cell_context=cell.lower(),
            control_label="non-targeting",
            control_sha256="sha256:" + spec["basal"]["sha256"],
            predicted_cells_per_candidate=recipe.state.scout_cells_per_candidate,
            control_cells=recipe.state.controls_per_call,
        )
        decision_bytes, precheck_record = load_readout_precheck(
            spec_binding=spec["precheck_spec"],
            decision_binding=spec["precheck_decision"],
            base=file_base,
            expected=expected,
            mapper_values=readout,
            train_ids=train_ids,
            fit_ids=readout["train_candidate_ids"],
            target_ids=rows,
            locked_path=locked_prechecks[ident]["path"] if locked_prechecks is not None else None,
            locked_decision=locked_prechecks[ident]["decision"]
            if locked_prechecks is not None
            else None,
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
                "state_candidates": coverage["supported_candidate_ids"],
                "state_coverage": coverage,
                "files": files,
                "model": model,
                "readout": readout,
                "examples": examples,
                "analysis": analysis,
                "public_train": public_train,
                "gpu": str(spec["gpu"]),
                "evaluator": evaluator_path,
                "precheck_decision_bytes": decision_bytes,
                "readout_precheck": precheck_record,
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
                "state_coverage": coverage,
                "files": {k: sha(v) for k, v in files.items()},
                "binding": model.binding.model_dump(mode="json"),
                "readout_precheck": precheck_record,
            }
        )
    receipt = {
        "schema_version": 2,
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
        "state_coverage_policy": "allow-partial-with-warning-v1",
        "warnings": [
            r["state_coverage"]["warning"] for r in records if r["state_coverage"]["warning"]
        ],
    }
    return runtime, results, db_config, receipt


def state_candidate_coverage(eligibility, candidates):
    """Allow a partial STATE vocabulary while retaining every other eligibility check."""
    required = eligibility.coverage.required_perturbations
    missing = set(eligibility.coverage.missing_perturbations)
    require(
        set(required) == set(candidates) and missing <= set(candidates),
        "STATE coverage assessment does not match the frozen candidate index",
    )
    supported = [gene for gene in candidates if gene not in missing]
    unsupported = [gene for gene in candidates if gene in missing]
    require(supported, "STATE supports none of this task's candidates")
    for name in ("context", "input_contract", "axes", "licenses"):
        check = getattr(eligibility, name)
        require(check.status == "passed", f"STATE {name}: {check.reason}")
    split = eligibility.split_overlap
    require(
        not split.train_overlap and not split.validation_overlap,
        "frozen task perturbations overlap STATE training or validation membership",
    )
    require(
        set(split.unclassified) <= missing and set(supported) <= set(split.test_members),
        "STATE-supported candidates have unresolved split membership",
    )
    message = None
    if unsupported:
        message = (
            f"{eligibility.unit_id}: STATE partial coverage: "
            f"{len(supported)}/{len(candidates)} candidates supported; "
            f"{len(unsupported)} unsupported candidates remain in final output and grading. "
            "STATE inference is limited to supported candidates."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return {
        "status": "partial" if unsupported else "complete",
        "supported_candidate_ids": supported,
        "unsupported_candidate_ids": unsupported,
        "supported_count": len(supported),
        "unsupported_count": len(unsupported),
        "warning": message,
    }


def load_readout_precheck(
    *,
    spec_binding,
    decision_binding,
    base,
    expected,
    mapper_values,
    train_ids,
    fit_ids,
    target_ids,
    locked_path=None,
    locked_decision=None,
):
    """Consume Diana's saved decision using resolved task/method identities only."""
    try:
        from alphadiana.data_preprocess.bio.state_readout_precheck import (
            EvidenceFile,
            StateReadoutBinding,
            StateReadoutPrecheckSpec,
            load_precheck_decision,
        )
    except ImportError as exc:
        raise ValueError(
            "install the compatible Diana provider exposing content-based precheck v2"
        ) from exc
    require(
        StateReadoutPrecheckSpec.model_fields["schema_version"].default == 2,
        "install the compatible Diana provider exposing content-based precheck v2",
    )
    spec_ref = EvidenceFile.model_validate(spec_binding)
    decision_ref = EvidenceFile.model_validate(decision_binding)
    require(
        spec_ref.format == decision_ref.format == "json", "precheck bindings require JSON format"
    )
    spec_path = base / spec_ref.path
    spec = StateReadoutPrecheckSpec.model_validate_json(spec_ref.read(base))
    require(
        set(spec.train_ids) == set(train_ids)
        and spec.fit_ids == tuple(fit_ids)
        and set(spec.target_ids) == set(target_ids),
        "precheck official TRAIN, frozen fit membership or target axis mismatch",
    )
    if locked_path is None:
        path = base / decision_ref.path
        expected_decision = json.loads(decision_ref.read(base))
    else:
        require(
            isinstance(locked_decision, dict), "locked snapshot requires captured decision values"
        )
        from alphacore.storage import read_bytes
        from alphadiana.bio.content import require_json_content

        approved_path = base / decision_ref.reference_path
        approved = read_bytes(approved_path.parent, approved_path.name, limit=32 * 1024**2)
        require_json_content(approved, locked_decision)
        path, expected_decision = locked_path, locked_decision
    decision = load_precheck_decision(
        path,
        expected_decision=expected_decision,
        expected_spec=spec,
        expected_binding=StateReadoutBinding(**expected),
        expected_mapper_values=mapper_values,
        evidence_base=spec_path.parent,
        archive_base=(base / decision_binding["path"]).parent,
    )
    record = {
        "path": f"readout-prechecks/{decision.spec.binding.task_id}.json",
        "decision": decision.model_dump(mode="json"),
    }
    payload = decision.model_dump_json().encode()
    require(len(payload) <= 32 * 1024**2, "normalized precheck decision exceeds its byte budget")
    return payload, record
