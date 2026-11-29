"""Tests for packaged Bio experiment composition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio import (
    validate_gene_discovery_binding,
    validate_gene_discovery_dataset,
)

from examples.bio.config import (
    BioExperimentConfig,
    GeneDiscoveryRunConfig,
    bio_grading_mapping,
    load_bio_experiment_config,
)

REPO = Path(__file__).resolve().parents[4]


def test_database_config_is_resolved_and_requires_a_tool_grant(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["experiment"]["tools"].append("bio_database_retrieve")
    raw["retrieval"] = {"cache_dir": "shared-database-cache", "sources": {"uniprot": {}}}
    config = GeneDiscoveryRunConfig.from_mapping(
        raw, source=tmp_path / "recipe.yaml", validate_inputs=False
    )
    assert config.retrieval.cache_dir == str(tmp_path / "shared-database-cache")
    assert config.to_mapping()["retrieval"]["sources"]["uniprot"]["enabled"] is True
    raw["experiment"]["tools"].remove("bio_database_retrieve")
    with pytest.raises(ValueError, match="retrieval binding"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "recipe.yaml", validate_inputs=False
        )


def test_functional_database_config_round_trips_license_and_replay_mode(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["experiment"]["tools"].append("bio_database_retrieve")
    raw["retrieval"] = {
        "cache_dir": "captured-cache",
        "mode": "replay",
        "sources": {
            "reactome": {},
            "go": {},
            "hpa": {},
            "kegg": {"usage": "academic", "license_accepted": True},
        },
    }
    cfg = GeneDiscoveryRunConfig.from_mapping(
        raw, source=tmp_path / "recipe.yaml", validate_inputs=False
    )
    resolved = cfg.to_mapping()["retrieval"]
    assert resolved["mode"] == "replay"
    assert resolved["cache_dir"] == str(tmp_path / "captured-cache")
    assert resolved["sources"]["kegg"]["license_accepted"] is True
    assert set(resolved["sources"]) == {"reactome", "go", "hpa", "kegg"}


def test_startup_preflight_precedes_preparation_and_removes_unusable_retrieval(
    tmp_path, monkeypatch
):
    from examples.bio import gene_discovery

    raw = _run_mapping(tmp_path)
    raw["experiment"]["tools"].append("bio_database_retrieve")
    raw["retrieval"] = {"cache_dir": "cache", "sources": {"uniprot": {"enabled": False}}}
    cfg = GeneDiscoveryRunConfig.from_mapping(
        raw, source=tmp_path / "recipe.yaml", validate_inputs=False
    )
    monkeypatch.setattr(gene_discovery, "load_state_model_binding", lambda _: None)

    def prepare(paths, *, reuse_state_output, require_released_prediction=True):
        assert (cfg.inputs.run_dir / "database-preflight.json").is_file()
        assert require_released_prediction is False
        return object()

    def adaptive(*args, **kwargs):
        assert "bio_database_retrieve" not in kwargs["tool_ids"]
        assert kwargs["retrieval"] is None
        assert kwargs["database_report"]["active_sources"] == []
        return cfg.inputs.run_dir / "demo_run.json"

    monkeypatch.setattr(gene_discovery, "prepare_gene_discovery_inputs", prepare)
    monkeypatch.setattr(gene_discovery, "_run_adaptive_gene_discovery", adaptive)
    result = gene_discovery.run_gene_discovery(
        cfg.inputs,
        inference_budget=cfg.inference_budget,
        rounds=cfg.experiment.rounds,
        tool_ids=cfg.experiment.tool_ids,
        retrieval=cfg.retrieval,
    )
    assert result.name == "demo_run.json"


@pytest.mark.parametrize("with_released_prediction", [True, False])
def test_raw_adaptive_run_explains_older_diana_when_prediction_is_absent(
    tmp_path, monkeypatch, with_released_prediction
):
    from examples.bio import gene_discovery

    cfg = GeneDiscoveryRunConfig.from_mapping(
        _run_mapping(tmp_path), source=tmp_path / "recipe.yaml", validate_inputs=False
    )
    prediction = cfg.inputs.state_model_dir / "eval_best.ckpt" / "adata_pred.h5ad"
    if with_released_prediction:
        prediction.parent.mkdir(parents=True)
        prediction.touch()
    prepared = object()

    def prepare(paths, *, reuse_state_output):
        assert prediction.is_file()
        return prepared

    def adaptive(paths, prepared_inputs, **kwargs):
        assert prepared_inputs is prepared
        return cfg.inputs.run_dir / "demo_run.json"

    monkeypatch.setattr(gene_discovery, "load_state_model_binding", lambda _: None)
    monkeypatch.setattr(gene_discovery, "prepare_gene_discovery_inputs", prepare)
    monkeypatch.setattr(gene_discovery, "_run_adaptive_gene_discovery", adaptive)
    if with_released_prediction:
        result = gene_discovery.run_gene_discovery(
            cfg.inputs, inference_budget=cfg.inference_budget, pi_environment={}
        )
        assert result == cfg.inputs.run_dir / "demo_run.json"
    else:
        with pytest.raises(RuntimeError, match="requires an AlphaDiana build"):
            gene_discovery.run_gene_discovery(
                cfg.inputs, inference_budget=cfg.inference_budget, pi_environment={}
            )


_DATASETS_BY_CONTEXT = {
    "k562": "replogle_k562_essential_full",
    "rpe1": "replogle_rpe1_essential_full",
    "hepg2": "nadig_hepg2_essential_full",
    "jurkat": "nadig_jurkat_essential_full",
}


def test_gene_and_drug_configs_share_grading_but_declare_distinct_tools() -> None:
    gene = load_bio_experiment_config("gene_discovery")
    drug = load_bio_experiment_config("drug_discovery")

    assert gene.rounds == drug.rounds == 15
    assert gene.model == drug.model == "gpt-5.6-sol"
    assert gene.reasoning_effort == drug.reasoning_effort == "high"
    assert gene.grading == drug.grading
    assert gene.tool_ids == ("state_predict",)
    assert drug.tool_ids == ("compound_profile", "compound_similarity")


def test_experiment_config_rejects_a_task_grader_budget_mismatch() -> None:
    raw = {
        "task": {
            "type": "gene_discovery",
            "rounds": 15,
            "proposal_budget_fraction": 0.10,
        },
        "model": {"name": "gpt-5.6-sol", "reasoning_effort": "high"},
        "tools": ["state_predict"],
        "grading": "bio_perturb_hd",
    }

    with pytest.raises(ValueError, match="budget fractions must match"):
        BioExperimentConfig.from_mapping(raw)


def _run_mapping(tmp_path: Path) -> dict[str, object]:
    return {
        "version": 3,
        "experiment": {
            "task": {
                "type": "gene_discovery",
                "rounds": 15,
                "proposal_budget_fraction": 0.05,
            },
            "model": {"name": "gpt-5.6-sol", "reasoning_effort": "high"},
            "tools": ["state_predict"],
            "grading": "bio_perturb_hd",
        },
        "inputs": {
            "state_model_dir": "model",
            "state_model_binding": "binding.yaml",
            "dataset_id": "replogle_k562_essential_full",
            "perturbhd_parquet": "perturbhd.parquet",
            "gpu": "6",
            "cells_per_perturbation": 8,
        },
        "inference_budget": {
            "total_candidate_cells": 4000,
            "max_state_calls": 15,
            "max_cells_per_candidate": 64,
            "seed_schedule": list(range(42, 57)),
        },
        "runtime": {"agent": "codex_via_pi", "session": {"timeout_s": 600}},
        "memory": {
            "mode": "off",
            "profile": "semantic",
            "cross_run": False,
            "backend": None,
            "backend_config": None,
        },
        "output": {"directory": "run"},
    }


def test_diana_scoring_recipe_round_trips_with_legacy_defaults(tmp_path):
    raw = _run_mapping(tmp_path)
    source = tmp_path / "gene.yaml"
    old = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    recipe = bio_grading_mapping(old.experiment.grading)
    raw["experiment"]["grading"] = recipe
    equivalent = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert equivalent.digest == old.digest
    assert equivalent.to_mapping()["experiment"]["grading"] == "bio_perturb_hd"

    raw["experiment"]["task"]["proposal_budget_fraction"] = 0.1
    recipe["options"]["metrics"].update(budget_fraction=0.1, fdr_target=0.15)
    recipe["options"]["validation"]["max_calls"] = 2
    recipe["options"]["sandbox"].update(
        timeout_seconds=7,
        max_input_bytes=65536,
        max_output_bytes=4096,
        memory="512m",
        pids_limit=16,
    )
    configured = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert (
        configured.digest != old.digest
        and configured.experiment.grading.digest != old.experiment.grading.digest
    )
    assert configured.to_mapping()["experiment"]["grading"] == recipe
    sandbox = configured.experiment.grading.sandbox
    assert sandbox.timeout_seconds == 7 and sandbox.max_input_bytes == 65536
    assert sandbox.max_output_bytes == 4096 and sandbox.memory == "512m"
    assert sandbox.pids_limit == 16 and configured.experiment.grading.validation_max_calls == 2

    recipe["options"]["sandbox"]["memory"] = "unlimited"
    with pytest.raises(ValueError, match="bounded size"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    recipe["options"]["sandbox"]["memory"] = "512m"
    recipe["options"]["sandbox"]["entrypoint"] = "/opt/different-program"
    with pytest.raises(ValueError, match="match the packaged evaluator"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)


def test_gene_run_config_resolves_paths_and_has_stable_digest(tmp_path: Path) -> None:
    source = tmp_path / "configs" / "gene.yaml"
    config = GeneDiscoveryRunConfig.from_mapping(
        _run_mapping(tmp_path), source=source, validate_inputs=False
    )

    assert config.inputs.state_model_dir == source.parent / "model"
    assert config.inputs.dataset_id == "replogle_k562_essential_full"
    assert config.inputs.run_dir == source.parent / "run"
    assert config.inputs.gpu == "6"
    assert config.inference_budget.max_state_calls == 15
    assert (
        config.digest
        == GeneDiscoveryRunConfig.from_mapping(
            config.to_mapping(), source=source, validate_inputs=False
        ).digest
    )


def test_gene_run_config_requires_prediction_only_for_target_scoring(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    raw["target_scoring"] = None
    source = tmp_path / "gene.yaml"
    checkpoint = tmp_path / "model" / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test checkpoint")
    binding = load_state_model_binding(
        REPO / "alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
    )
    model_spec = binding.model_spec.model_copy(
        update={"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    )
    runtime_binding = binding.runtime_binding.model_copy(
        update={"model_spec_digest": model_spec.digest}
    )
    binding = binding.model_copy(
        update={"model_spec": model_spec, "runtime_binding": runtime_binding}
    )
    (tmp_path / "binding.yaml").write_text(binding.model_dump_json(), encoding="utf-8")
    raw["inputs"]["perturbhd_parquet"] = "replogle_k562_essential_full-h.all-all.pq"
    (tmp_path / raw["inputs"]["perturbhd_parquet"]).touch()
    evaluation_dir = tmp_path / "model" / "eval_best.ckpt"
    evaluation_dir.mkdir()
    real = evaluation_dir / "adata_real.h5ad"
    real.write_bytes(b"\x89HDF\r\n\x1a\n")
    prediction = evaluation_dir / "adata_pred.h5ad"

    assert GeneDiscoveryRunConfig.from_mapping(raw, source=source).target_scoring is None
    prediction.write_bytes(b"not HDF5")
    assert GeneDiscoveryRunConfig.from_mapping(raw, source=source).target_scoring is None

    raw["target_scoring"] = {"method": "train_ridge", "alphas": [1.0]}
    with pytest.raises(ValueError, match=r"not HDF5: .*adata_pred\.h5ad"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source)
    prediction.unlink()
    with pytest.raises(FileNotFoundError, match=r"adata_pred\.h5ad"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source)

    raw["target_scoring"] = None
    real.unlink()
    with pytest.raises(FileNotFoundError, match=r"adata_real\.h5ad"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source)


def test_research_protocol_budget_round_trip_and_no_protocol_digest_compatibility(tmp_path):
    from examples.bio.tool_config import effective_adaptive_tools

    raw = _run_mapping(tmp_path)
    source = tmp_path / "gene.yaml"
    baseline = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    raw["research_protocol"] = None
    absent = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert baseline.digest == absent.digest
    assert "research_protocol" not in absent.to_mapping()
    assert effective_adaptive_tools(absent.experiment.tool_ids, None) == ("state_predict",)
    with pytest.raises(ValueError, match="require research_protocol"):
        effective_adaptive_tools(("state_predict", "record_experiment_plan"), None)
    raw["research_protocol"] = {"name": "hypothesis_loop_v1", "max_tool_calls_per_inference": 25}
    configured = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert configured.research_protocol.max_tool_calls_per_inference == 25
    assert configured.inference_budget.max_state_calls == 15
    assert configured.digest != baseline.digest
    assert (
        GeneDiscoveryRunConfig.from_mapping(
            configured.to_mapping(), source=source, validate_inputs=False
        ).digest
        == configured.digest
    )
    assert effective_adaptive_tools(
        configured.experiment.tool_ids, configured.research_protocol
    ) == ("state_predict", "record_experiment_plan", "record_experiment_interpretation")
    raw["experiment"]["tools"] = ["state_predict", "artifact_get"]
    expanded = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert effective_adaptive_tools(expanded.experiment.tool_ids, expanded.research_protocol) == (
        "state_predict",
        "artifact_get",
        "record_experiment_plan",
        "record_experiment_interpretation",
    )


def test_research_protocol_accepts_all_adaptive_tool_kinds(tmp_path):
    from examples.bio.tool_config import ADAPTIVE_TOOLS, effective_adaptive_tools

    raw = _run_mapping(tmp_path)
    raw["research_protocol"] = {"max_tool_calls_per_inference": 40}
    raw["experiment"]["tools"] = sorted(ADAPTIVE_TOOLS)
    raw["retrieval"] = {"cache_dir": "cache", "mode": "replay", "sources": {"reactome": {}}}
    raw["analysis"] = {
        "image": "analysis@sha256:" + "a" * 64,
        "candidate_column": "gene",
        "cell_context_column": "cell_type",
        "control_label": "non-targeting",
        "pathway_profile": {
            "revision": "test-v1",
            "gene_sets": {"pathway": ["G1"]},
            "universe_gene_ids": ["G1", "G2"],
        },
    }
    cfg = GeneDiscoveryRunConfig.from_mapping(
        raw, source=tmp_path / "config.yaml", validate_inputs=False
    )
    tools = effective_adaptive_tools(cfg.experiment.tool_ids, cfg.research_protocol)
    assert set(tools) == ADAPTIVE_TOOLS | {
        "record_experiment_plan",
        "record_experiment_interpretation",
    }
    assert len(tools) == len(set(tools))
    assert effective_adaptive_tools(tools, cfg.research_protocol) == tools
    for invalid, message in (
        (("artifact_get",), "requires state_predict"),
        (("state_predict", "state_predict"), "unique"),
        (("state_predict", "benchmark_validate"), "unsupported"),
        (("state_predict", "unknown_tool"), "unsupported"),
    ):
        with pytest.raises(ValueError, match=message):
            effective_adaptive_tools(invalid, cfg.research_protocol)


def test_research_protocol_example_resolves_shared_yaml(monkeypatch):
    from examples.bio.config import load_gene_discovery_run_config

    monkeypatch.setenv("BIO_STATE_MODEL_DIR", "/operator/state-model")
    monkeypatch.setenv("BIO_STATE_MODEL_BINDING", "/operator/state-model-binding.yaml")
    monkeypatch.setenv("BIO_PERTURBHD_PARQUET", "/operator/perturbhd.parquet")
    source = Path(__file__).resolve().parents[4] / "examples/bio/configs/research_protocol.yaml"
    configured = load_gene_discovery_run_config(source, validate_inputs=False)
    assert configured.research_protocol.max_tool_calls_per_inference == 20
    assert configured.experiment.rounds == configured.inference_budget.max_state_calls == 3
    assert configured.inference_budget.seed_schedule == (42, 43, 44)
    assert "bio_database_retrieve" in configured.experiment.tool_ids
    assert "response_analyze" in configured.experiment.tool_ids
    assert configured.retrieval is not None and configured.analysis is None


def test_prompt_overrides_are_resolved_and_change_run_identity(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    source = tmp_path / "gene.yaml"
    baseline = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    raw["experiment"]["prompts"] = {"evidence_only_instruction": "Use boundary evidence."}
    changed = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert changed.experiment.prompts.evidence_only_instruction == "Use boundary evidence."
    assert changed.experiment.prompts.system == baseline.experiment.prompts.system
    assert changed.digest != baseline.digest
    changed.write_provenance()
    resolved = changed.to_mapping()
    assert "Use boundary evidence." in (changed.inputs.run_dir / "resolved-config.yaml").read_text()
    assert (
        GeneDiscoveryRunConfig.from_mapping(
            resolved,
            source=source,
            validate_inputs=False,
        ).digest
        == changed.digest
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"system": ""},
        {"unknown": "text"},
        {"user_template": "Missing public state"},
        {"user_template": "{unsupported}"},
        {"system": 12},
    ],
)
def test_invalid_prompt_configuration_fails_before_execution(tmp_path, overrides) -> None:
    raw = _run_mapping(tmp_path)
    raw["experiment"]["prompts"] = overrides
    with pytest.raises(ValueError):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


@pytest.mark.parametrize("agent", ["codex_via_pi", "pi"])
def test_configured_launcher_passes_resolved_prompts(tmp_path, monkeypatch, agent) -> None:
    from examples.bio import run_gene_discovery as launcher

    raw = _run_mapping(tmp_path)
    raw["experiment"]["prompts"] = {"system": "Configured role"}
    raw["runtime"]["agent"] = agent
    if agent == "pi":
        raw["experiment"]["model"].update(
            name="qwen-gateway/qwen3.8-27b-fp8", reasoning_effort="off"
        )
    config = GeneDiscoveryRunConfig.from_mapping(
        raw,
        source=tmp_path / "gene.yaml",
        validate_inputs=False,
    )
    received = {}

    def run(inputs, **kwargs):
        received.update(kwargs)
        return inputs.run_dir / "demo_run.json"

    monkeypatch.setattr(launcher, "load_gene_discovery_run_config", lambda _, **kwargs: config)
    monkeypatch.setattr(launcher, "run_gene_discovery", run)
    assert launcher.main(["--config", str(tmp_path / "gene.yaml")]) == 0
    assert received["prompts"] == config.experiment.prompts
    assert received["config_digest"] == config.digest
    assert received["agent"] == agent
    assert received["model"] == config.experiment.model


def test_gene_audit_rejects_codex_via_pi_during_config_validation(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["runtime"]["audit"] = {"enabled": True}
    with pytest.raises(ValueError, match="requires runtime.agent='pi'"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )
    assert not (tmp_path / "run").exists()


def test_gene_audit_preflights_ambient_native_model_before_accessing_inputs(tmp_path, monkeypatch):
    from alphaapollo.reasoning.agents.external.agents import pi as pi_session

    raw = _run_mapping(tmp_path)
    raw["experiment"]["model"]["name"] = "fixture/model"
    raw["runtime"].update(agent="pi", audit={"enabled": True})
    observed = []

    def probe(**kwargs):
        observed.append(kwargs)
        return "openai-responses"

    monkeypatch.setattr(pi_session, "probe_pi_model_api", probe)
    environment = {"PI_CODING_AGENT_DIR": str(tmp_path / "agent-config")}
    with pytest.raises(ValueError, match="requires the openai-completions API"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", pi_environment=environment
        )
    assert observed == [{"provider": "fixture", "model": "fixture/model", "env": environment}]
    assert not (tmp_path / "run").exists()


def test_completed_audit_export_retries_without_rerunning_work(tmp_path, monkeypatch, capsys):
    from examples.bio import pi_audit
    from examples.bio import run_gene_discovery as launcher

    raw = _run_mapping(tmp_path)
    raw["experiment"]["model"]["name"] = "fixture/model"
    raw["runtime"].update(agent="pi", audit={"enabled": True, "diana_results_dir": "results"})
    config_path = tmp_path / "gene.yaml"
    config = GeneDiscoveryRunConfig.from_mapping(raw, source=config_path, validate_inputs=False)
    launched = []

    def run(inputs, *, pi_audit_directory, **kwargs):
        launched.append(pi_audit_directory)
        session = pi_audit_directory / "pi-test"
        session.mkdir()
        (session / "task.json").write_text(json.dumps({"task_id": "t", "pi_run_id": "attempt"}))
        (session / "events.jsonl").write_text("")
        result = inputs.run_dir / "demo_run.json"
        result.write_text("{}")
        return result

    def fail_index_publication(*args):
        raise OSError("fixture index publication failure")

    monkeypatch.setattr(launcher, "load_gene_discovery_run_config", lambda _, **kwargs: config)
    monkeypatch.setattr(launcher, "run_gene_discovery", run)
    with monkeypatch.context() as patch:
        patch.setattr(pi_audit.os, "link", fail_index_publication)
        with pytest.raises(OSError, match="fixture index publication failure"):
            launcher.main(["--config", str(config_path)])
    first = capsys.readouterr()
    (audit,) = launched
    assert first.out.strip() == str(config.inputs.run_dir / "demo_run.json")
    assert str(audit) in first.err and "--export-audit" in first.err

    results = tmp_path / "results"
    with pytest.raises(ValueError, match="no Gene Discovery completion record"):
        launcher.main(["--export-audit", str(audit.parent), "--diana-results-dir", str(results)])
    assert launcher.main(["--export-audit", str(audit), "--diana-results-dir", str(results)]) == 0
    published = results / f"{audit.name}.jsonl"
    assert capsys.readouterr().out.strip() == str(published)
    assert json.loads(published.read_text())["attempt_id"] == "attempt"
    assert launched == [audit]


def test_gene_run_config_rejects_unknown_and_legacy_precomputed_fields(
    tmp_path: Path,
) -> None:
    raw = _run_mapping(tmp_path)
    raw["extra"] = True
    with pytest.raises(ValueError, match="contain exactly"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=tmp_path / "gene.yaml")

    raw = _run_mapping(tmp_path)
    inputs = raw["inputs"]
    assert isinstance(inputs, dict)
    inputs["precomputed_state_output"] = "state.h5ad"
    with pytest.raises(ValueError, match="contain exactly"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_gene_run_config_rejects_unknown_perturbhd_dataset(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    inputs = raw["inputs"]
    assert isinstance(inputs, dict)
    inputs["dataset_id"] = "unknown"

    with pytest.raises(ValueError, match="inputs.dataset_id"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_gene_run_config_rejects_inference_budget_that_cannot_cover_rounds(
    tmp_path: Path,
) -> None:
    raw = _run_mapping(tmp_path)
    budget = raw["inference_budget"]
    assert isinstance(budget, dict)
    budget["max_state_calls"] = 2
    budget["seed_schedule"] = [42, 43]

    with pytest.raises(ValueError, match="total STATE calls"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "gene.yaml", validate_inputs=False
        )


def test_all_packaged_state_bindings_match_their_perturbhd_dataset() -> None:
    bindings = REPO / "alphaapollo/configs/domains/bio/state/models"

    for path in sorted(bindings.glob("state-*.yaml")):
        binding = load_state_model_binding(path)
        validate_gene_discovery_binding(
            binding,
            _DATASETS_BY_CONTEXT[binding.model_spec.cell_context],
        )


def test_state_binding_rejects_a_different_perturbhd_context() -> None:
    binding = load_state_model_binding(
        REPO / "alphaapollo/configs/domains/bio/state/models/state-fewshot-hepg2.yaml"
    )

    with pytest.raises(ValueError, match="model context does not match"):
        validate_gene_discovery_binding(binding, "replogle_k562_essential_full")


def test_perturbhd_dataset_id_rejects_a_different_analysis_file(tmp_path: Path) -> None:
    parquet = tmp_path / "replogle_rpe1_essential_full-h.all-all.pq"

    with pytest.raises(ValueError, match="parquet does not match dataset_id"):
        validate_gene_discovery_dataset("replogle_k562_essential_full", parquet)


def test_analysis_tool_bindings_round_trip_through_yaml_config(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    raw["experiment"]["tools"] = ["state_predict", "differential_expression", "artifact_get"]
    with pytest.raises(ValueError, match="analysis bindings"):
        GeneDiscoveryRunConfig.from_mapping(
            raw, source=tmp_path / "run.yaml", validate_inputs=False
        )
    raw["analysis"] = {
        "image": "localhost/analysis@sha256:" + "a" * 64,
        "candidate_column": "gene",
        "cell_context_column": "cell_line",
        "control_label": "control",
        "max_result_bytes": 16 * 1024 * 1024,
        "pathway_profile": {
            "revision": "test-v1",
            "gene_sets": {"pathway": ["A", "B"]},
            "universe_gene_ids": ["A", "B", "C"],
            "genes_per_direction": 50,
            "min_overlap": 1,
        },
    }
    parsed = GeneDiscoveryRunConfig.from_mapping(
        raw, source=tmp_path / "run.yaml", validate_inputs=False
    )
    assert parsed.to_mapping()["analysis"] == raw["analysis"]
    assert parsed.experiment.tool_ids == (
        "state_predict",
        "differential_expression",
        "artifact_get",
    )


def test_target_scoring_and_output_boundary_round_trip(tmp_path):
    raw = _run_mapping(tmp_path)
    raw["target_scoring"] = {"method": "train_ridge", "alphas": [0.1, 1.0, 10.0]}
    raw["experiment"]["task"]["proposal_top_k"] = 7
    source = tmp_path / "run.yaml"
    parsed = GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    assert parsed.experiment.proposal_top_k == 7
    assert parsed.to_mapping()["target_scoring"] == raw["target_scoring"]
    assert (
        GeneDiscoveryRunConfig.from_mapping(
            parsed.to_mapping(), source=source, validate_inputs=False
        ).digest
        == parsed.digest
    )
    raw["experiment"]["task"]["proposal_top_k"] = 0
    with pytest.raises(ValueError, match="proposal_top_k"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
    raw["experiment"]["task"]["proposal_top_k"] = None
    raw["target_scoring"]["alphas"] = [-1.0]
    with pytest.raises(ValueError, match="positive"):
        GeneDiscoveryRunConfig.from_mapping(raw, source=source, validate_inputs=False)
