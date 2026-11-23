"""Build editor defaults from both Bio launchers and their configuration models."""

import json
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

import yaml

from alphaapollo.domains.bio.tools import BIO_TOOL_IDS, PathwayEnrichmentProfile
from alphaapollo.domains.bio.tools.database_retrieval import DatabaseName, DatabaseSourceConfig
from alphaapollo.domains.bio.tools.database_sources import RATE_CEILINGS
from alphaapollo.domains.bio.tools.research_protocol import (
    RESEARCH_TOOL_IDS,
    ResearchProtocolConfig,
)
from alphaapollo.workflows.config import compose_config_mapping
from examples.bio.config import (
    DATASET_IDS,
    NAMED_PROFILES,
    bio_grading_mapping,
    load_gene_discovery_run_config,
)
from examples.bio.frozen_ranking.config import ReasoningEffort
from examples.bio.run_agent_only import AgentOnlyConfig
from examples.bio.tool_config import (
    ADAPTIVE_TOOLS,
    ANALYSIS_TOOLS,
    AnalysisToolConfig,
    TargetScoringConfig,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "configs"


def _starter_value(value: Any) -> Any:
    """Expand sample env expressions without reading the editor host's environment."""
    if isinstance(value, dict):
        return {key: _starter_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_starter_value(item) for item in value]
    if isinstance(value, str) and value.startswith("${oc.env:") and value.endswith("}"):
        name, separator, fallback = value[9:-1].partition(",")
        return fallback if separator else f"./{name.lower()}"
    return value


def _gene_starter() -> tuple[dict[str, Any], dict[str, Any]]:
    source = EXAMPLES / "gene_discovery.yaml"
    example = yaml.safe_load(source.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="bio-settings-") as directory:
        staged = Path(directory) / source.name
        staged.write_text(
            yaml.safe_dump(_starter_value(example), sort_keys=False), encoding="utf-8"
        )
        qwen = Path(directory) / "gene_discovery_qwen.yaml"
        qwen.write_text((EXAMPLES / qwen.name).read_text(encoding="utf-8"), encoding="utf-8")
        resolved = load_gene_discovery_run_config(qwen, validate_inputs=False)

    config = resolved.to_mapping()
    for key in ("state_model_dir", "perturbhd_parquet", "gpu", "dataset_id"):
        config["inputs"][key] = example["inputs"][key]
    # These paths resolve relative to a possibly relocated download.
    config["inputs"]["state_model_binding"] = "${oc.env:BIO_STATE_MODEL_BINDING}"
    config["retrieval"]["cache_dir"] = "${oc.env:BIO_DATABASE_CACHE,./runs/bio/database-cache}"
    config["output"]["directory"] = "${oc.env:BIO_RUN_DIR,./runs/bio/gene-discovery}"
    config.setdefault("research_protocol", None)
    config["runtime"]["audit"] = resolved.pi_audit.to_mapping()
    return config, bio_grading_mapping(resolved.experiment.grading)


def _analysis_starter() -> dict[str, Any]:
    pathway = {
        "revision": "example",
        "gene_sets": {"SET-A": ["G1"]},
        "universe_gene_ids": ["G1", "G2"],
        "genes_per_direction": 50,
        "min_overlap": 1,
    }
    if set(pathway) != set(signature(PathwayEnrichmentProfile).parameters):
        raise ValueError("update the editor's pathway profile fields to match the launcher")
    example = AnalysisToolConfig(
        image="example/analysis@sha256:" + "0" * 64,
        candidate_column="gene",
        cell_context_column="cell_type",
        control_label="non-targeting",
        pathway_profile=pathway,
    ).model_dump(mode="json")
    example["image"] = ""
    return example


def build_catalog() -> dict[str, Any]:
    """Return the launcher settings and optional blocks used by the offline editor."""
    gene, grading = _gene_starter()
    agent = AgentOnlyConfig.model_validate(
        compose_config_mapping(EXAMPLES / "agent_only_qwen.yaml")
    ).model_dump(mode="json")
    agent["prompts"] = gene["experiment"]["prompts"].copy()
    agent["output_directory"] = "./runs/bio/agent-only-qwen"
    sources = gene["retrieval"]["sources"]
    # Include supported sources even when an example elects to omit them.
    for name in get_args(DatabaseName):
        sources.setdefault(name, DatabaseSourceConfig(enabled=False).model_dump(mode="json"))
    models = json.loads((EXAMPLES / "pi_qwen_models.json").read_text(encoding="utf-8"))
    ((provider, definition),) = models["providers"].items()
    model = f"{provider}/{definition['models'][0]['id']}"
    if agent["model"] != model or gene["experiment"]["model"]["name"] != model:
        raise ValueError("Pi model definition must match both Bio Qwen examples")
    ranking = yaml.safe_load((EXAMPLES / "frozen_ranking_k562.yaml").read_text(encoding="utf-8"))
    if ranking["runtime"]["model"] != model:
        raise ValueError("Pi model definition must match the frozen ranking example")
    return {
        "ranking": ranking,
        "gene": gene,
        "agent": agent,
        "gateway": {"id": provider, "config": definition},
        "reasoningEfforts": get_args(ReasoningEffort),
        "optional": {
            "analysis": _analysis_starter(),
            "retrieval": gene["retrieval"],
            "research_protocol": ResearchProtocolConfig().model_dump(mode="json"),
            "target_scoring": TargetScoringConfig().model_dump(mode="json"),
        },
        "datasets": DATASET_IDS,
        "memoryProfiles": sorted(set(NAMED_PROFILES) - {"off"}),
        "analysisTools": sorted(ANALYSIS_TOOLS),
        "geneTools": sorted(ADAPTIVE_TOOLS | set(RESEARCH_TOOL_IDS)),
        "researchTools": list(RESEARCH_TOOL_IDS),
        "agentTools": sorted(set(BIO_TOOL_IDS) - {"state_predict", "benchmark_validate"}),
        "rateCeilings": RATE_CEILINGS,
        "grading": grading,
    }
