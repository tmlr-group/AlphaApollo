"""Run one real external-model call against a constructed VC-derived DE fixture.

This is a tool-call smoke, not biological or benchmark evidence.  The fixture
has the same artifact shape expected from the planned differential-expression
tool, so it tests whether a model can discover and call ``pathway_enrich``
without receiving any host-only configuration identifier.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.tools.bio import (
    BioScientificToolExecutor,
    PathwayEnrichmentProfile,
    create_analysis_sandbox_suite,
)
from alphaapollo.common.execution.tools.bio.mcp import bio_external_bridge
from alphaapollo.reasoning.runtime import AgentTask

from .agent import build_bio_external_agent_runtime

_DE_FIXTURE = {
    "schema_version": 1,
    "kind": "differential_expression_evidence",
    "revision": "constructed-vc-de-v1",
    "data": {
        "rows": [
            {"candidate_id": "PERT_A", "gene_id": "STAT1", "effect_size": 4.0},
            {"candidate_id": "PERT_A", "gene_id": "IRF1", "effect_size": 3.0},
            {"candidate_id": "PERT_A", "gene_id": "ISG15", "effect_size": 2.0},
            {"candidate_id": "PERT_A", "gene_id": "MKI67", "effect_size": -4.0},
            {"candidate_id": "PERT_A", "gene_id": "PCNA", "effect_size": -3.0},
            {"candidate_id": "PERT_A", "gene_id": "ACTB", "effect_size": 0.1},
        ],
        "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
    },
}
_GENE_SETS = {
    "HALLMARK_INTERFERON_GAMMA_RESPONSE": ["STAT1", "IRF1", "ISG15"],
    "HALLMARK_E2F_TARGETS": ["MKI67", "PCNA"],
    "HALLMARK_APOPTOSIS": ["BAX", "CASP3"],
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _tool_call_arguments(arguments: Any) -> dict[str, Any]:
    """Normalize the JSON-string or mapping forms emitted by external runtimes."""

    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(parsed, Mapping):
        raise ValueError("external model tool-call arguments must decode to an object")
    return dict(parsed)


def create_pathway_enrich_executor(config: Mapping[str, Any]) -> BioScientificToolExecutor:
    """Trusted child-process factory used by the Bio MCP bridge."""

    store = ArtifactStore(Path(str(config["artifact_store"])))
    payload = dict(config["differential_expression"])
    differential = store.put(
        _json_bytes(payload),
        type_="application/vnd.alphaapollo.bio+json",
        created_by="constructed-vc-de-smoke",
    )
    differential_ref = store.ref(differential)
    profile = PathwayEnrichmentProfile(
        revision=str(config["gene_set_revision"]),
        gene_sets=dict(config["gene_sets"]),
        universe_gene_ids=tuple(config["universe_gene_ids"]),
        genes_per_direction=int(config["genes_per_direction"]),
    )

    def blocked(**_: Any) -> Mapping[str, Any]:
        raise RuntimeError("this smoke grants only pathway_enrich")

    return BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=blocked,
        benchmark_validator=blocked,
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("PERT_A",),
        granted_artifacts=(differential_ref,),
        allowed_tool_ids=("pathway_enrich",),
        analysis_sandbox_suite=create_analysis_sandbox_suite(
            image=str(config["analysis_image"]),
            artifact_store=store,
            pathway_profile=profile,
            candidate_column="gene",
            cell_context_column="cell_line",
            control_label="non-targeting",
            captured=False,
        ),
    )


def run_pathway_enrich_smoke(
    *,
    run_dir: Path,
    analysis_image: str,
    model: str = "gpt-5.6-sol",
) -> dict[str, Any]:
    """Ask a real external model to call the tool and summarize its observation."""

    run_dir.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(run_dir / "artifacts")
    differential = store.put(
        _json_bytes(_DE_FIXTURE),
        type_="application/vnd.alphaapollo.bio+json",
        created_by="constructed-vc-de-smoke",
    )
    differential_ref = store.ref(differential)
    config = {
        "artifact_store": str(store.root.resolve()),
        "differential_expression": _DE_FIXTURE,
        "gene_sets": _GENE_SETS,
        "universe_gene_ids": sorted(
            {row["gene_id"] for row in _DE_FIXTURE["data"]["rows"]}.union(
                *(set(genes) for genes in _GENE_SETS.values())
            )
        ),
        "gene_set_revision": "constructed-hallmark-subset-v1",
        "genes_per_direction": 3,
        "analysis_image": analysis_image,
    }
    config_path = run_dir / "pathway-tool.json"
    config_path.write_bytes(_json_bytes(config))
    config_path.chmod(0o600)
    bridge = bio_external_bridge(
        factory="examples.bio.pathway_enrich_smoke:create_pathway_enrich_executor",
        config=config_path,
        tool_ids=("pathway_enrich",),
        max_tool_calls=1,
    )
    runtime = build_bio_external_agent_runtime(
        agent="codex_via_pi",
        model=model,
        bridge=bridge,
        session_options={
            "thinking": "low",
            "timeout_s": 300.0,
            "env": _model_environment(),
        },
        workspace_root=run_dir / "agent-workspaces",
    )
    task = AgentTask(
        task_id="pathway-enrich-model-smoke",
        system=(
            "You are a concise computational biologist. You must call the granted "
            "pathway_enrich tool exactly once, then report the strongest up- and "
            "down-regulated pathway from its returned evidence. Do not invent results."
        ),
        prompt=(
            "Analyze the VC-derived differential-expression artifact. Call pathway_enrich "
            f"with differential_expression_artifact_id={differential_ref.id!r} and top_n=2."
        ),
        tools=("pathway_enrich",),
    )
    try:
        result = runtime.run(task)
    finally:
        runtime.close()

    calls = [
        {
            "id": call.id,
            "name": call.name,
            "arguments": _tool_call_arguments(call.arguments),
        }
        for turn in result.turns
        for call in turn.generation_response.tool_calls
    ]
    summary = {
        "fixture": "constructed",
        "termination_reason": result.termination_reason,
        "tool_calls": calls,
        "final_text": result.final_text,
    }
    (run_dir / "model_result.json").write_bytes(_json_bytes(summary))
    return summary


def _model_environment() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("NODE_USE_ENV_PROXY", "1")
    repository = str(Path(__file__).resolve().parents[2])
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = repository if not current else f"{repository}{os.pathsep}{current}"
    return env


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--image", required=True, help="digest-pinned Bio analysis image")
    args = parser.parse_args(argv)
    summary = run_pathway_enrich_smoke(
        run_dir=args.out,
        analysis_image=args.image,
        model=args.model,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["termination_reason"] == "final" else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["create_pathway_enrich_executor", "run_pathway_enrich_smoke"]
