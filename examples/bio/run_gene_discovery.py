#!/usr/bin/env python3
"""Run the real five-round STATE-only Apollo-Bio gene-discovery demo."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphacore.memory import MemoryMode
from alphadiana.data_preprocess.bio import (
    DATASET_ID,
    DEFAULT_STATE_MODEL_BINDING,
    GeneDiscoveryInputs,
)

from alphaapollo.workflows.memory.profiles import NAMED_PROFILES
from examples.bio.config import load_gene_discovery_run_config
from examples.bio.gene_discovery import (
    DEFAULT_MODEL,
    DEFAULT_ROUNDS,
    DEFAULT_THINKING,
    run_gene_discovery,
)
from examples.bio.pi_audit import export_completed_diana_run, record_audit_completion
from examples.bio.pi_backend import pi_network_environment, pi_profile_environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--validate-config",
        action="store_true",
        help="validate the composed config and input identities without starting STATE",
    )
    actions.add_argument(
        "--export-audit", type=Path, help="export Pi evidence from a completed Gene Discovery run"
    )
    parser.add_argument(
        "--diana-results-dir", type=Path, help="Diana results directory for --export-audit"
    )
    parser.add_argument("--state-model-dir", type=Path)
    parser.add_argument("--state-model-binding", type=Path)
    parser.add_argument("--dataset-id")
    parser.add_argument("--perturbhd-parquet", type=Path)
    parser.add_argument(
        "--precomputed-state-output",
        type=Path,
        help="reuse a real, previously generated STATE output after compatibility validation",
    )
    parser.add_argument(
        "--precomputed-state-evidence",
        type=Path,
        help="reuse a provenance-bound state-tool.json from a completed real STATE run",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--state-cli",
        type=Path,
        default=None,
        help="compatibility identity; STATE executes from the pinned sandbox image",
    )
    parser.add_argument("--gpu")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--model")
    parser.add_argument("--thinking")
    parser.add_argument(
        "--memory-mode",
        choices=tuple(mode.value for mode in MemoryMode),
        default=None,
    )
    parser.add_argument(
        "--memory-profile",
        choices=tuple(name for name in NAMED_PROFILES if name != "off"),
        default=None,
    )
    parser.add_argument(
        "--memory-cross-run",
        action="store_true",
        default=None,
        help="persist verified outcomes across runs; requires --memory-mode persistent",
    )
    parser.add_argument("--memory-backend")
    parser.add_argument(
        "--memory-backend-config",
        type=Path,
        help="provider-specific JSON; required for persistent mode",
    )
    args = parser.parse_args(argv)
    legacy_fields = (
        "state_model_dir",
        "state_model_binding",
        "dataset_id",
        "perturbhd_parquet",
        "precomputed_state_output",
        "precomputed_state_evidence",
        "out",
        "state_cli",
        "gpu",
        "rounds",
        "model",
        "thinking",
        "memory_mode",
        "memory_profile",
        "memory_cross_run",
        "memory_backend",
        "memory_backend_config",
    )
    mixed = [name for name in legacy_fields if getattr(args, name) is not None]
    if args.export_audit is not None:
        if args.config is not None or mixed:
            parser.error("--export-audit cannot be combined with execution options")
        if args.diana_results_dir is None:
            parser.error("--export-audit requires --diana-results-dir")
        print(export_completed_diana_run(args.export_audit, args.diana_results_dir))
        return 0
    if args.diana_results_dir is not None:
        parser.error("--diana-results-dir requires --export-audit")
    if args.config is not None:
        if mixed:
            parser.error("--config cannot be combined with legacy execution options")
        environment = pi_network_environment()
        config = load_gene_discovery_run_config(
            args.config, pi_environment=None if args.validate_config else environment
        )
        if args.validate_config:
            print(config.digest)
            return 0
        config.write_provenance()
        backend_config = (
            json.loads(config.memory_backend_config_path.read_text(encoding="utf-8"))
            if config.memory_backend_config_path is not None
            else None
        )
        with pi_profile_environment(config.pi_profile, environment, config.inputs.run_dir) as env:
            pi_audit = config.pi_audit.start(config.inputs.run_dir)
            result = run_gene_discovery(
                config.inputs,
                rounds=config.experiment.rounds,
                model=config.experiment.model,
                thinking=config.experiment.reasoning_effort,
                memory_mode=config.memory_mode,
                memory_profile=config.memory_profile,
                memory_cross_run=config.memory_cross_run,
                memory_backend=config.memory_backend,
                memory_backend_config=backend_config,
                grading_config=config.experiment.grading,
                agent=config.agent,
                session_timeout_s=config.session_timeout_s,
                tool_ids=config.experiment.tool_ids,
                config_digest=config.digest,
                inference_budget=config.inference_budget,
                prompts=config.experiment.prompts,
                analysis=config.analysis,
                target_scoring=config.target_scoring,
                retrieval=config.retrieval,
                research_protocol=config.research_protocol,
                proposal_top_k=config.experiment.proposal_top_k,
                pi_audit_directory=pi_audit,
                pi_environment=env,
            )
        print(result, flush=True)
        if pi_audit is not None:
            record_audit_completion(pi_audit, result)
            results_dir = config.pi_audit.diana_results_dir
            if results_dir is not None:
                try:
                    exported = export_completed_diana_run(pi_audit, results_dir)
                except (OSError, ValueError):
                    retry = shlex.join(
                        [
                            "python",
                            "-m",
                            "examples.bio.run_gene_discovery",
                            "--export-audit",
                            str(pi_audit),
                            "--diana-results-dir",
                            str(results_dir),
                        ]
                    )
                    print(f"Retry Diana export with {retry}", file=sys.stderr)
                    raise
                print(f"Diana evidence: {exported}", file=sys.stderr)
        return 0
    if args.validate_config:
        parser.error("--validate-config requires --config")
    missing = [
        name
        for name in ("state_model_dir", "perturbhd_parquet", "out")
        if getattr(args, name) is None
    ]
    if missing:
        parser.error("legacy mode requires --state-model-dir, --perturbhd-parquet, and --out")
    result = run_gene_discovery(
        GeneDiscoveryInputs(
            state_model_dir=args.state_model_dir,
            perturbhd_parquet=args.perturbhd_parquet,
            run_dir=args.out,
            dataset_id=args.dataset_id or DATASET_ID,
            state_model_binding=(
                args.state_model_binding
                if args.state_model_binding is not None
                else DEFAULT_STATE_MODEL_BINDING
            ),
            state_cli=args.state_cli or Path("state"),
            gpu=args.gpu or "0",
        ),
        rounds=args.rounds if args.rounds is not None else DEFAULT_ROUNDS,
        model=args.model if args.model is not None else DEFAULT_MODEL,
        thinking=args.thinking if args.thinking is not None else DEFAULT_THINKING,
        memory_mode=args.memory_mode if args.memory_mode is not None else MemoryMode.OFF.value,
        memory_profile=args.memory_profile if args.memory_profile is not None else "semantic",
        memory_cross_run=bool(args.memory_cross_run),
        memory_backend=args.memory_backend,
        memory_backend_config=(
            json.loads(args.memory_backend_config.read_text(encoding="utf-8"))
            if args.memory_backend_config
            else None
        ),
        precomputed_state_output=args.precomputed_state_output,
        precomputed_state_evidence=args.precomputed_state_evidence,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
