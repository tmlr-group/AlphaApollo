"""Explicit allocation commands; no import-time job launches or evaluator access."""

import argparse
import json
from pathlib import Path

from .config import load_config, read, save, select_pilot, task_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-bank")
    for name in ["source", "assets", "output"]:
        export.add_argument("--" + name, required=True, type=Path)
    pilot = commands.add_parser("select-pilot")
    pilot.add_argument("--train", required=True, type=Path)
    pilot.add_argument("--output", required=True, type=Path)
    warm = commands.add_parser("warm-cache")
    warm.add_argument("--retrieval-config", required=True, type=Path)
    warm.add_argument("--output", required=True, type=Path)
    schema = commands.add_parser("schema")
    schema.add_argument("--output", required=True, type=Path)
    configure = commands.add_parser("configure")
    for field in ["bank", "selection", "gmt", "retrieval-config", "preparation", "output"]:
        configure.add_argument("--" + field, required=True, type=Path)
    for field in ["image", "model", "provider"]:
        configure.add_argument("--" + field, required=True)
    configure.add_argument("--reasoning-effort", choices=["medium", "high"], default="medium")
    for field in ["total-tokens", "request-tokens"]:
        configure.add_argument("--" + field, required=True, type=int)
    for name in ["check", "matrix", "run", "run-batch", "collect", "grade"]:
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", type=Path, required=True)
        if name in {"matrix", "collect"}:
            cmd.add_argument("--stage", choices=["pilot", "main", "ablation"], required=True)
            cmd.add_argument("--output", type=Path, required=True)
        if name in {"check", "run", "run-batch"}:
            cmd.add_argument("--bank", type=Path, required=True)
            cmd.add_argument("--source", type=Path, required=True)
        if name == "run-batch":
            cmd.add_argument("--tasks", type=Path, required=True)
            cmd.add_argument("--runs", type=Path, required=True)
            cmd.add_argument("--queue", type=Path, required=True)
            cmd.add_argument("--limit", type=int, required=True)
        if name == "check":
            cmd.add_argument("--pilot-selection", type=Path, required=True)
        if name == "run":
            cmd.add_argument(
                "--arm", choices=["F", "G", "A", "T", "A_analysis", "A_database"], required=True
            )
            cmd.add_argument("--phenotype", required=True)
            cmd.add_argument("--repeat", type=int, choices=range(3), required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--queue", type=Path)
        if name == "collect":
            cmd.add_argument("--runs", type=Path, required=True)
            cmd.add_argument("--queue", type=Path)
            cmd.add_argument("--reuse-main", type=Path)
        if name == "grade":
            for field in ["collection", "evaluator", "truth", "output"]:
                cmd.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "schema":
        from .config import Config

        save(args.output, Config.model_json_schema())
        result = {"status": "schema_written"}
    elif args.command == "configure":
        from .preflight import configure

        result = configure(**{k: v for k, v in vars(args).items() if k != "command"})
    elif args.command == "export-bank":
        from .bank import export_bank

        result = export_bank(args.source, args.assets, args.output)
    elif args.command == "select-pilot":
        result = select_pilot(args.train, args.output)
    elif args.command == "warm-cache":
        from alphaapollo.common.execution.tools.bio.database_retrieval import (
            DatabaseRetrievalConfig,
        )

        from .preflight import warm_cache

        result = warm_cache(
            DatabaseRetrievalConfig.model_validate(read(args.retrieval_config)), args.output
        )
    else:
        config = load_config(args.config)
        if args.command == "matrix":
            result = {"config_sha256": config.identity(), "tasks": task_matrix(config, args.stage)}
            save(args.output, result)
        elif args.command in {"check", "run", "run-batch"}:
            from .bank import Bank
            from .experiment import AwaitingResponse, QueuePlanner, run_episode

            bank = Bank(args.bank, config.bank_manifest_sha256, args.source)
            if args.command == "run-batch":
                from .batch import run_batch

                schedule = read(args.tasks)
                if schedule["config_sha256"] != config.identity():
                    raise ValueError("task schedule config differs")
                result = run_batch(
                    config, bank, args.runs, schedule["tasks"], args.queue, args.limit
                )
            elif args.command == "check":
                from .preflight import check

                result = check(config, bank, args.pilot_selection)
            else:
                try:
                    result = run_episode(
                        config,
                        bank,
                        args.output,
                        phenotype=args.phenotype,
                        repeat=args.repeat,
                        arm=args.arm,
                        planner=QueuePlanner(args.queue) if args.queue else None,
                    )
                except AwaitingResponse as pending:
                    result = {"status": "awaiting_provider", "request": str(pending)}
        elif args.command == "collect":
            from .report import collect

            result = collect(
                config, args.runs, args.stage, args.output, args.reuse_main, queue=args.queue
            )
        else:
            from .report import grade

            result = grade(config, args.collection, args.evaluator, args.truth, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
