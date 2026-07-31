"""Resumable CLI for the VanillaWorkflow AIME experiment (issue #154).

One command runs the whole matrix (problems x conditions x k), resumably, and
writes a paired report:

    python scripts/run_vanilla_workflow.py --config examples/reasoning/vanilla_aime.yaml

Offline (default `fake` backends) it needs no server. For a real run, override the
backends to a local OpenAI-compatible endpoint with ``--set`` (see the config
header). ``--set a.b=c`` applies dotted overrides before validation; re-running the
same ``--workdir`` resumes and skips completed runs.

Outputs, under ``--workdir`` (default: the config's ``output_dir``):
    <condition>/pNNNN/sample-SSS/{traj.jsonl, artifacts/, result.json}
    report.json   machine-readable paired aggregation
    report.md     human-readable summary
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.eval.batch import RunRecord, run_batch
from alphaapollo.reasoning.eval.report import build_report, format_report_markdown
from alphaapollo.reasoning.workflows.config import (
    WorkflowConfigError,
    config_digest,
    parse_config,
    read_config_mapping,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the VanillaWorkflow AIME experiment.")
    parser.add_argument("--config", required=True, help="Path to a versioned workflow config.")
    parser.add_argument("--workdir", default=None, help="Output dir (default: config.output_dir).")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="a.b=c",
        help="Dotted config override applied before validation (repeatable).",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing per-run results.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-run progress lines.")
    args = parser.parse_args(argv)

    raw = read_config_mapping(args.config)
    try:
        _apply_overrides(raw, args.overrides)
        config = parse_config(raw)
    except WorkflowConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    workdir = Path(args.workdir or config.output_dir)
    total = _matrix_size(config)
    done = 0

    def progress(record: RunRecord) -> None:
        nonlocal done
        done += 1
        if not args.quiet:
            tag = "resume" if record.resumed else "run"
            mark = {True: "ok", False: "x", None: "?"}[record.correct]
            print(
                f"[{done}/{total}] {tag} {record.condition} {record.problem_id} "
                f"seed={record.seed} correct={mark}",
                file=sys.stderr,
            )

    records = run_batch(config, workdir=workdir, resume=not args.no_resume, progress=progress)

    report = build_report(
        records,
        model=f"solver={config.solver.model},verifier={config.verifier.model}",
        config_digest=config_digest(config),
        seed_base=config.evaluation.seed_base,
        k=config.evaluation.k,
        code_sha=_git_sha(),
    )
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = format_report_markdown(report)
    (workdir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


def _apply_overrides(raw: dict[str, Any], overrides: list[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise WorkflowConfigError(f"override must be a.b=c, got {item!r}")
        dotted, value = item.split("=", 1)
        keys = dotted.split(".")
        node = raw
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise WorkflowConfigError(f"override path {dotted!r} traverses a non-mapping")
        node[keys[-1]] = _coerce(value)


def _coerce(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"null", "none"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


def _matrix_size(config) -> int:
    from alphaapollo.reasoning.eval.aime import load_aime2024

    total = len(load_aime2024())
    limit = config.evaluation.limit
    problems = min(limit, total) if limit is not None else total
    return problems * len(config.evaluation.conditions) * config.evaluation.k


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
