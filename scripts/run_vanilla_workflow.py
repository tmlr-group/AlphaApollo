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
import threading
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
    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="Run only cell shard I of N (0-based) for multi-instance parallel runs.",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Process cells tail-first (for a cooperating helper instance).",
    )
    args = parser.parse_args(argv)

    # read_config_mapping is inside the guard too: a missing PyYAML or a malformed
    # file must print the intended one-line config error, not a raw traceback.
    try:
        raw = read_config_mapping(args.config)
        _apply_overrides(raw, args.overrides)
        config = parse_config(raw)
    except WorkflowConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    # Plan modes (#160): the batch matrix runner only executes vanilla cells today.
    # Wiring template/consensus into the resumable matrix touches the batch runner
    # and its per-run layout, so it is a follow-up; until then, fail loud rather
    # than silently running a vanilla experiment under a non-vanilla label.
    if config.workflow.preset != "single":
        print(
            f"config error: workflow preset {config.workflow.preset!r} is not wired "
            "into this batch CLI yet (follow-up); use "
            "alphaapollo.reasoning.workflows.ensemble.run_ensemble_workflow, "
            "or drop the workflow: block",
            file=sys.stderr,
        )
        return 2

    shard: tuple[int, int] | None = None
    if args.shard is not None:
        try:
            shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            print(f"config error: --shard expects I/N, got {args.shard!r}", file=sys.stderr)
            return 2
        shard = (shard_i, shard_n)

    workdir = Path(args.workdir or config.output_dir)
    total = _matrix_size(config)
    done = 0
    progress_lock = threading.Lock()

    def progress(record: RunRecord) -> None:
        nonlocal done
        # The batch runs cells on a thread pool, so the counter must be locked or the
        # [done/total] line can misreport under concurrency.
        with progress_lock:
            done += 1
            done_now = done
        if not args.quiet:
            tag = "resume" if record.resumed else "run"
            mark = {True: "ok", False: "x", None: "?"}[record.correct]
            print(
                f"[{done_now}/{total}] {tag} {record.condition} {record.problem_id} "
                f"seed={record.seed} correct={mark}",
                file=sys.stderr,
            )

    records = run_batch(
        config,
        workdir=workdir,
        resume=not args.no_resume,
        progress=progress,
        shard=shard,
        reverse=args.reverse,
    )

    verifier_label = (
        config.verifier.model
        if config.verifier.kind == "llm_as_judge"
        else f"lean4:{config.verifier.lean4.image}"
    )
    solver_max_tokens = config.solver.max_tokens
    if config.verifier.kind == "lean4" and config.verifier.lean4.solver_max_tokens is not None:
        solver_max_tokens = config.verifier.lean4.solver_max_tokens
    report = build_report(
        records,
        model=f"solver={config.solver.model},verifier={verifier_label}",
        config_digest=config_digest(config),
        seed_base=config.evaluation.seed_base,
        k=config.evaluation.k,
        code_sha=_git_sha(),
        decoding={
            "temperature": config.solver.temperature,
            "solver_max_tokens": solver_max_tokens,
            "verifier_max_tokens": config.verifier.max_tokens,
            "verifier_kind": config.verifier.kind,
            "max_rounds": config.max_rounds,
            "solver_max_turns": config.solver.max_turns,
            "verifier_max_turns": config.verifier.max_turns,
        },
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
        node[keys[-1]] = _coerce(keys[-1], value)


# Keys whose values are free-form strings: never number/bool/list-coerced, so a model
# name like "3.5" stays a string and a base_url with a comma is not split into a list.
_STRING_KEYS = frozenset(
    {
        "model",
        "base_url",
        "api_key",
        "system_prompt",
        "dataset",
        "kind",
        "output_dir",
        "mode",
        "preset",
        "combine",
    }
)
# Keys whose values are lists: split on comma (a lone value becomes a one-item list).
_LIST_KEYS = frozenset({"conditions", "solver", "verifier", "angles"})


def _coerce(key: str, value: str) -> Any:
    """Coerce a ``--set`` string, keyed by the dotted path's leaf name.

    String-typed keys are left verbatim (no silent float/list surprises); list-typed
    keys split on comma; everything else takes null/bool/int/float if it parses.
    """

    if key in _STRING_KEYS:
        return value
    if key in _LIST_KEYS:
        return [part.strip() for part in value.split(",") if part.strip()]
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
    return value


def _matrix_size(config) -> int:
    from alphaapollo.reasoning.eval.aime import load_dataset

    total = len(load_dataset(config.evaluation.dataset))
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
