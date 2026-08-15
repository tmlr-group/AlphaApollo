"""Evaluation-owned resumable CLI over canonical AlphaApollo Workflows.

One command runs the whole matrix (problems x conditions x k), resumably, and
writes a paired report:

    python -m alphaapollo.workflows.evaluation.main \
        --config examples/reasoning/configs/aime24_vanilla.yaml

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

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    coerce_config,
    config_digest,
    parse_config,
    read_config_mapping,
)
from alphaapollo.workflows.evaluation.report import build_report, format_report_markdown
from alphaapollo.workflows.evaluation.run.record import RunRecord
from alphaapollo.workflows.evaluation.run.runner import run_batch
from alphaapollo.workflows.main import load_prepared_inputs

__all__ = ["main", "run_evaluation"]


def run_evaluation(
    config: object,
    *,
    workdir: str | Path | None = None,
    resume: bool = True,
    progress=None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> dict[str, Any]:
    """Run the established resumable evaluator for one canonical Workflow recipe."""

    normalized = coerce_config(config)
    root = Path(workdir or normalized.output_dir)
    records = run_batch(
        normalized,
        workdir=root,
        resume=resume,
        progress=progress,
        shard=shard,
        reverse=reverse,
    )
    solver_options, verifier_options, verifier_label = _resource_summary(normalized)
    solver_sampling = solver_options.get("sampling", {})
    verifier_sampling = verifier_options.get("sampling", {})
    report = build_report(
        records,
        model=f"solver={solver_options.get('model', 'unknown')},verifier={verifier_label}",
        config_digest=config_digest(normalized),
        seed_base=normalized.evaluation.seed_base,
        k=normalized.evaluation.k,
        code_sha=_git_sha(),
        decoding={
            "temperature": solver_sampling.get("temperature"),
            "solver_max_tokens": solver_sampling.get("max_tokens"),
            "verifier_max_tokens": verifier_sampling.get("max_tokens"),
            "verifier_kind": _verifier_kind(normalized),
            "max_rounds": _max_rounds(normalized),
            "solver_max_turns": solver_options.get("max_turns"),
            "verifier_max_turns": verifier_options.get("max_turns"),
        },
    )
    root.mkdir(parents=True, exist_ok=True)
    run_config = normalized.run.evaluation
    report_name = run_config.report_name if run_config is not None else "report.json"
    (root / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a configured AIME workflow.")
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
        config = parse_config(raw, base_dir=Path(args.config).resolve().parent)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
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
    try:
        total = _matrix_size(config)
    except (ConfigError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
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

    try:
        report = run_evaluation(
            config,
            workdir=workdir,
            resume=not args.no_resume,
            progress=progress,
            shard=shard,
            reverse=args.reverse,
        )
    except (ConfigError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    markdown = format_report_markdown(report)
    print(markdown)
    return 0


def _apply_overrides(raw: dict[str, Any], overrides: list[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise EvaluationConfigError(f"override must be a.b=c, got {item!r}")
        dotted, value = item.split("=", 1)
        keys = dotted.split(".")
        node = raw
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise EvaluationConfigError(f"override path {dotted!r} traverses a non-mapping")
        node[keys[-1]] = _coerce(keys[-1], value)


# Keys whose values are free-form strings: never number/bool/list-coerced, so a model
# name like "3.5" stays a string and a base_url with a comma is not split into a list.
_STRING_KEYS = frozenset(
    {
        "model",
        "base_url",
        "api_key",
        "prompt_ref",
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
    if config.run.evaluation is None:
        raise EvaluationConfigError(
            "evaluation requires a prepared dataset; set evaluation.dataset_root, "
            "evaluation.source_id, and evaluation.version"
        )
    total = len(load_prepared_inputs(config.run))
    limit = config.evaluation.limit
    problems = min(limit, total) if limit is not None else total
    return problems * len(config.evaluation.conditions) * config.evaluation.k


def _resource_summary(config) -> tuple[dict[str, Any], dict[str, Any], str]:
    roles = {role.id: role for role in config.run.workflow.roles}
    agent_targets = [
        roles[step.role].target for step in config.run.workflow.steps if step.kind == "agent"
    ]
    solver_target = agent_targets[0]
    solver_options = dict(config.run.runtimes[solver_target].options)

    verifier_steps = [step for step in config.run.workflow.steps if step.kind == "verifier"]
    if not verifier_steps:
        return solver_options, {}, "none"
    verifier_target = roles[verifier_steps[0].role].target
    verifier_resource = config.run.verifiers[verifier_target]
    if verifier_resource.type == "lean4":
        image = dict(verifier_resource.options).get("image", "alphaapollo-lean:v4.24.0")
        return solver_options, {}, f"lean4:{image}"
    runtime_target = dict(verifier_resource.options)["runtime"]
    verifier_options = dict(config.run.runtimes[runtime_target].options)
    return solver_options, verifier_options, str(verifier_options.get("model", runtime_target))


def _verifier_kind(config) -> str:
    roles = {role.id: role for role in config.run.workflow.roles}
    for step in config.run.workflow.steps:
        if step.kind == "verifier":
            return config.run.verifiers[roles[step.role].target].type
    return "none"


def _max_rounds(config) -> int:
    transition_retries = [
        transition.max_iterations
        for transition in config.run.workflow.transitions
        if transition.condition == "not_passed" and transition.max_iterations is not None
    ]
    return 1 + max(transition_retries, default=0)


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
