"""Run external Math benchmarks through native Workflow and Verifier contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RunConfig,
    compose_config_mapping,
    parse_run_config,
)
from alphaapollo.workflows.records import WorkflowInput
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import run as native_run
from examples.math.evaluation_config import REPOSITORY_ROOT, EvaluationConfig, resolve_config
from examples.math.evaluation_report import plain_json, project_result, summarize
from examples.math.registry import (
    BENCHMARKS,
    MATH_VERIFIERS,
    catalog_rows,
    register_math_verifiers,
    select_tasks,
)

_PATH_OPTIONS = {"upstream_root", "data_dir", "generation_file"}


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="evaluation YAML; CLI values override YAML")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("--verifier", help="compatible registered Math Verifier name")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-ids", type=int, nargs="+", help="zero-based catalog indices")
    selection.add_argument("--official-task-ids", nargs="+", help="exact upstream string IDs")
    selection.add_argument("--all-tasks", action="store_true", help="explicitly select the catalog")
    parser.add_argument("--repeats", type=int, help="independent Workflow runs per task")
    parser.add_argument("--run-config", type=Path, help="native Workflow run recipe")
    parser.add_argument("--model", help="override the solver model, including external sessions")
    parser.add_argument("--output-root", type=Path, help="parent for a new isolated run directory")
    parser.add_argument(
        "--list-tasks", action="store_true", help="print numeric/official ID mapping"
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="preflight without Solver calls"
    )
    return parser


def prepare_run_config(request: EvaluationConfig) -> RunConfig:
    """Bind the benchmark to a native recipe without constructing a Solver."""
    raw = compose_config_mapping(request.run_config)
    config = parse_run_config(raw, base_dir=request.run_config.parent)
    if len(config.verifiers) != 1:
        raise ConfigError("evaluation requires exactly one benchmark Verifier resource")
    key, resource = next(iter(config.verifiers.items()))
    if resource.type != "custom" or resource.options.get("name") != request.verifier:
        raise ConfigError("native run recipe must use the selected benchmark Verifier")
    roles = {role.id: role for role in config.workflow.roles}
    outputs = [step for step in config.workflow.steps if step.output]
    if not outputs or any(
        step.kind != "verifier" or roles[step.role].target != key for step in outputs
    ):
        raise ConfigError("native Workflow output must be the selected benchmark Verifier")
    options = dict(resource.options.get("config", {}))
    # Existing packaged recipes use repository-relative official-suite paths.
    path_base = (
        REPOSITORY_ROOT
        if request.run_config == BENCHMARKS[request.benchmark].config_path
        else request.run_config.parent
    )
    for name in _PATH_OPTIONS.intersection(options):
        value = options[name]
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ConfigError(f"verifier option {name!r} must be a non-empty path")
        path = Path(value).expanduser()
        options[name] = str((path_base / path).resolve())
    options.update(request.verifier_options)
    if request.benchmark == "ale_bench":
        if options.get("mode", "official") != "official":
            raise ConfigError(
                "unified evaluation uses ALE official mode; use run_iterative for iterative mode"
            )
        if options.get("evaluation_split", "public") != "public":
            raise ConfigError(
                "ALE private evaluation is final-only; use the dedicated final evaluator"
            )
    if config.execution.samples != 1 or config.execution.limit is not None:
        raise ConfigError(
            "select tasks and repeats in evaluation, not native execution.samples/limit"
        )
    if config.scoring is not None or config.grading is not None:
        raise ConfigError("evaluation uses the benchmark Verifier, not native scoring/grading")
    if config.memory is not None and config.memory.mode == "persistent":
        raise ConfigError("independent evaluation repeats cannot share persistent memory")
    if config.environment.type != "none":
        raise ConfigError(
            "this entry point requires environment.type=none; "
            "external Solver tools remain available"
        )
    verifier_resource = ResourceConfig(
        type="custom", options={**resource.options, "config": options}
    )
    runtimes = dict(config.runtimes)
    workflow = config.workflow
    if request.model is not None:
        agent_roles = {step.role for step in workflow.steps if step.kind == "agent"}
        targets = {role.target for role in workflow.roles if role.id in agent_roles}
        for target in targets:
            runtime = runtimes[target]
            runtime_options = plain_json(runtime.options)
            runtime_options["model"] = request.model
            if runtime.type == "external":
                session = runtime_options.get("session", {})
                if session.get("extra_args"):
                    raise ConfigError(
                        "--model cannot be combined with session.extra_args; "
                        "use declared session settings to avoid conflicting model flags"
                    )
                overrides = session.get("config_overrides", ())
                if any(
                    isinstance(item, str) and item.partition("=")[0].strip() == "model"
                    for item in overrides
                ):
                    raise ConfigError("--model conflicts with session.config_overrides model")
                runtime_options["session"] = {
                    **session,
                    "model": request.model,
                }
            runtimes[target] = replace(runtime, options=runtime_options)
        workflow = replace(
            workflow,
            roles=tuple(
                replace(role, model=request.model) if role.id in agent_roles else role
                for role in workflow.roles
            ),
        )
    config = replace(
        config, verifiers={key: verifier_resource}, runtimes=runtimes, workflow=workflow
    )
    register_math_verifiers()
    validate_composition_config(config)
    return config


def verifier_options(config: RunConfig) -> dict[str, Any]:
    resource = next(iter(config.verifiers.values()))
    return plain_json(resource.options["config"])


def bind_run_config(config: RunConfig, cell_dir: Path) -> RunConfig:
    """Give each task/repeat its own native artifacts and external workspaces."""
    runtimes = {}
    for name, resource in config.runtimes.items():
        options = plain_json(resource.options)
        if resource.type == "external":
            options["workspace_root"] = str(cell_dir / "workspaces" / name)
        runtimes[name] = replace(resource, options=options)
    # Native evidence directories must start empty and are owned by the runner.
    return replace(
        config, runtimes=runtimes, output=replace(config.output, directory=cell_dir / "apollo")
    )


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plain_json(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _safe_config(value: Any) -> Any:
    value = plain_json(value)
    if isinstance(value, dict):
        return {
            key: "[redacted]"
            if (
                key.lower()
                in {
                    "api_key",
                    "token",
                    "password",
                    "secret",
                    "authorization",
                    "credential",
                    "credentials",
                    "env",
                    "extra_args",
                    "config_overrides",
                    "headers",
                    "cookie",
                }
                or key.lower().endswith(("_key", "_password", "_secret", "_token", "_credentials"))
            )
            else _safe_config(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_safe_config(item) for item in value]
    return value


def _repository_state() -> dict[str, Any]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True, timeout=5
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPOSITORY_ROOT,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "tracked_changes": None}
    return {"revision": revision, "tracked_changes": bool(dirty)}


def _catalog_digest(catalog: Sequence[WorkflowInput]) -> str:
    # Hash identities/content evidence, not process-specific public-asset paths.
    rows = [
        {
            "official_task_id": task.input_id,
            "problem_sha256": hashlib.sha256(task.problem.encode()).hexdigest(),
            "provenance": {
                name: value
                for name, value in task.metadata.items()
                if name in {"benchmark", "source_revision"} or name.endswith("_sha256")
            },
        }
        for task in catalog
    ]
    return hashlib.sha256(json.dumps(plain_json(rows), sort_keys=True).encode()).hexdigest()


def _exception_status(exc: Exception) -> str:
    return "timeout" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "error"


def _preflight(
    request: EvaluationConfig, config: RunConfig, tasks: Sequence[WorkflowInput]
) -> list[dict[str, Any]]:
    verifier = None
    reports = []
    try:
        verifier = MATH_VERIFIERS[request.verifier](verifier_options(config))
        for task in tasks:
            try:
                evidence = verifier.preflight(task.input_id)
                reports.append(
                    {
                        "official_task_id": task.input_id,
                        "status": "ready",
                        "evidence": plain_json(evidence),
                    }
                )
            except Exception as exc:
                reports.append(
                    {
                        "official_task_id": task.input_id,
                        "status": "blocked",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    except Exception as exc:
        reports = [
            {
                "official_task_id": task.input_id,
                "status": "blocked",
                "error": f"{type(exc).__name__}: {exc}",
            }
            for task in tasks
        ]
    finally:
        if verifier is not None:
            close = getattr(verifier, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    for report in reports:
                        report.update(
                            status="blocked",
                            cleanup_error=f"{type(exc).__name__}: {exc}",
                        )
                        report.setdefault("error", f"Verifier cleanup failed: {exc}")
    return reports


def execute(
    request: EvaluationConfig,
    config: RunConfig,
    catalog: Sequence[WorkflowInput],
    selected: Sequence[int],
    *,
    validate_only: bool = False,
) -> int:
    """Preflight the selected catalog, then run independent native Workflow cells."""
    if not selected:
        raise ConfigError("selected benchmark catalog is empty")
    mapping = catalog_rows(catalog)
    manifest = [mapping[index] for index in selected]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = request.output_root / f"{request.benchmark}-{stamp}-{uuid.uuid4().hex[:12]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Evaluation artifacts: {run_dir}", flush=True)
    catalog_digest = _catalog_digest(catalog)
    _write_json(
        run_dir / "resolved_config.json",
        {
            "schema_version": 1,
            "evaluation": _safe_config(request),
            "native_run": _safe_config(config),
            "repository": _repository_state(),
            "python": sys.version,
            "validate_only": validate_only,
        },
    )
    _write_json(
        run_dir / "task_manifest.json",
        {
            "schema_version": 1,
            "benchmark": request.benchmark,
            "source_revision": verifier_options(config).get("source_revision"),
            "catalog_sha256": catalog_digest,
            "catalog": mapping,
            "selected": manifest,
        },
    )
    rows = [
        {
            "schema_version": 1,
            "benchmark": request.benchmark,
            **task,
            "repeat": repeat,
            "status": "pending",
            "error": None,
            "artifacts": f"task-{task['task_id']:03d}/repeat-{repeat:03d}",
        }
        for task in manifest
        for repeat in range(1, request.repeats_per_task + 1)
    ]

    orchestration_error = None

    def persist() -> None:
        temporary = run_dir / "results.jsonl.tmp"
        temporary.write_text(
            "".join(json.dumps(plain_json(row), allow_nan=False) + "\n" for row in rows)
        )
        temporary.replace(run_dir / "results.jsonl")
        _write_json(
            run_dir / "summary.json",
            {
                "schema_version": 1,
                "validate_only": validate_only,
                "orchestration_error": orchestration_error,
                **summarize(rows, manifest, request.repeats_per_task),
            },
        )

    persist()
    active = None
    try:
        reports = _preflight(request, config, [catalog[index] for index in selected])
        _write_json(run_dir / "preflight.json", reports)
        by_id = {report["official_task_id"]: report for report in reports}
        if (
            len(reports) != len(manifest)
            or set(by_id) != {task["official_task_id"] for task in manifest}
            or any(report["status"] not in {"ready", "blocked"} for report in reports)
        ):
            raise RuntimeError("preflight must report each selected task exactly once")
        for row in rows:
            report = by_id[row["official_task_id"]]
            if report["status"] == "blocked":
                row.update(status="blocked", error=report["error"])
            elif validate_only:
                row.update(status="not_run", error=None)
        persist()
        if validate_only:
            return 1 if any(row["status"] == "blocked" for row in rows) else 0
        for row in rows:
            if row["status"] != "pending":
                continue
            active = row
            cell_dir = run_dir / row["artifacts"]
            started = time.monotonic()
            try:
                cell_dir.mkdir(parents=True, exist_ok=False)
                cell_config = bind_run_config(config, cell_dir)
                _write_json(cell_dir / "resolved_config.json", _safe_config(cell_config))
                results = native_run(cell_config, inputs=(catalog[row["task_id"]],))
                if len(results) != 1 or results[0].input_id != row["official_task_id"]:
                    raise RuntimeError(
                        "native Workflow must return exactly the selected task result"
                    )
                row.update(project_result(results[0]))
            except Exception as exc:
                row.update(
                    status=_exception_status(exc),
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                row["elapsed_seconds"] = time.monotonic() - started
                persist()
            print(
                f"task={row['task_id']} official={row['official_task_id']} "
                f"repeat={row['repeat']} status={row['status']} score={row.get('score')}",
                flush=True,
            )
            active = None
    except KeyboardInterrupt:
        if active is not None:
            active.update(status="cancelled", error="KeyboardInterrupt")
        for row in rows:
            if row["status"] == "pending":
                row.update(status="not_run", error="evaluation interrupted")
        persist()
        return 130
    except Exception as exc:
        orchestration_error = f"{type(exc).__name__}: {exc}"
        if active is not None:
            active.update(status=_exception_status(exc), error=orchestration_error)
        for row in rows:
            if row["status"] == "pending":
                row.update(status="not_run", error=orchestration_error)
        persist()
        print(f"evaluation could not complete: {orchestration_error}", file=sys.stderr)
        return 1
    return 0 if all(row["status"] == "completed" for row in rows) else 1


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = argument_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        request = resolve_config(args)
        config = prepare_run_config(request)
        catalog = BENCHMARKS[request.benchmark].load_catalog(verifier_options(config))
        if args.list_tasks:
            print("task_id\tofficial_task_id")
            for row in catalog_rows(catalog):
                print(f"{row['task_id']}\t{row['official_task_id']}")
            return 0
        selected = select_tasks(request, catalog)
        return execute(request, config, catalog, selected, validate_only=args.validate_only)
    except (ConfigError, ValueError, TypeError, OSError) as exc:
        print(f"evaluation error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
