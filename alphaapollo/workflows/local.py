"""Narrow opt-in workflow admission and local run evidence; no execution layer."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import alphaapollo
from alphaapollo.common.generation.local import bounded, diagnose_exception, stable_profile
from alphaapollo.workflows.config import ConfigError, _jsonable, config_digest


def local_options(config):
    for resource in config.runtimes.values():
        options = resource.options.get("backend", {}).get("options", {})
        if options.get("local_profile") is not None:
            return resource.options, options
    return None


def validate_local_workflow(config, input_count=None):
    selected = local_options(config)
    if selected is None:
        return
    runtime, backend = selected
    profile = backend["local_profile"]
    tool_mode = profile.get("mode") in {"read_only_tools", "scoped_tools", "approved_python"}
    environment = {"scoped_tools": "local_scoped", "approved_python": "local_python"}.get(
        profile.get("mode"), "local_readonly"
    )
    workflow = config.workflow
    if (
        len(config.runtimes) != 1
        or len(workflow.roles) != 1
        or len(workflow.steps) != 1
        or workflow.steps[0].kind != "agent"
        or workflow.transitions
        or config.verifiers
        or config.memory is not None
        or config.scoring is not None
        or config.execution.samples != 1
        or config.execution.concurrency != 1
        or config.execution.limit is not None
        or workflow.ensemble is not None
        or config.environment.type != (environment if tool_mode else "text_only")
    ):
        raise ConfigError(
            "local profile requires one runtime, role and agent step, text_only, "
            "samples=1, execution.concurrency=1; "
            "no limit/ensemble/transitions/verifiers/memory/scoring"
        )
    role = workflow.roles[0]
    if (role.tools and not tool_mode) or (
        role.model is not None and role.model != profile["served_model"]
    ):
        raise ConfigError("local profile role must use the served model without tools")
    if tool_mode:
        from alphaapollo.common.execution.tools.readonly import READ_ONLY_TOOL_IDS
        from alphaapollo.common.execution.tools.scoped import SCOPED_TOOL_IDS

        grants = set(role.tools) | set(runtime.get("tools", ()))
        allowed = SCOPED_TOOL_IDS if environment == "local_scoped" else READ_ONLY_TOOL_IDS
        if environment == "local_python":
            from alphaapollo.common.execution.tools.approved_python import PYTHON_TOOL_IDS

            allowed = PYTHON_TOOL_IDS
        if not grants or grants - set(allowed):
            raise ConfigError("local read-only profile requires registered read-only tools")
        if backend.get("max_concurrency", 1) != 1 or not 2 <= runtime.get("max_turns", 1) <= 4:
            raise ConfigError("local read-only profile requires concurrency=1 and 2–4 turns")
        if input_count is not None and input_count != 1:
            raise ConfigError("local read-only profile accepts one input per run")
    if input_count is not None:
        try:
            bounded(input_count, profile["limits"]["inputs"], "input count")
            bounded(
                input_count * runtime["sampling"]["max_tokens"] * runtime.get("max_turns", 1),
                profile["limits"]["total_output_tokens"],
                "reserved output tokens",
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc


def local_run_record(config, *, execution_control=None):
    """Reuse the existing config digest; effective snapshot also shows concurrency."""
    raw = _jsonable(config)
    # Configuration identity covers the full recipe; inspectable settings do
    # not reproduce user prompts, dataset contents or arbitrary metadata.
    raw = {key: raw[key] for key in ("runtimes", "execution")}
    if config.environment.type in {"local_readonly", "local_scoped", "local_python"}:
        raw["workspace"] = {
            "files": dict(config.environment.options["files"]),
            "mode": "approved_numeric_config"
            if config.environment.type == "local_scoped"
            else "verified_read_only_snapshot",
            "max_tool_calls": config.environment.options.get("max_tool_calls", 3),
        }
        if config.environment.type == "local_python":
            raw["workspace"].update(
                mode="approved_python_container",
                python_image=config.environment.options["python_image"],
            )
    for runtime in raw["runtimes"].values():
        backend = runtime["options"]["backend"]["options"]
        backend.pop("api_key", None)
        backend["local_profile"] = stable_profile(backend["local_profile"])
    origin = Path(alphaapollo.__file__).resolve()

    def timeout(limit):
        if execution_control is not None:
            remaining = execution_control.remaining_seconds()
            if remaining is not None:
                return min(limit, remaining)
        return limit

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", str(origin.parent), *args],
                capture_output=True,
                text=True,
                timeout=timeout(5),
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        finally:
            if execution_control is not None:
                execution_control.check()
        return result.stdout.strip() if result.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    source_checkout = (
        top is not None and (Path(top) / "alphaapollo/__init__.py").resolve() == origin
    )
    revision = git("rev-parse", "HEAD") if source_checkout else None
    status = git("status", "--porcelain") if revision else None
    dist = importlib.metadata.distribution("alphaapollo")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")

    def sysctl(name):
        try:
            return subprocess.check_output(
                ["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL, timeout=timeout(2)
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None
        finally:
            if execution_control is not None:
                execution_control.check()

    return {
        "config_digest": config_digest(config),
        "effective_configuration": raw,
        "apollo": {
            "revision": revision,
            "dirty": bool(status) if status is not None else None,
            "origin": str(origin),
            "distribution": dist.version,
            "editable": direct.get("dir_info", {}).get("editable", False),
        },
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "architecture": platform.machine(),
        },
        "hardware": {
            "architecture": platform.machine(),
            "macos": platform.mac_ver()[0],
            "chip": sysctl("machdep.cpu.brand_string"),
            "memory_bytes": sysctl("hw.memsize"),
        },
        "status": "started",
        "error": None,
        "notes": "Artifact/server identity: trajectory response.backend_metadata.local_identity. "
        "Null means unknown.",
    }


def persist_local_record(config, record, error=None):
    if error is not None:
        record.update(status="failed", error=diagnose_exception(error))
    config.output.directory.mkdir(parents=True, exist_ok=True)
    (config.output.directory / "local-run.json").write_text(json.dumps(record, indent=2))


@contextmanager
def local_run_evidence(config, *, execution_control=None):
    if local_options(config) is None:
        yield
        return
    if config.output.directory.exists() and any(config.output.directory.iterdir()):
        raise ValueError("local output directory must be empty; preserve previous evidence")
    record = local_run_record(config, execution_control=execution_control)
    try:
        yield
    except Exception as exc:
        persist_local_record(config, record, exc)
        raise
    else:
        record["status"] = "completed"
        persist_local_record(config, record)
