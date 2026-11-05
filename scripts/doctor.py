"""Read-only development diagnostics. Stdlib only; never dump the environment."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


def command(args: list[str]) -> dict:
    executable = shutil.which(args[0])
    if executable is None:
        return {"status": "unavailable", "executable": None, "value": None}
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {"status": "unavailable", "executable": executable, "value": None}
    return {
        "status": "ok" if result.returncode == 0 else "unavailable",
        "executable": executable,
        "value": (result.stdout.strip() or result.stderr.strip())
        if result.returncode == 0
        else None,
    }


def distribution_record(name: str) -> dict:
    dist = metadata.distribution(name)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(direct.get("url", ""))
    # Local source paths are useful in a local report. Remote credentials, query
    # strings and arbitrary URL paths are deliberately not reproduced.
    return {
        "name": name,
        "version": dist.version,
        "location": str(dist.locate_file("")),
        "editable": direct.get("dir_info", {}).get("editable", False),
        "source_path": unquote(url.path) if url.scheme == "file" else None,
        "source_host": url.hostname if url.scheme != "file" else None,
        "vcs_commit": direct.get("vcs_info", {}).get("commit_id"),
    }


def module_record(name: str, owners: dict[str, list[str]], expected: Path | None = None) -> dict:
    record = {"module": name, "origin": None, "owners": [], "issues": []}
    spec = importlib.util.find_spec(name)
    if spec is None:
        record["status"] = "absent"
        if name in {"alphaapollo", "alphacore"}:
            record["issues"].append(f"{name} is not installed in this interpreter")
        return record
    record["resolved_origin"] = spec.origin
    try:
        module = importlib.import_module(name)
        record["origin"] = getattr(module, "__file__", None)
    except Exception as exc:
        record["issues"].append(f"import failed: {type(exc).__name__}")
    # Metadata discovery may see the same distribution through multiple sys.path entries.
    names = list(dict.fromkeys(owners.get(name, [])))
    record["owners"] = [distribution_record(owner) for owner in names]
    if len(names) != 1:
        record["issues"].append(f"ambiguous distribution ownership: {len(names)} owners")
    if not record["origin"]:
        record["issues"].append("no concrete module origin (namespace or failed import)")
    elif expected is not None and not Path(record["origin"]).resolve().is_relative_to(
        expected.resolve() / name
    ):
        record["issues"].append("unexpected origin: outside expected checkout")
    if record["origin"] and len(record["owners"]) == 1:
        owner = record["owners"][0]
        owner_root = owner["source_path"] if owner["editable"] else owner["location"]
        if not owner_root or not Path(record["origin"]).resolve().is_relative_to(
            Path(owner_root).resolve()
        ):
            record["issues"].append(
                "unexpected origin: outside owning distribution source/location"
            )
    if name in {"alphaapollo", "alphahebe", "alphadiana", "alphacore"} and names != [name]:
        record["issues"].append(f"expected the {name} distribution to own its package")
    record["status"] = "warning" if record["issues"] else "ok"
    return record


def collect(repo: Path, projects: Path, expected: Path | None = None) -> dict:
    owners = metadata.packages_distributions()
    modules = [
        module_record(name, owners, expected if name == "alphaapollo" else None)
        for name in ("alphaapollo", "alphadiana", "alphahebe", "alphacore")
    ]
    tools = {
        name: command([name, flag])
        for name, flag in {
            "git": "--version",
            "uv": "--version",
            "brew": "--version",
            "clang": "--version",
            "cmake": "--version",
            "node": "--version",
            "npm": "--version",
            "ollama": "--version",
            "llama-server": "--version",
            "docker": "--version",
            "podman": "--version",
        }.items()
    }
    interpreters = []
    for executable in dict.fromkeys(
        [sys.executable]
        + [
            shutil.which(str(Path(directory) / f"python3{suffix}"))
            for directory in os.get_exec_path()
            for suffix in ("", ".10", ".11", ".12", ".13", ".14")
        ]
    ):
        if executable:
            interpreters.append(
                command(
                    [
                        executable,
                        "-c",
                        "import sys,platform; "
                        "print(sys.executable, sys.version.split()[0], platform.machine())",
                    ]
                )
            )
    listeners = {}
    for port in (8080, 8000, 11434):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                listeners[str(port)] = "listening; identity unverified"
        except OSError:
            listeners[str(port)] = "not reachable"
    siblings = {}
    for name in ("AlphaApollo", "AlphaDiana", "AlphaHebe", "AlphaCore"):
        paths = [projects / name, projects / f"{name}-dev", projects / f"{name}-v3-dev"]
        siblings[name] = [str(path) for path in paths if path.is_dir()]
    translated = command(["sysctl", "-in", "sysctl.proc_translated"])
    required = {
        "python_3_10_or_newer": sys.version_info >= (3, 10),
        "venv": importlib.util.find_spec("venv") is not None,
        "pip": importlib.util.find_spec("pip") is not None,
        "git": tools["git"]["status"] == "ok",
        "apollo_import_origin": modules[0]["status"] == "ok",
        "core_import_origin": modules[3]["status"] == "ok",
        "unambiguous_present_packages": all(module["status"] != "warning" for module in modules),
    }
    return {
        "required": required,
        "machine": {
            "os": platform.system(),
            "macos": platform.mac_ver()[0],
            "architecture": platform.machine(),
            "chip": command(["sysctl", "-n", "machdep.cpu.brand_string"])["value"],
            "memory_bytes": command(["sysctl", "-n", "hw.memsize"])["value"],
            "disk_free_bytes": shutil.disk_usage(repo).free,
            "rosetta": {"0": False, "1": True}.get(translated["value"]),
        },
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "architecture": platform.machine(),
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "available": interpreters,
        },
        "repository": {
            "path": str(repo.resolve()),
            "revision": command(["git", "-C", str(repo), "rev-parse", "HEAD"])["value"],
            "status": command(["git", "-C", str(repo), "status", "--short"])["value"],
        },
        "modules": modules,
        "optional_tools": tools,
        "siblings": siblings,
        "loopback_ports": listeners,
        "notes": [
            "Hebe and Diana are optional standalone packages; each must have one matching owner.",
            "Absent siblings are optional; four-repository compatibility is not certified.",
            "Null measurements are unavailable, not zero. "
            "Reports contain local paths; keep them outside Git.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--projects", type=Path, default=Path.cwd().parent)
    parser.add_argument("--expect-apollo", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--local-config", type=Path, help="opt-in local profile inspection/probe")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument(
        "--probe-output",
        type=Path,
        help="fresh evidence directory; enables one real Apollo request",
    )
    args = parser.parse_args(argv)
    if (args.probe_output is not None or args.overrides) and args.local_config is None:
        parser.error("--probe-output and --set require --local-config")
    if args.local_config:
        report = diagnose_local(args.local_config, args.overrides, args.probe_output)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "ok" else 1
    report = collect(args.repo, args.projects, args.expect_apollo)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            print(f"{key}:\n{json.dumps(value, indent=2)}")
    return 0 if all(report["required"].values()) else 1


def diagnose_local(recipe: Path, overrides: list[str], output: Path | None) -> dict:
    """A public, bounded probe through the production workflow; no private input."""
    from alphaapollo.reasoning.agents.model.local import diagnose_exception
    from alphaapollo.workflows import WorkflowInput, run_workflow
    from alphaapollo.workflows.config import (
        _apply_override,
        compose_config_mapping,
        parse_run_config,
    )
    from alphaapollo.workflows.local import local_options, local_run_record
    from alphaapollo.workflows.resources import validate_composition_config

    try:
        raw = compose_config_mapping(recipe)
        for override in overrides:
            _apply_override(raw, override)
        if output is not None:
            if output.exists() and any(output.iterdir()):
                raise ValueError("probe output must be empty")
            raw["output"]["directory"] = str(output.resolve())
        config = parse_run_config(raw, base_dir=recipe.resolve().parent)
        validate_composition_config(config)
        if local_options(config) is None:
            raise ValueError("diagnostic requires an opted-in local_profile")
        report = {"status": "ok", "mode": "inspect", "identity": local_run_record(config)}
        if output is None:
            return report
        results = run_workflow(
            config,
            inputs=[WorkflowInput("endpoint-probe", "What is 2 + 3? Reply with only the number.")],
        )
        if (
            len(results) != 1
            or results[0].status != "completed"
            or not results[0].output
            or not results[0].output.final_text.strip()
        ):
            from alphaapollo.reasoning.agents.model.base import GenerationError

            raise GenerationError("unusable local probe result")
        trajectories = [
            json.loads(line) for line in (output / "trajectories.jsonl").read_text().splitlines()
        ]
        response = trajectories[0]["turns"][0]["generation_response"]
        usage = response.get("usage")
        report.update(
            mode="real_apollo_probe",
            response=results[0].output.final_text,
            answer_correct=results[0].output.final_text.strip() == "5",
            usage=usage,
            accounting="available"
            if usage and usage.get("completion_tokens") is not None
            else "unavailable",
            backend_identity=response["backend_metadata"].get("local_identity"),
        )
        return report
    except Exception as exc:
        return diagnose_exception(exc)


if __name__ == "__main__":
    raise SystemExit(main())
