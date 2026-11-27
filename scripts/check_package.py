"""Standalone smoke: copy this file and the recipe outside checkouts for wheel QA."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import sys
import sysconfig
import tempfile
import time
from importlib import resources
from pathlib import Path
from urllib.parse import unquote, urlsplit


def check_origins(expected_source: Path | None) -> dict:
    dist = metadata.distribution("alphaapollo")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    expected = expected_source or Path(sysconfig.get_path("purelib"))
    if expected_source is None and direct.get("dir_info", {}).get("editable"):
        raise RuntimeError("wheel check refuses an editable distribution")
    origins = {}
    owners = metadata.packages_distributions()
    for name in ("alphaapollo", "alphacore", "alphahebe", "alphadiana"):
        spec = importlib.util.find_spec(name)
        if spec is None and name in {"alphahebe", "alphadiana"}:
            continue
        if spec is None or spec.origin is None:
            raise RuntimeError(f"{name}: no concrete import origin")
        origin = Path(spec.origin).resolve()
        owner = metadata.distribution(name)
        owner_direct = json.loads(owner.read_text("direct_url.json") or "{}")
        if name == "alphaapollo":
            allowed = expected.resolve() / name
        elif owner_direct.get("dir_info", {}).get("editable"):
            source = urlsplit(owner_direct.get("url", ""))
            if source.scheme != "file":
                raise RuntimeError(f"{name}: editable owner has no local source")
            allowed = Path(unquote(source.path)).resolve()
        else:
            allowed = Path(owner.locate_file("")).resolve() / name
        if not origin.is_relative_to(allowed):
            raise RuntimeError(f"{name}: unexpected import origin {origin}")
        # Editable metadata and a checkout egg-info may report the same owner twice.
        if set(owners.get(name, ())) != {name}:
            raise RuntimeError(f"{name}: ambiguous distribution ownership {owners.get(name)}")
        origins[name] = str(origin)
    return {
        "python": sys.executable,
        "version": sys.version,
        "prefix": sys.prefix,
        "distribution": dist.version,
        "editable": direct.get("dir_info", {}).get("editable", False),
        "origins": origins,
    }


def check_pi_tool_assets() -> None:
    tools = resources.files("alphaapollo") / "tool_execution" / "tools"
    for name in ("pi_file_tools.mjs", "pi_shell_tools.mjs"):
        if not (tools / name).is_file():
            raise RuntimeError(f"Missing packaged Pi tool runner: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-source", type=Path)
    parser.add_argument("--live", action="store_true", help="explicit loopback model request")
    parser.add_argument("--artifact-path", type=Path)
    parser.add_argument("--server-manifest", type=Path)
    args = parser.parse_args()
    report = check_origins(args.expect_source)
    check_pi_tool_assets()

    import yaml

    from alphaapollo.prompts import resolve_prompt
    from alphaapollo.reasoning.agents.model.backends.openai_compatible import (
        OpenAICompatibleGenerationBackend,
    )
    from alphaapollo.reasoning.agents.model.local import file_sha256
    from alphaapollo.workflows import WorkflowInput, load_run_config, run_workflow

    for name in (
        "alphaapollo.workflows",
        "alphaapollo.prompts",
        OpenAICompatibleGenerationBackend.__module__,
        "alphaapollo.reasoning.agents.model.local",
    ):
        origin = Path(sys.modules[name].__file__).resolve()
        package = name.partition(".")[0]
        if package not in {"alphaapollo", "alphacore"}:
            raise RuntimeError(f"unexpected public entry point owner: {name}")
        expected = Path(report["origins"][package]).parent
        if not origin.is_relative_to(expected):
            raise RuntimeError(f"public entry point escaped package: {name}")
        report["origins"][name] = str(origin)
    with tempfile.TemporaryDirectory(prefix="alpha-shared-config-") as temporary:
        primary = Path(temporary) / "operator.yaml"
        primary.write_text(
            yaml.safe_dump(
                {
                    "defaults": [
                        "/shared/workflow",
                        {"override /shared/preset@workflow": "vanilla_ensemble"},
                        "_self_",
                    ],
                    "dataset": {"path": "questions.jsonl"},
                    "runtimes": {"solver": {"options": {"model": "package-config-check"}}},
                    "output": {"directory": "output"},
                }
            ),
            encoding="utf-8",
        )
        shared_config = load_run_config(primary)
        if shared_config.workflow.name != "vanilla_ensemble":
            raise RuntimeError("packaged workflow override selected the wrong topology")
        if shared_config.runtimes["solver"].options["model"] != "package-config-check":
            raise RuntimeError("operator runtime settings did not reach the solver")
        report["shared_configuration"] = {
            "workflow": shared_config.workflow.name,
            "environment": shared_config.environment.type,
            "runtimes": sorted(shared_config.runtimes),
        }
    resolve_prompt("roles.model_default")
    raw = yaml.safe_load(args.recipe.read_text())
    backend = raw["runtimes"]["solver"]["options"]["backend"]
    if args.live:
        url = urlsplit(backend["options"]["base_url"])
        if backend["type"] != "openai_compatible" or url.hostname not in {"127.0.0.1", "::1"}:
            raise RuntimeError("live smoke requires the production adapter and a loopback endpoint")
        profile = backend["options"].get("local_profile")
        if not isinstance(profile, dict):
            raise RuntimeError("live wheel validation requires local_profile")
        for name in ("artifact_path", "server_manifest"):
            path = getattr(args, name)
            if path is None or not path.is_file():
                raise RuntimeError(f"--{name.replace('_', '-')} must name a file")
            profile[name] = str(path.resolve())
    else:
        raw["runtimes"]["solver"]["options"]["backend"] = {"type": "fake", "options": {"text": "5"}}
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise RuntimeError("output directory must be empty; preserve previous evidence")
    raw["output"]["directory"] = str(args.output.resolve() / "run")
    recipe = args.output / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    started = time.monotonic()
    results = run_workflow(
        load_run_config(recipe),
        inputs=[WorkflowInput("package-smoke", "What is 2 + 3? Reply with only the number.")],
    )
    report.update(
        {
            "mode": "real_local" if args.live else "fake",
            "elapsed_s": time.monotonic() - started,
            "results": [
                {"status": r.status, "text": r.output.final_text if r.output else None}
                for r in results
            ],
        }
    )
    report["checks_passed"] = False
    (args.output / "package-report.json").write_text(json.dumps(report, indent=2))
    if (
        len(results) != 1
        or results[0].status != "completed"
        or results[0].output is None
        or not results[0].output.final_text.strip()
    ):
        raise RuntimeError("workflow failed or produced no usable text; inspect saved evidence")
    if not (args.output / "run" / "trajectories.jsonl").is_file():
        raise RuntimeError("workflow produced no trajectory")
    if args.live:
        trajectory = json.loads(
            (args.output / "run" / "trajectories.jsonl").read_text().splitlines()[0]
        )
        response = trajectory["turns"][0]["generation_response"]
        identity = response["backend_metadata"]["local_identity"]
        if identity["locally_verified"]["artifact_sha256"] != profile["artifact"]["sha256"]:
            raise RuntimeError("trajectory does not verify the declared artifact")
        if identity["server_manifest"]["sha256"] != file_sha256(Path(profile["server_manifest"])):
            raise RuntimeError("trajectory server manifest differs")
        report.update(
            local_identity=identity,
            response_model=response["backend_metadata"]["model"],
            usage=response.get("usage"),
        )
    report["checks_passed"] = True
    (args.output / "package-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
