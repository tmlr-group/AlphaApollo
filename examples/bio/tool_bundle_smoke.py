"""Preflight, replay, or run an opt-in scientific tool bundle.

Run `python -m examples.bio.tool_bundle_smoke --check-config bundle.yaml`.
Relative artifact paths are relative to the YAML file. This command checks bytes
and grants only. --check-tools executes a scripted two-run replay without a model.
Only --run-model launches the explicitly selected external agent.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import yaml

from .tool_bundle_config import ResolvedToolBundle, load_tool_bundle
from .tool_bundle_inputs import verify_bound_file


def check_config(path: Path) -> ResolvedToolBundle:
    bundle = load_tool_bundle(path)
    bindings = []
    if bundle.config.foundation is not None:
        bindings.append((bundle.config.foundation.response_manifest, 16 * 1024 * 1024))
        bindings.append((bundle.config.foundation.response_matrix, 16 * 1024 * 1024 * 1024))
        if bundle.config.foundation.pathway_profile is not None:
            bindings.append((bundle.config.foundation.pathway_profile, 16 * 1024 * 1024))
    if bundle.config.retrieval is not None:
        bindings.append((bundle.config.retrieval.snapshot, 256 * 1024 * 1024))
    for binding, max_bytes in bindings:
        verify_bound_file(binding, path.parent, max_bytes=max_bytes)
    return bundle


def _successful_model_tools(result) -> set[str]:
    """Check every retained tool step, including calls grouped into one model turn."""

    successful = set()
    for turn in result.turns:
        transition = turn.environment_transition
        parallel = transition.metadata.get("external_environment", {}).get("transitions")
        steps = (
            parallel
            if parallel is not None
            else ({"metadata": transition.metadata, "observation": transition.observation},)
        )
        for step in steps:
            response = step["metadata"].get("tool_response")
            if not isinstance(response, Mapping) or response.get("exit_code") != 0:
                continue
            observation = step["observation"]
            if isinstance(observation, Mapping):
                text = observation["content"]
            else:
                text = observation if isinstance(observation, str) else observation.content
            prefix, suffix = "<tool_response>\n", "\n</tool_response>"
            if not text.startswith(prefix) or not text.endswith(suffix):
                raise ValueError("successful tool call has no model-visible JSON payload")
            visible = json.loads(text[len(prefix) : -len(suffix)])
            if json.loads(visible["stdout"]) != json.loads(response["stdout"]):
                raise ValueError("model-visible scientific content differs from execution")
            successful.add(response["tool_id"])
    return successful


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-config", type=Path)
    mode.add_argument("--check-tools", type=Path)
    mode.add_argument("--run-model", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--agent", choices=("claude_code", "pi", "codex_via_pi"))
    parser.add_argument("--model")
    parser.add_argument("--thinking", choices=("off", "minimal", "low", "medium", "high", "xhigh"))
    parser.add_argument("--prompt-file", type=Path)
    args = parser.parse_args(argv)
    if args.run_model is not None:
        if args.run_dir is None or not args.agent or not args.model or args.prompt_file is None:
            parser.error("--run-model requires --run-dir, --agent, --model and --prompt-file")
        from .tool_bundle_runtime import run_tool_bundle_episode

        try:
            result = run_tool_bundle_episode(
                args.run_model,
                run_root=args.run_dir,
                agent=args.agent,
                model=args.model,
                prompt=args.prompt_file.read_text(encoding="utf-8"),
                thinking=args.thinking,
            )
            required_tools = result.metadata["effective_tool_ids"]
            successful = _successful_model_tools(result)
            passed = (
                result.termination_reason in {"final", "model_output"}
                and bool(required_tools)
                and set(required_tools) <= successful
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
            print(
                json.dumps({"status": "model_execution_failed", "error_type": type(exc).__name__})
            )
            return 2
        print(
            json.dumps(
                {
                    "status": "model_execution_passed" if passed else "model_execution_incomplete",
                    "tool_ids": sorted(successful),
                    "scientific_readiness": "not_certified",
                }
            )
        )
        return 0 if passed else 2
    if args.check_tools is not None:
        if args.run_dir is None:
            parser.error("--check-tools requires --run-dir")
        from .tool_bundle_replay import run_replay_check

        try:
            report = run_replay_check(args.check_tools, args.run_dir)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, yaml.YAMLError) as exc:
            print(
                json.dumps({"status": "execution_replay_failed", "error_type": type(exc).__name__})
            )
            return 2
        print(
            json.dumps(
                {key: value for key, value in report.items() if key != "tools"}, sort_keys=True
            )
        )
        return 0
    try:
        bundle = check_config(args.check_config)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        # Keep trusted paths out of the public report, including exception strings.
        print(json.dumps({"status": "configuration_failed", "error_type": type(exc).__name__}))
        return 2
    print(
        json.dumps(
            {
                "status": "configuration_validated",
                "runtime_acceptance": "not_run",
                "config_digest": bundle.config_digest,
                "config": bundle.public_projection(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
