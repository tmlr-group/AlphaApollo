"""Preflight the opt-in scientific tool bundle; runtime acceptance is not implemented yet.

Run `python -m examples.bio.tool_bundle_smoke --check-config bundle.yaml`.
Relative artifact paths are relative to the YAML file. This command checks bytes
and grants only; it does not launch a model or certify scientific-tool readiness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from .tool_bundle_config import ResolvedToolBundle, load_tool_bundle


def check_config(path: Path) -> ResolvedToolBundle:
    bundle = load_tool_bundle(path)
    bindings = []
    if bundle.config.foundation is not None:
        bindings.append(bundle.config.foundation.response_manifest)
        bindings.append(bundle.config.foundation.response_matrix)
        if bundle.config.foundation.pathway_profile is not None:
            bindings.append(bundle.config.foundation.pathway_profile)
    if bundle.config.retrieval is not None:
        bindings.append(bundle.config.retrieval.snapshot)
    for binding in bindings:
        digest = hashlib.sha256()
        with (path.parent / binding.path).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if "sha256:" + digest.hexdigest() != binding.digest:
            raise ValueError("bound artifact does not match its declared digest")
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-config", type=Path)
    mode.add_argument("--check-tools", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if args.check_tools is not None:
        if args.run_dir is None:
            parser.error("--check-tools requires --run-dir")
        from .tool_bundle_replay import run_replay_check

        try:
            report = run_replay_check(args.check_tools, args.run_dir)
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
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
    except (OSError, ValueError, yaml.YAMLError) as exc:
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
