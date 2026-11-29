"""Offline prompt build, response replay and sealed-output scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .assets import frozen, read, require, sealed_episodes, verify_assets
from .prompts import build_prompt, direct_request
from .replay import replay_episode


def compare(actual, expected, path="episode"):
    """Allow CPU BLAS rounding in mapped effects; require other fields to match."""
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and actual.keys() == expected.keys(), "Key mismatch: " + path
        )
        for key in expected:
            compare(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected), "Length mismatch: " + path
        )
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(expected, float) and any(
        key in path
        for key in ("predicted_effect", "block_sampling_sd", "granted_block_effects", ".delta")
    ):
        require(np.isclose(actual, expected, rtol=0, atol=1e-12), "Mapped value mismatch: " + path)
    else:
        require(actual == expected, "Value mismatch: " + path)


def replay(root):
    config = frozen()
    verify_assets(root, config["asset_sha256"])
    episodes = sealed_episodes(root)
    audit = read(root / "verification/final-server-audit.json")
    expected_jobs = {
        f"{arm}--{pheno}--{step}"
        for arm in config["arms"]
        for pheno in config["phenotype_ids"]
        for step in range(6)
    }
    require(set(audit["response_hashes"]) == expected_jobs, "Incomplete response audit")
    counts = {}
    request_hashes = {}

    def response(arm, pheno, step, body):
        job = f"{arm}--{pheno}--{step}"
        saved = read(root / "relay-receipts" / job / "response.json")
        # The server persisted indent=2 JSON without a newline; local copies add one.
        digest = hashlib.sha256(json.dumps(saved, indent=2, allow_nan=False).encode()).hexdigest()
        require(digest == audit["response_hashes"][job], "Response hash mismatch: " + job)
        request_hashes[job] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        for call in saved["calls"]:
            counts[call["name"]] = counts.get(call["name"], 0) + 1
        return saved

    for expected in episodes:
        actual = replay_episode(root, expected["arm"], expected["pheno"], response)
        compare(actual, expected)
    require(len(request_hashes) == 900, "Incomplete response replay")
    return {
        "status": "passed",
        "episodes": 150,
        "responses": 900,
        "tool_calls": counts,
        "request_hashes": request_hashes,
        "new_model_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prompts = commands.add_parser("prompts")
    prompts.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Original AUCell parquet; only TRAIN rows are read",
    )
    prompts.add_argument("--output", type=Path, required=True)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--bundle", type=Path, required=True)
    replay_parser.add_argument("--output", type=Path, required=True)
    grader = commands.add_parser("grade")
    grader.add_argument("--bundle", type=Path, required=True)
    grader.add_argument("--evaluator", type=Path, required=True)
    grader.add_argument("--truth", type=Path, required=True)
    grader.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prompts":
        require(not args.output.exists(), "Output already exists")
        train = pd.read_parquet(
            args.source,
            filters=[("split-1", "=", "train")],
            columns=["pert", "pheno", "mean_diff", "split-1"],
        )
        requests = {}
        for pheno in frozen()["phenotype_ids"]:
            prompt = build_prompt(train[train.pheno == pheno], pheno)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            require(
                digest == frozen()["prompt_text_sha256"][pheno],
                "Prompt differs from frozen run: " + pheno,
            )
            requests[pheno] = direct_request(prompt)
        args.output.mkdir(parents=True)
        for pheno, body in requests.items():
            (args.output / (pheno + ".json")).write_text(
                json.dumps(body, indent=2), encoding="utf-8"
            )
        print(
            json.dumps(
                {"requests": len(requests), "test_effects_read": False, "new_model_calls": 0}
            )
        )
    elif args.command == "replay":
        require(not args.output.exists(), "Output already exists")
        report = replay(args.bundle)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: val for key, val in report.items() if key != "request_hashes"}))
    else:
        from .grade import grade

        print(json.dumps(grade(args.bundle, args.evaluator, args.truth, args.output), indent=2))


if __name__ == "__main__":
    main()
