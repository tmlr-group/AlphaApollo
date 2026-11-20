"""Verify all locked predictions before the canonical test-once paired grader."""

import argparse
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

from agent_prompt import agent_interface
from experiment_assets import load_assets
from experiment_config import digest, load_recipe, require, save, sha, validate_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.test_evaluation_started = False
    try:
        grade(args)
    except Exception as exc:
        save(
            args.out / "grading-failure.json",
            {
                "status": "failed_evaluation"
                if args.test_evaluation_started
                else "invalid_grading_input",
                "reason": str(exc),
                "test_evaluation_started": args.test_evaluation_started,
            },
        )
        raise


def grade(args):
    from alphacore.storage import read_bytes
    from alphadiana.bio.content import (
        APOLLO_CAPTURE_MAX_BYTES,
        APOLLO_EPISODE_MAX_BYTES,
        read_json_values,
        require_json_values,
    )
    from alphadiana.data_preprocess.bio.state_readout_precheck import (
        EvidenceFile,
    )

    recipe = load_recipe(args.config)
    root = args.run.resolve()
    lock = read_json_values(
        EvidenceFile(
            path="predictions.lock.json", reference_path="predictions.reference.json"
        ).read(root, max_bytes=APOLLO_CAPTURE_MAX_BYTES)
    )
    require(
        lock.get("schema_version") == 2
        and type(lock.get("content_version")) is not bool
        and lock.get("content_version") == 1
        and isinstance(lock.get("capture_revision"), str)
        and re.fullmatch(r"[0-9a-f]{32}", lock["capture_revision"]) is not None,
        "use a complete content-aware version 2 capture",
    )
    require(
        lock["status"] == "complete" and len(lock["episodes"]) == recipe.episodes,
        "incomplete experiment",
    )
    require(sha(root / "preflight.json") == lock["preflight_sha256"], "preflight lock changed")
    preflight_payload = read_bytes(root, "preflight.json", limit=APOLLO_CAPTURE_MAX_BYTES)
    require_json_values(preflight_payload, lock["preflight_content"])
    original = json.loads(preflight_payload)
    require(
        original["agent_interface_sha256"]
        == digest({m: agent_interface(recipe, m) for m in recipe.methods}),
        "system prompt or model-visible tool schemas changed since inference",
    )
    locked_prechecks = {}
    for unit in original["units"]:
        ident = unit["unit_id"]
        record = unit["readout_precheck"]
        require(
            record["path"] == f"readout-prechecks/{ident}.json",
            "precheck decision lock mismatch",
        )
        require_json_values(
            json.dumps(record, allow_nan=False).encode(), lock["readout_prechecks"][ident]
        )
        path = (root / record["path"]).resolve()
        require(path.is_relative_to(root), "precheck snapshot escapes run directory")
        require_json_values(
            read_bytes(path.parent, path.name, limit=32 * 1024**2),
            lock["readout_prechecks"][ident]["decision"],
        )
        locked_prechecks[ident] = {"path": path, "decision": record["decision"]}
    require(len(locked_prechecks) == len(recipe.dataset.cells), "missing locked precheck decisions")
    runtime, units, _, current = load_assets(
        recipe,
        args.runtime,
        locked_prechecks=locked_prechecks,
    )
    require(
        all(original[k] == current[k] for k in current),
        "runtime, task, assets, or recipe changed since inference",
    )
    implementation = Path(__file__).parent
    require(
        original["runner_sha256"] == sha(implementation / "run_experiment.py")
        and all(
            sha(implementation / name) == value
            for name, value in original["implementation_sha256"].items()
        ),
        "runner implementation changed since predictions locked",
    )
    from alphadiana.data_preprocess.bio.perturbhd.evaluator import build_final_evaluator
    from alphadiana.scorer.bio import RankingSubmission, load_packaged_bio_grading_config

    by_id = {unit["unit_id"]: unit for unit in units}
    collected = {ident: {method: [] for method in recipe.methods} for ident in by_id}
    seen = set()
    # This whole loop finishes before any TEST claim is consumed.
    for entry in lock["episodes"]:
        raw_episode = entry["episode"]
        require(
            isinstance(raw_episode, list)
            and len(raw_episode) == 4
            and type(raw_episode[3]) is not bool
            and raw_episode[3] == recipe.dataset.repeat_seed,
            "invalid episode identity",
        )
        episode = [*raw_episode[:3], recipe.dataset.repeat_seed]
        ident, hallmark, method, seed = episode
        require(
            ident in by_id
            and method in recipe.methods
            and hallmark in by_id[ident]["rows"]
            and seed == recipe.dataset.repeat_seed
            and digest(episode) not in seen,
            "unexpected or duplicate episode",
        )
        seen.add(digest(episode))
        require(entry["directory"] == digest(episode), "episode directory identity mismatch")
        folder = root / "episodes" / entry["directory"]
        require(sha(folder / "receipt.json") == entry["receipt_sha256"], "episode receipt changed")
        receipt_payload = read_bytes(folder, "receipt.json", limit=APOLLO_EPISODE_MAX_BYTES)
        require_json_values(receipt_payload, entry["receipt_content"])
        receipt = json.loads(receipt_payload)
        require(
            receipt["status"] == "completed" and receipt["episode"] == episode,
            "failed or mismatched episode receipt",
        )
        require(
            receipt["total_tokens"] == sum(r["usage"]["total_tokens"] for r in receipt["requests"])
            and receipt["total_tokens"] <= recipe.agent.max_episode_tokens
            and len(receipt["requests"]) <= recipe.agent.max_llm_requests
            and len(receipt["tool_attempts"]) <= recipe.tools.max_attempts,
            "LLM/tool budget failed",
        )
        require(sha(folder / "scores.json") == receipt["scores_sha256"], "prediction hash changed")
        unit = by_id[ident]
        score_payload = read_bytes(folder, "scores.json", limit=APOLLO_EPISODE_MAX_BYTES)
        require_json_values(score_payload, entry["scores_content"])
        scores = validate_scores(json.loads(score_payload), unit["candidates"])
        state_calls = receipt["state_ledger"]["calls"] if receipt["state_ledger"] else []
        if method == "agent_only":
            require(
                not state_calls
                and all(t["tool_id"] != "state_predict" for t in receipt["tool_attempts"]),
                "Agent-only accessed STATE",
            )
        else:
            state_candidates = unit.get("state_candidates", unit["candidates"])
            require(
                1 <= len(state_calls) <= 11
                and state_calls[0]["status"] == "completed"
                and state_calls[0]["candidate_ids"] == state_candidates,
                "missing complete initial scout",
            )
            require(
                all(
                    c["cells_per_candidate"] == recipe.state.scout_cells_per_candidate
                    and c["candidate_ids"]
                    and len(set(c["candidate_ids"])) == len(c["candidate_ids"])
                    and set(c["candidate_ids"]) <= set(state_candidates)
                    and c["candidate_cells"]
                    == len(c["candidate_ids"]) * recipe.state.scout_cells_per_candidate
                    for c in state_calls
                ),
                "STATE call sampling differs from the admitted readout decision",
            )
            require(
                sum(c["candidate_cells"] for c in state_calls)
                <= len(state_candidates) * recipe.state.scout_cells_per_candidate
                + recipe.state.append_rounds
                * recipe.state.append_candidates
                * recipe.state.append_cells_per_candidate,
                "STATE target-cell budget failed",
            )
            require(
                all(len(c["candidate_ids"]) <= 5 for c in state_calls[1:]),
                "STATE append width exceeded",
            )
        collected[ident][method].extend(
            {"pert": gene, "pheno": hallmark, "hit_score": score} for gene, score in scores.items()
        )
    prepared = []
    for unit in units:
        paired = {
            method: RankingSubmission.validate(
                collected[unit["unit_id"]][method], unit["task"].package.evaluation_index
            )
            for method in recipe.methods
        }
        evaluator = build_final_evaluator(
            unit["task"],
            unit["evaluator"],
            Path(current["evaluator_ledger_root"]),
            config=load_packaged_bio_grading_config(),
        )
        prepared.append((unit, paired, evaluator))
    results = []
    for unit, paired, evaluator in prepared:
        # One protected invocation evaluates both methods over every Hallmark.
        # A grader failure consumes its claim; never delete/reset its ledger.
        args.test_evaluation_started = True
        result = evaluator.evaluate(
            initial=paired["agent_only"], final=paired["agent_state"], controls={}
        )
        record = {
            "unit_id": unit["unit_id"],
            "cell": unit["cell"],
            "agent_only": asdict(result.initial),
            "agent_state": asdict(result.final),
            "receipt": result.receipt,
            "predictions_lock_sha256": sha(root / "predictions.lock.json"),
        }
        save(args.out / (unit["cell"] + ".json"), record)
        results.append(record)
    macro = {
        method: {
            metric: sum(r[method][metric] for r in results) / len(results)
            for metric in ("recall_at_budget", "recall_at_fdr")
        }
        for method in recipe.methods
    }
    save(
        args.out / "acceptance.json",
        {
            "status": "graded",
            "units": results,
            "macro": macro,
            "paired_delta": {
                metric: macro["agent_state"][metric] - macro["agent_only"][metric]
                for metric in ("recall_at_budget", "recall_at_fdr")
            },
            "episodes": recipe.episodes,
            "new_TEST_claims": len(results),
            "training_performed": False,
        },
    )
    print(json.dumps({"status": "graded", "units": len(results), "episodes": recipe.episodes}))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "blocked_or_failed", "reason": str(exc)}))
        raise SystemExit(2) from exc
