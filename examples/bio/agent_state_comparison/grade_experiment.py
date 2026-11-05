"""Verify all locked predictions before the canonical test-once paired grader."""

import argparse
import json
import os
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
    recipe = load_recipe(args.config)
    runtime, units, _, current = load_assets(recipe, args.runtime)
    root = args.run.resolve()
    lock = json.loads((root / "predictions.lock.json").read_text())
    require(
        lock["status"] == "complete" and len(lock["episodes"]) == recipe.episodes,
        "incomplete experiment",
    )
    require(sha(root / "preflight.json") == lock["preflight_sha256"], "preflight lock changed")
    original = json.loads((root / "preflight.json").read_text())
    require(
        original["agent_interface_sha256"]
        == digest({m: agent_interface(recipe, m) for m in recipe.methods}),
        "system prompt or model-visible tool schemas changed since inference",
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
    from alphaapollo.data_preprocess.bio.perturbhd.evaluator import build_final_evaluator
    from alphaapollo.integrations.diana.grading.bio import (
        RankingSubmission,
        load_packaged_bio_grading_config,
    )

    by_id = {unit["unit_id"]: unit for unit in units}
    collected = {ident: {method: [] for method in recipe.methods} for ident in by_id}
    seen = set()
    # This whole loop finishes before any TEST claim is consumed.
    for entry in lock["episodes"]:
        episode = entry["episode"]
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
        receipt = json.loads((folder / "receipt.json").read_text())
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
        scores = validate_scores(
            json.loads((folder / "scores.json").read_text()), unit["candidates"]
        )
        state_calls = receipt["state_ledger"]["calls"] if receipt["state_ledger"] else []
        if method == "agent_only":
            require(
                not state_calls
                and all(t["tool_id"] != "state_predict" for t in receipt["tool_attempts"]),
                "Agent-only accessed STATE",
            )
        else:
            require(
                1 <= len(state_calls) <= 11
                and state_calls[0]["status"] == "completed"
                and state_calls[0]["candidate_ids"] == unit["candidates"],
                "missing complete initial scout",
            )
            require(
                sum(c["candidate_cells"] for c in state_calls) <= len(unit["candidates"]) * 8 + 400,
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
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for unit, paired, evaluator in prepared:
        # One protected invocation evaluates both methods over every Hallmark.
        # A grader failure consumes its claim; never delete/reset its ledger.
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
