"""Replay the historical five rounds from public, normalized saved responses.

The loop deliberately preserves the original prompt strings and context JSON.
It is separate from hypothesis_loop_v1, which has a different experiment contract.
"""

import csv
import io
import json

from .assets import frozen, read, require, verify_assets
from .bank import EpisodeTools
from .prompts import scores_valid


def definitions(arm):
    score = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"gene": {"type": "string"}, "hit_score": {"type": "number"}},
            "required": ["gene", "hit_score"],
            "additionalProperties": False,
        },
    }
    props = {"scores": score}
    required = ["scores"]
    if arm != "R":
        props["candidates"] = {"type": "array", "items": {"type": "string"}}
        required += ["candidates"]
    main = "record_review" if arm == "R" else "state_predict"
    defs = [
        {
            "type": "function",
            "name": main,
            "description": "Record all100current scores"
            + (
                "; append exactly4distinct candidates by8cells each"
                if arm != "R"
                else "; no prediction evidence available"
            ),
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
            "strict": False,
        }
    ]
    if arm == "T":
        for name, desc, extra, req in [
            (
                "anndata_qc",
                "Inspect validated predicted matrix shape/finite values/coverage; "
                "not count-depth QC",
                {},
                [],
            ),
            (
                "feature_lookup",
                "Check requested gene identifiers against mapper feature support",
                {"genes": {"type": "array", "items": {"type": "string"}}},
                ["genes"],
            ),
            (
                "signed_gene_effects",
                (
                    "Inspect at most10largest absolute signed predicted gene deltas; no "
                    "normalization or significance"
                ),
                {"limit": {"type": "integer", "minimum": 1, "maximum": 10}},
                ["limit"],
            ),
            (
                "analysis_evidence_query",
                "Retrieve only currently granted block effect values for a candidate",
                {},
                [],
            ),
        ]:
            defs.append(
                {
                    "type": "function",
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {"candidate": {"type": "string"}, **extra},
                        "required": ["candidate"] + req,
                        "additionalProperties": False,
                    },
                    "strict": False,
                }
            )
    return defs


def replay_episode(root, arm, pheno, request):
    config = frozen()
    require(arm in config["arms"] and pheno in config["phenotype_ids"], "Unknown episode")
    verify_assets(root, ["assets/priors.json", f"assets/prompts/{pheno}.txt"])
    ids = config["candidate_ids"]
    original = (root / "assets/prompts" / (pheno + ".txt")).read_text(encoding="utf-8")
    task = original[: original.rindex("Return ONLY a CSV")].rstrip()
    previous = read(root / "assets/priors.json")[pheno]
    e = EpisodeTools(root, pheno) if arm != "R" else None
    results = []
    history = []
    usage = 0
    guidance = (
        "You are reviewing the same Mini_Cell ranking across five stages. The "
        "prior scores are your previous public answer, not ground truth. No "
        "evaluation outcomes are provided. Keep the task and training examples "
        "unchanged. STATE outputs, when granted, are model predictions, not "
        "measured experiments. Mapper effects are not calibrated hit "
        "probabilities. Sampling stability does not remove model bias. You may "
        "disagree with STATE and retain your previous judgment. Generated-cell "
        "diagnostics are not independent biological experiments. No external "
        "information or future blocks are available. "
    )
    for step in range(6):
        final = step == 5
        if arm == "R":
            instruction = (
                "This is the reasoning-only control. No STATE or diagnostics are "
                "available. Do not invent tool observations."
            )
        else:
            instruction = (
                "The same64basal cells condition STATE. Each block has8target cells and"
                " its own64predicted controls. You have5append rounds. Each round "
                "selects exactly4distinct listed genes, each receiving8additional "
                "cells. Candidates can repeat across rounds; only their next block is "
                "granted. Consider promising and uncertain candidates."
            )
        if arm == "T":
            instruction += (
                " You may also call at most2of the granted diagnostic tools per round, "
                "on any listed candidate. Diagnostics inspect current accumulated "
                "predictions after the append and must not be interpreted as measured "
                "AUCell or biological significance."
            )
        if final:
            instruction += (
                " FINAL STAGE: return ONLY two-column gene,hit_score CSV, all100genes "
                "in original order, no header or explanations. Scores0..100. Do not "
                "force exactly2highscores or copy mapper ranks."
            )
        else:
            instruction += (
                " INTERMEDIATE STAGE: call "
                + ("record_review" if arm == "R" else "state_predict")
                + " exactly once. Supply scores for ALL100genes in original order"
                + (" and exactly4distinct candidates" if arm != "R" else "")
                + ". Do not return a final CSV yet."
            )
        context = {
            "stage": step,
            "max_append_rounds": 5,
            "previous_scores": previous,
            "last_tool_results": results,
            "current_state_summary": e.snapshot() if e else None,
        }
        body = {
            "model": "gpt-6-astra",
            "store": False,
            "stream": True,
            "instructions": "You are a helpful assistant.",
            "reasoning": {"effort": "medium"},
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": task
                            + "\n\n"
                            + guidance
                            + instruction
                            + "\n\nCURRENT EPISODE STATE\n"
                            + json.dumps(context, separators=(",", ":")),
                        }
                    ],
                }
            ],
        }
        if not final:
            body.update(
                tools=definitions(arm), tool_choice="required", parallel_tool_calls=arm == "T"
            )
        else:
            body.update(tool_choice="none", parallel_tool_calls=False)
        response = request(arm, pheno, step, body)
        require(
            response.get("status") == "completed" and response.get("model") == config["model"],
            "Unsettled or wrong-model response",
        )
        require(
            type(response["usage"]["total_tokens"]) is int
            and response["usage"]["total_tokens"] >= 0,
            "Invalid usage",
        )
        usage += response["usage"]["total_tokens"]
        if final:
            rows = list(csv.reader(io.StringIO(response["text"].strip())))
            require(all(len(row) == 2 for row in rows), "Invalid historical response")
            previous = scores_valid(
                [{"gene": row[0].strip(), "hit_score": float(row[1])} for row in rows], ids
            )
            require(not response["calls"], "Unexpected final tool calls")
        else:
            calls = response["calls"]
            main = "record_review" if arm == "R" else "state_predict"
            prim = [c for c in calls if c["name"] == main]
            require(len(prim) == 1, "Missing/duplicate main action")
            require(len(calls) <= (3 if arm == "T" else 1), "Too many tools")
            args = json.loads(prim[0]["arguments"])
            require(
                set(args) == ({"scores"} if arm == "R" else {"scores", "candidates"}),
                "Invalid historical response",
            )
            previous = scores_valid(args["scores"], ids)
            results = []
            if e:
                results.append({"tool": "state_predict", "result": e.append(args["candidates"])})
            else:
                results.append(
                    {
                        "tool": "record_review",
                        "result": {"recorded": True, "new_experimental_information": False},
                    }
                )
            for c in calls:
                if c is prim[0]:
                    continue
                require(arm == "T", "Invalid historical response")
                output = e.diagnostic(c["name"], json.loads(c["arguments"]))
                results.append({"tool": c["name"], "result": output})
        history.append(
            {
                "stage": step,
                "scores": previous,
                "tool_results": results if not final else [],
                "logical_blocks": int(e.count.sum()) if e else 0,
            }
        )
    result = {
        "arm": arm,
        "pheno": pheno,
        "scores": previous,
        "usage_tokens": usage,
        "responses": 6,
        "logical_state_blocks": int(e.count.sum()) if e else 0,
        "tool_history": history,
        "state_only_scores": e.snapshot() if e else None,
    }
    return result
