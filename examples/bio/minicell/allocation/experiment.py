"""Serial, resumable allocation episodes using the canonical journal and ledger.

Each provider exchange and tool transaction has a durable receipt. An unfinished
tool transaction is inspected, never blindly executed again. A queued model request
is not a failed episode and can be resumed by the same command.
"""

import fcntl
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from alphacore.artifacts.schemas import ArtifactRef

from alphaapollo.domains.bio.tools.research_protocol import ResearchJournal, RoundBinding
from alphaapollo.prompts import prompt_resource
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from examples.bio.adaptive_vc import AdaptiveVCBudget, AdaptiveVCBudgetLedger
from examples.bio.minicell.assets import require, sha

from .config import digest, read, save
from .tools import ReplayPredictor, executor, provider_tools


class AwaitingResponse(Exception):
    """The queue transport has persisted a request but no response is available."""


class QueuePlanner:
    def __init__(self, root):
        self.root = Path(root)

    def __call__(self, key, body):
        path = self.root / key
        request = path / "request.json"
        if request.exists():
            require(read(request) == body, "queued provider request changed")
        else:
            save(request, body)
        if not (path / "response.json").exists():
            raise AwaitingResponse(key)
        return read(path / "response.json")


def snapshot(bank, ledger, group, phenotype):
    calls = ledger.snapshot()["calls"]
    require(
        all(c["status"] == "completed" for c in calls),
        "unsettled STATE reservation requires inspection",
    )
    counts = Counter(c for call in calls for c in call["candidate_ids"])
    mapped = bank.mapped(group, phenotype)
    rows = []
    for i, c in enumerate(bank.ids):
        n = counts[c]
        require(1 <= n <= 11, "candidate is unobserved or over budget")
        values = mapped[i, :n]
        rows.append(
            {
                "candidate_id": c,
                "effect": float(values.mean()),
                "target_cells": n * 8,
                "block_sd": float(values.std(ddof=1)) if n > 1 else None,
            }
        )
    return rows


def top_five(rows):
    # Python's stable sort retains the canonical candidate order on ties.
    return [r["candidate_id"] for r in sorted(rows, key=lambda r: -r["effect"])[:5]]


def invoke(tool_executor, root, tool_id, arguments, call_id, run_id):
    path = root / "tools" / call_id
    request = {"tool_id": tool_id, "arguments": arguments, "call_id": call_id}
    response_path = path / "response.json"
    if response_path.exists():
        require(read(path / "request.json") == request, "tool replay identity changed")
        return decode_response(read(response_path))
    require(
        not (path / "request.json").exists(),
        "unsettled tool transaction; inspect journal/ledger before recovery",
    )
    save(path / "request.json", request)
    response = tool_executor.execute(
        ToolRequest(source="minicell-allocation", **request), ExecutionContext(session_id=run_id)
    )
    save(
        response_path,
        {
            "call_id": response.call_id,
            "tool_id": response.tool_id,
            "stdout": response.stdout,
            "stderr": response.stderr,
            "exit_code": response.exit_code,
            "artifacts": [r.model_dump(mode="json") for r in response.artifacts],
        },
    )
    return response


def accepted(response):
    require(response.exit_code == 0, "tool failed: " + response.stderr)
    return json.loads(response.stdout)["result"]


def public_grants(root):
    refs = {}
    for path in sorted((root / "tools").glob("*/response.json")):
        for ref in decode_response(read(path)).artifacts:
            refs[ref.id] = ref
    return tuple(refs.values())


def decode_response(value):
    return ToolResponse(
        **{**value, "artifacts": tuple(ArtifactRef.model_validate(r) for r in value["artifacts"])}
    )


def validate_reply(reply, config):
    require(
        set(reply) == {"status", "model", "usage", "calls", "text", "provider_identity"},
        "invalid provider receipt fields",
    )
    require(
        reply["status"] == "completed" and reply["model"] == config.planner.model,
        "provider failed or model changed",
    )
    require(
        reply["provider_identity"] == config.planner.provider_identity, "provider identity changed"
    )
    tokens = (reply["usage"] or {}).get("total_tokens")
    require(type(tokens) is int and tokens >= 0, "provider usage unavailable")
    require(
        isinstance(reply["calls"], list) and len(reply["calls"]) == 1,
        "exactly one tool call per provider exchange required",
    )
    call = reply["calls"][0]
    require(
        set(call) == {"name", "arguments"} and isinstance(call["arguments"], dict),
        "invalid function call",
    )
    return tokens


def run_episode(config, bank, output, *, phenotype, repeat, arm, planner=None, manager=None):
    config.require_arm(arm)
    if config.engineering_acceptance:
        require(
            (arm, phenotype, repeat) == ("T", "HALLMARK_NOTCH_SIGNALING", 0),
            "engineering acceptance task differs",
        )
    require(sha(bank.root / "manifest.json") == config.bank_manifest_sha256, "bank/config mismatch")
    require(
        phenotype in bank.phenotypes and type(repeat) is int and repeat in range(3), "invalid task"
    )
    require(
        hashlib.sha256(
            prompt_resource("domains.bio.minicell.allocation", suffix=".txt").read_bytes()
        ).hexdigest()
        == config.prompt_sha256,
        "instruction changed",
    )
    if arm in {"T", "A_database"}:
        require(
            sha(Path(config.retrieval.cache_dir) / "retrieval.sqlite3")
            == config.retrieval_snapshot_sha256,
            "retrieval snapshot changed",
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _episode(config, bank, output, phenotype, repeat, arm, planner, manager)


def _episode(config, bank, root, phenotype, repeat, arm, planner, manager):
    identity = {
        "config_sha256": config.identity(),
        "bank_sha256": config.bank_manifest_sha256,
        "phenotype": phenotype,
        "repeat": repeat,
        "arm": arm,
    }
    run_id = digest(identity)
    if (root / "identity.json").exists():
        require(read(root / "identity.json") == identity, "episode configuration changed")
    else:
        save(root / "identity.json", identity)
    from .audit import audit_episode

    audit_episode(root)
    if (root / "seal.json").exists():
        return read(root / "predictions.json")
    group = config.repeat_to_rng_group[repeat]
    ledger = AdaptiveVCBudgetLedger(
        root / "ledger.json",
        budget=AdaptiveVCBudget(1200, 11, 88, tuple(range(11))),
        candidates=bank.ids,
        cells_per_candidate=8,
    )
    if not ledger.path.exists():
        ledger.initialize()
    store = ArtifactStore(root / "artifacts")
    predictor = ReplayPredictor(bank, group, phenotype, ledger, store)
    # The scout is coordinator-owned and charged separately for every arm.
    scout = invoke(
        executor(config, "A", predictor),
        root,
        "state_predict",
        {"candidate_ids": bank.ids},
        "scout",
        run_id,
    )
    accepted(scout)
    fixed = (
        read(root / "fixed.json")
        if (root / "fixed.json").exists()
        else top_five(snapshot(bank, ledger, group, phenotype))
    )
    if not (root / "fixed.json").exists():
        save(root / "fixed.json", fixed)
    journal = ResearchJournal(root / "journal.json")
    if not journal.path.exists():
        journal.initialize(run_id)
    try:
        for index in range(1, 11):
            round_path = root / "rounds" / str(index)
            if (round_path / "complete.json").exists():
                continue
            if (round_path / "binding.json").exists():
                binding = RoundBinding(**read(round_path / "binding.json"))
            else:
                binding = journal.open_round(run_id, max_tool_calls=config.max_tool_attempts)
                save(round_path / "binding.json", asdict(binding))
            tool_executor = executor(
                config, arm, predictor, journal, binding, public_grants(root), manager
            )
            if arm in {"F", "G"}:
                choices_path = round_path / "choices.json"
                if choices_path.exists():
                    choices = read(choices_path)
                else:
                    choices = (
                        fixed if arm == "F" else top_five(snapshot(bank, ledger, group, phenotype))
                    )
                    save(choices_path, choices)
                plan = {
                    "hypothesis": f"{arm} allocation policy",
                    "candidate_ids": choices,
                    "predicted_observation": "Refine the selected Hallmark effects",
                    "falsification_condition": "Updated effects change the top-five set",
                }
                accepted(
                    invoke(
                        tool_executor,
                        root,
                        "record_experiment_plan",
                        plan,
                        f"r{index}-plan",
                        run_id,
                    )
                )
                result = accepted(
                    invoke(
                        tool_executor,
                        root,
                        "state_predict",
                        {"candidate_ids": choices},
                        f"r{index}-state",
                        run_id,
                    )
                )
                interpretation = {
                    "interpretation": "Recorded the observed signed Hallmark effects",
                    "claims": [
                        {
                            "candidate_id": c,
                            "response_artifact_id": result["response_manifest_artifact_id"],
                            "value": result["effects"][c],
                        }
                        for c in choices
                    ],
                }
                accepted(
                    invoke(
                        tool_executor,
                        root,
                        "record_experiment_interpretation",
                        interpretation,
                        f"r{index}-interpret",
                        run_id,
                    )
                )
            else:
                require(planner is not None, "Agent arm requires a provider or queue transport")
                _agent_round(
                    config,
                    bank,
                    predictor,
                    root,
                    round_path,
                    index,
                    run_id,
                    phenotype,
                    journal,
                    binding,
                    tool_executor,
                    planner,
                    ledger,
                )
            # A crash after close_round but before checkpoint publication is safe to resume.
            if journal.public_records()[-1]["phase"] != "closed":
                journal.close_round(binding)
            require(len(ledger.snapshot()["calls"]) == index + 1, "wrong STATE call count")
            save(
                round_path / "complete.json",
                {"round": index, "snapshot": snapshot(bank, ledger, group, phenotype)},
            )
        rows = snapshot(bank, ledger, group, phenotype)
        require(sum(r["target_cells"] for r in rows) == 1200, "incorrect final cell budget")
        # Independent cumulative-expression calculation checks the mapper path.
        counts = [r["target_cells"] // 8 for r in rows]
        pi = bank.phenotypes.index(phenotype)
        deltas = np.stack([bank.values[group, i, :n].mean(axis=0) for i, n in enumerate(counts)])
        direct = ((deltas - bank.head["x_mean"]) / bank.head["x_scale"]) @ bank.head[
            "coefficients"
        ][pi] + bank.head["intercept"][pi]
        np.testing.assert_allclose(
            direct, [r["effect"] for r in rows], rtol=0, atol=config.mapper_atol
        )
        result = {
            **identity,
            "synthetic": bank.manifest["synthetic"],
            "scores": rows,
            "logical_state_calls": 11,
            "logical_candidate_cells": 1200,
            "new_gpu_calls": 0,
            "final_ranking_owner": config.final_ranking_owner,
            "cost": episode_cost(root),
        }
        save(root / "predictions.json", result)
        audit_episode(root)
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.name not in {"failure.json", "seal.json", ".lock"}
            and (p.suffix == ".json" or "artifacts" in p.relative_to(root).parts)
        ]
        save(
            root / "seal.json",
            {
                "identity": identity,
                "files": {str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in files},
            },
        )
        return result
    except AwaitingResponse:
        raise
    except Exception as error:
        save(
            root / "failures" / (str(len(list((root / "failures").glob("*.json")))) + ".json"),
            {
                "error_type": type(error).__name__,
                "message": str(error),
                "ledger": ledger.snapshot(),
                "records": journal.public_records(),
            },
        )
        raise


def _agent_round(
    config,
    bank,
    predictor,
    root,
    round_path,
    index,
    run_id,
    phenotype,
    journal,
    binding,
    tool_executor,
    planner,
    ledger,
):
    context_path = round_path / "context.json"
    if not context_path.exists():
        save(
            context_path,
            {
                "round": index,
                "max_tool_attempts": config.max_tool_attempts,
                "current_state": snapshot(bank, ledger, predictor.group, phenotype),
                "scout_response": accepted(
                    decode_response(read(root / "tools/scout/response.json"))
                ),
                "prior_records": journal.public_records()[:-1],
            },
        )
    prompt = (
        bank.prompts[phenotype]
        + "\n\n"
        + prompt_resource("domains.bio.minicell.allocation", suffix=".txt").read_text()
        + "\n"
        + json.dumps(read(context_path))
    )
    if config.engineering_acceptance and index == 1:
        suffix = prompt_resource("domains.bio.minicell.tool_acceptance", suffix=".txt")
        require(
            hashlib.sha256(suffix.read_bytes()).hexdigest() == config.acceptance_prompt_sha256,
            "acceptance prompt changed",
        )
        prompt += "\n\n" + suffix.read_text(encoding="utf-8")
    messages = [{"role": "user", "content": prompt}]
    for turn in range(config.max_tool_attempts):
        path = round_path / "exchanges" / str(turn)
        key = f"{run_id}-{index}-{turn}"
        body = {
            "model": config.planner.model,
            "reasoning": {"effort": config.planner.reasoning_effort},
            "input": messages,
            "tools": provider_tools(tool_executor),
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "instructions": "You are a helpful assistant.",
            "store": False,
            "stream": True,
        }
        if (path / "response.json").exists():
            require(read(path / "request.json") == body, "provider replay prompt changed")
            reply = read(path / "response.json")
        else:
            save(path / "request.json", body)
            reply = planner(key, body)
            save(path / "response.json", reply)
        validate_reply(reply, config)
        call = reply["calls"][0]
        response = invoke(
            tool_executor, root, call["name"], call["arguments"], f"r{index}-t{turn}", run_id
        )
        messages += [
            {"role": "assistant", "content": json.dumps(call)},
            {"role": "user", "content": "Tool result: " + response.stdout + "\n" + response.stderr},
        ]
        if journal.public_records()[-1]["phase"] in {"interpreted", "closed"}:
            return
    raise RuntimeError("round exhausted its tool attempts without accepted interpretation")


def episode_cost(root):
    tools = Counter()
    rejected = Counter()
    for path in (root / "tools").glob("*/response.json"):
        response = read(path)
        tools[response["tool_id"]] += 1
        if response["exit_code"] != 0:
            rejected[response["tool_id"]] += 1
    replies = [read(p) for p in (root / "rounds").glob("*/exchanges/*/response.json")]
    return {
        "model_successes": len(replies),
        "known_success_tokens": sum(r["usage"]["total_tokens"] for r in replies),
        "tool_attempts": dict(tools),
        "tool_rejections": dict(rejected),
        "failure_receipts": len(list((root / "failures").glob("*.json"))),
        "unsettled_provider_cost": "see the shared transport usage receipt; never assumed zero",
    }
