"""Finite, evidence-bound Jev choices for the next FlashInfer revision."""

import copy
import hashlib
import json
import math
from collections import Counter

from flashinfer_bench.pipeline import immutable
from flashinfer_bench.workflow.jev import native_config

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.setup.composition import validate_composition_config

FOCUS = {
    "baseline": "Build a simple correct implementation before speculative optimization.",
    "repair": "Repair the latest reported correctness or candidate execution failure first.",
    "optimize": "Keep the correct semantics and use available timing or profiling evidence "
    "to target a measured bottleneck.",
    "redesign": "Try another kernel decomposition; keep the public interface and correctness.",
}


def best_index(records):
    eligible = [
        i
        for i, r in enumerate(records)
        if r["official_valid"] is True
        and r["feedback"]["all_workloads_correct"] is True
        and isinstance(r["search_reward"], (int, float))
        and not isinstance(r["search_reward"], bool)
        and math.isfinite(r["search_reward"])
        and r["search_reward"] > 0
    ]
    return max(eligible, key=lambda i: records[i]["search_reward"]) if eligible else None


def public_evidence(records):
    # Never send raw errors, per-workload rows, paths or evaluator metadata to Jev.
    return [
        {
            "round": r["round"],
            "official_valid": r["official_valid"],
            "all_workloads_correct": r["feedback"]["all_workloads_correct"],
            "search_reward": r["search_reward"],
            "status_counts": dict(
                Counter(
                    s
                    for s in r["feedback"].get("statuses", [])
                    if s
                    in {
                        "PASSED",
                        "COMPILE_ERROR",
                        "RUNTIME_ERROR",
                        "TIMEOUT",
                        "INCORRECT_NUMERICAL",
                        "INCORRECT_SHAPE",
                        "INCORRECT_DTYPE",
                    }
                )
            ),
        }
        for r in records
    ]


def round_manifest(config, model, public_tasks, output, records):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Jev model must be a nonempty string")
    if type(config.get("rounds")) is not int or config["rounds"] < 1:
        raise ValueError("rounds must be a positive integer")
    if config.get("history_window") is not None:
        raise ValueError("Adaptive Jev owns context selection; remove history_window")
    if len(records) >= config["rounds"]:
        raise ValueError("No generation rounds remain")
    host = native_config(config, public_tasks, output, reuse_session=True)
    # Validate fixed resources before any paid request, including every focus leaf.
    validate_composition_config(parse_run_config(host))
    for instruction in FOCUS.values():
        leaf = copy.deepcopy(host)
        leaf["workflow"]["steps"][0]["input_template"] = instruction
        validate_composition_config(parse_run_config(leaf))
    workflow = host.pop("workflow")
    fixed = [
        {"op": "role", "value": {**workflow["roles"][0], "kind": "agent"}},
        {"op": "step", "value": {"id": "solve", "role": "solver"}},
        {"op": "entry_step", "value": "solve"},
        {"op": "output_step", "value": "solve"},
    ]

    def option(name, description, **extra):
        return {"id": name, "description": description, "ops": [], **extra}

    def node(name, question, options):
        return {
            "id": name,
            "question": question,
            "options": options,
            "when": {"action": "continue"},
        }

    best = best_index(records)
    actions = [option("continue", "Spend one remaining round generating and scoring a revision.")]
    if best is not None:
        actions.append(
            option("stop", "Stop now and select the best already-scored correct source.")
        )
    parents = [option("latest" if records else "initial", "Use the latest frozen source, if any.")]
    if best is not None and best != len(records) - 1:
        parents.append(option("best", "Restore the best officially correct frozen source."))
    contexts = [option("full", "Include all frozen attempts and their public feedback.")]
    if len(records) > 2:
        contexts.append(
            option("recent_best", "Include the latest two attempts and best correct one.")
        )
    sessions = [option("fresh", "Start a new conversation from the selected source and context.")]
    if records:
        sessions.append(
            option(
                "retained",
                "Continue the previous conversation with the latest source and full history.",
                when={"parent": "latest", "context": "full"},
            )
        )
    focus = (
        ["baseline", "redesign"]
        if not records
        else ["repair", "redesign"]
        if best is None
        else ["repair", "optimize", "redesign"]
    )
    return {
        "version": 1,
        "name": "kda_adaptive_revision",
        "model": model,
        "objective": "Choose the next kernel revision from the public task and observed feedback.",
        "constraints": [
            f"At most {config['rounds']} candidates; next round {len(records) + 1}; "
            f"at most {config['max_turns']} solver turns per round.",
            "Model, thinking, sampling, tools, skills, evaluator and timing protocol are fixed.",
            "A stop requires an already-scored correct candidate. Infrastructure failures abort.",
            "Context reduction or restoring an older parent requires a fresh conversation.",
            "Scores are search feedback, not held-out results; no silent rescoring.",
            "Observed public feedback: " + json.dumps(public_evidence(records), allow_nan=False),
        ],
        "host": host,
        "nodes": [
            {
                "id": "solver",
                "question": "Which runtime is admitted?",
                "options": [
                    {
                        "id": "fixed",
                        "description": "One Pi solver and the existing evaluator",
                        "ops": fixed,
                    }
                ],
            },
            {
                "id": "action",
                "question": "Is another revision justified by the evidence and budget?",
                "options": actions,
            },
            node("parent", "Which frozen candidate should this revision start from?", parents),
            node(
                "focus",
                "What should the solver do next?",
                [
                    {
                        "id": name,
                        "description": FOCUS[name],
                        "ops": [{"op": "input_template", "step": "solve", "value": FOCUS[name]}],
                    }
                    for name in focus
                ],
            ),
            node("context", "How much prior evidence should the next solver receive?", contexts),
            node("session", "Should the next revision reuse the conversation?", sessions),
        ],
    }


def choose(
    config,
    task,
    records,
    folder,
    *,
    model,
    endpoint,
    api_key=None,
    timeout=120,
    protocol="systemone",
):
    folder.mkdir(parents=True, exist_ok=False)
    public = {"id": task.task_id, "problem": task.problem}
    (folder / "public-task.jsonl").write_text(json.dumps(public) + "\n", encoding="utf-8")
    manifest = round_manifest(
        config, model, folder / "public-task.jsonl", folder / "selection" / "policy", records
    )
    immutable(folder / "manifest.json", manifest)
    selected = decisions.decide(
        folder / "manifest.json",
        public,
        folder / "selection",
        endpoint=endpoint,
        api_key=api_key,
        timeout=timeout,
        protocol=protocol,
    )
    trace = json.loads((folder / "selection" / "trace.json").read_text())
    choice = {item["id"]: item["choice"] for item in trace}
    expected = native_config(
        config, folder / "public-task.jsonl", folder / "selection" / "policy", reuse_session=True
    )
    if choice["action"] == "continue":
        expected["workflow"]["steps"][0]["input_template"] = FOCUS[choice["focus"]]
    expected["workflow"]["name"] = manifest["name"]
    if selected != parse_run_config(expected):
        raise ConfigError("Jev selection changed fixed solver resources")
    best = best_index(records)
    parent = best if choice.get("parent") == "best" else len(records) - 1 if records else None
    history = list(range(len(records)))
    if choice.get("context") == "recent_best":
        history = sorted(
            set(range(max(0, len(records) - 2), len(records)))
            | ({best} if best is not None else set())
        )
    receipt = {
        "choices": choice,
        "parent_round": None if parent is None else parent + 1,
        "history_rounds": [i + 1 for i in history],
        "parent_source_sha256": None if parent is None else records[parent]["source_sha256"],
        "prior_results_sha256": hashlib.sha256(
            json.dumps(records, sort_keys=True).encode()
        ).hexdigest(),
        "run_yaml_sha256": hashlib.sha256((folder / "selection/run.yaml").read_bytes()).hexdigest(),
    }
    immutable(folder / "receipt.json", receipt)
    return copy.deepcopy(receipt)
