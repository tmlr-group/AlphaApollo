"""Select a KDA session strategy with Jev; execute only through the KDA runner."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flashinfer_bench.pipeline import apollo as run_one  # noqa: E402

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import ConfigError, parse_run_config


def native_config(config, public_tasks, output, *, reuse_session):
    """Describe the single-solver control slice; KDA owns the outer revision loop."""
    return {
        "version": 1,
        "dataset": {
            "path": str(public_tasks),
            "format": "jsonl",
            "id_key": "id",
            "input_key": "problem",
        },
        "output": {"directory": str(output), "format": "jsonl"},
        "execution": {"samples": 1, "concurrency": 1, "resume": False},
        "environment": {"type": "none"},
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {
                    "agent": "pi",
                    "model": config["model"],
                    "candidate_file": "main.py",
                    "reuse_workspace": True,
                    "reuse_session": reuse_session,
                    "session": {
                        "provider": config["provider"],
                        "thinking": config["thinking"],
                        "context_limit": config["context_limit"],
                        "max_turns": config["max_turns"],
                        "sampling": config["sampling"],
                        "isolate_discovery": True,
                        "timeout_s": None,
                    },
                },
            }
        },
        "verifiers": {},
        "workflow": {
            "version": 1,
            "name": "kda_session_selection",
            "roles": [{"id": "solver", "target": "solver", "system_prompt": config["system"]}],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
            "transitions": [],
        },
    }


def build_manifest(config, model, public_tasks, output):
    """Expose only fresh/retained sessions, with all task-solving resources fixed."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Jev model must be a nonempty string")
    if type(config.get("rounds")) is not int or config["rounds"] < 1:
        raise ValueError("rounds must be a positive integer")
    if config.get("history_window") is not None:
        raise ValueError("This two-choice menu does not support history_window")
    host = native_config(config, public_tasks, output, reuse_session=False)
    workflow = host.pop("workflow")
    fixed = [
        {"op": "role", "value": {**workflow["roles"][0], "kind": "agent"}},
        {"op": "step", "value": {"id": "solve", "role": "solver"}},
        {"op": "entry_step", "value": "solve"},
        {"op": "output_step", "value": "solve"},
    ]
    options = []
    for name, reuse, description in (
        (
            "fresh",
            False,
            "Start each round fresh, inheriting the frozen source and public feedback.",
        ),
        ("retained", True, "Keep the conversation and workspace across feedback revisions."),
    ):
        runtime = copy.deepcopy(host["runtimes"]["solver"])
        runtime["options"]["reuse_session"] = reuse
        options.append(
            {
                "id": name,
                "description": description,
                "ops": [{"op": "runtime", "id": "solver", "value": runtime}],
            }
        )
    return {
        "version": 1,
        "name": workflow["name"],
        "model": model,
        "objective": "Choose a conversation strategy for the fixed single-solver revision loop.",
        "constraints": [
            f"Fixed budget: {config['rounds']} rounds; "
            f"at most {config['max_turns']} turns per round.",
            "The policy model, prompts, tools, pinned skills, workspace and evaluator are fixed.",
            "Both strategies retain main.py. Only conversation retention changes.",
            "Use only the public task. No task scores or private evaluation inputs are available.",
        ],
        "host": host,
        "nodes": [
            {
                "id": "solver",
                "question": "Which execution structure is available?",
                "options": [{"id": "fixed", "description": "One KDA solver", "ops": fixed}],
            },
            {
                "id": "session",
                "question": "Which conversation strategy fits this task?",
                "options": options,
            },
        ],
    }


def select_and_run(
    config,
    directory,
    *,
    model,
    endpoint,
    api_key=None,
    timeout=120,
    execute=False,
    adaptive=False,
    protocol="systemone",
):
    """Freeze inputs, select and admit one control slice, then use the unchanged KDA loop."""
    config = copy.deepcopy(config)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(directory)
    for key in (
        "run_id",
        "pi_cli",
        "task_file",
        "skills_directory",
        "audit_directory",
        "workspace_root",
        "ncu_config",
        "queue_directory",
    ):
        if key == "ncu_config" and key in config and config[key] is None:
            continue
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"KDA configuration requires a nonempty {key}")
        if key not in {"run_id", "pi_cli"} or (key == "pi_cli" and "/" in config[key]):
            config[key] = str(Path(config[key]).expanduser().resolve())
    task_bytes = Path(config["task_file"]).read_bytes()
    task = json.loads(task_bytes)
    public = {"id": task["task_id"], "problem": task["problem"]}
    if not isinstance(task.get("metadata", {}).get("flashinfer"), dict):
        raise ValueError("task requires FlashInfer metadata for the existing evaluator")
    if adaptive:
        from flashinfer_bench.pipeline.jev import run_adaptive

        return run_adaptive(
            config,
            task,
            directory,
            model=model,
            endpoint=endpoint,
            api_key=api_key,
            timeout=timeout,
            execute=execute,
            protocol=protocol,
        )
    public_tasks = directory / "public-task.jsonl"
    manifest = build_manifest(config, model, public_tasks, directory / "selection" / "policy")
    # Native admission is also performed by decide. Validate both menu leaves now,
    # so an invalid unused option cannot consume a decision-model request.
    from alphaapollo.workflows.setup.composition import validate_composition_config

    for reuse in (False, True):
        expected = parse_run_config(
            native_config(
                config, public_tasks, directory / "selection" / "policy", reuse_session=reuse
            )
        )
        validate_composition_config(expected)
    decisions._advance(manifest, public, None)
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)

    def save(name, value):
        (directory / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    stage = "selection"
    try:
        (directory / "task.json").write_bytes(task_bytes)
        public_tasks.write_text(json.dumps(public, ensure_ascii=False) + "\n")
        save("source-config.json", config)
        save("manifest.json", manifest)
        save("status.json", {"stage": stage, "state": "running"})
        selected = decisions.decide(
            directory / "manifest.json",
            public,
            directory / "selection",
            endpoint=endpoint,
            api_key=api_key,
            timeout=timeout,
            protocol=protocol,
        )
        reuse = selected.runtimes["solver"].options["reuse_session"]
        expected = parse_run_config(
            native_config(
                config, public_tasks, directory / "selection" / "policy", reuse_session=reuse
            )
        )
        if type(reuse) is not bool or selected != expected:
            raise ConfigError("Selected workflow differs from the fixed KDA session contract")
        stage = "adaptation"
        adapted = {
            **config,
            "reuse_session": reuse,
            "task_file": str(directory / "task.json"),
            "output_directory": str(directory / "policy"),
        }
        save("kda-config.json", adapted)
        receipt = {
            "task_id": task["task_id"],
            "task_sha256": hashlib.sha256(task_bytes).hexdigest(),
            "run_yaml_sha256": hashlib.sha256(
                (directory / "selection/run.yaml").read_bytes()
            ).hexdigest(),
            "kda_config_sha256": hashlib.sha256(
                (directory / "kda-config.json").read_bytes()
            ).hexdigest(),
            "reuse_session": reuse,
            "rounds": config["rounds"],
            "max_turns": config["max_turns"],
        }
        save("receipt.json", receipt)
        save("status.json", {"stage": stage, "state": "prepared"})
        if execute:
            stage = "kda"
            save("status.json", {"stage": stage, "state": "running"})
            run_one.run(adapted)
            save("status.json", {"stage": stage, "state": "completed"})
        return adapted
    except Exception as exc:
        save("status.json", {"stage": stage, "state": "failed", "error": type(exc).__name__})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Existing operator-owned KDA JSON configuration")
    parser.add_argument("--output", type=Path, required=True, help="New private evidence directory")
    parser.add_argument("--model", required=True, help="Exact Jev decision model identifier")
    parser.add_argument("--endpoint", required=True, help="Full System One URL")
    parser.add_argument("--api-key-env", default="JEV_API_KEY")
    parser.add_argument("--protocol", choices=("systemone", "openai"), default="systemone")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--execute", action="store_true", help="Run the selected KDA configuration")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Let Jev choose each revision's action, parent, focus, session and context",
    )
    args = parser.parse_args(argv)
    select_and_run(
        json.loads(args.config.read_text()),
        args.output,
        model=args.model,
        endpoint=args.endpoint,
        api_key=os.environ.get(args.api_key_env),
        timeout=args.timeout,
        execute=args.execute,
        adaptive=args.adaptive,
        protocol=args.protocol,
    )


if __name__ == "__main__":
    main()
