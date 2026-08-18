"""Run and merge one bounded Codex + frozen Pi0.5 Issue 269 case."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.run import run_workflow

from .artifacts import (
    append_jsonl,
    finalize_case_recording,
    install_case_manifest,
    read_jsonl,
    refuse_existing_case,
    sanitized_error,
    write_condition_summary,
)
from .build_dataset import verify_dataset
from .spec import (
    AGENT_MODEL,
    AGENT_REASONING_EFFORT,
    AGENT_TOOL_GRANT,
    CASE_ORDER,
    ENVIRONMENT_VERSION,
    MAX_EPISODE_STEPS,
)

_DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "issue269" / "libero_codex_pi05_only.yaml"


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def validate_agent_config(raw: dict[str, Any]) -> None:
    runtime = raw.get("runtimes", {}).get("solver", {})
    options = runtime.get("options", {})
    session = options.get("session", {})
    role = raw.get("workflow", {}).get("roles", [{}])[0]
    environment = raw.get("environment", {}).get("options", {})
    backend = environment.get("backend", {})
    backend_options = backend.get("options", {})
    checks = {
        "runtime type": (runtime.get("type"), "external"),
        "agent": (options.get("agent"), "codex_via_pi"),
        "model": (options.get("model"), AGENT_MODEL),
        "role tools": (tuple(role.get("tools", ())), AGENT_TOOL_GRANT),
        "runtime tools": (tuple(options.get("tools", ())), AGENT_TOOL_GRANT),
        "reasoning effort": (session.get("thinking"), AGENT_REASONING_EFFORT),
        "backend": (backend.get("type"), "libero"),
        "backend environment": (
            backend_options.get("environment_version"),
            ENVIRONMENT_VERSION,
        ),
        "backend step cap": (backend_options.get("max_episode_steps"), MAX_EPISODE_STEPS),
        "environment step cap": (environment.get("max_episode_steps"), MAX_EPISODE_STEPS),
    }
    mismatches = {name: values for name, values in checks.items() if values[0] != values[1]}
    if mismatches:
        raise RuntimeError(f"Issue 269 Agent config violates the fixed contract: {mismatches}")
    forbidden = {
        "finish",
        "segment",
        "detect_objects",
        "view_env_state",
        "view_camera_meta",
        "set_gripper",
        "retreat",
        "move_to",
        "rotate_wrist",
        "bash",
        "shell",
        "python",
        "read",
        "write",
        "edit",
        "grep",
        "find",
        "ls",
        "filesystem",
    }
    granted = set(role.get("tools", ())) | set(options.get("tools", ()))
    if granted & forbidden:
        raise RuntimeError(
            f"Issue 269 Agent config grants forbidden tools: {sorted(granted & forbidden)}"
        )
    if session.get("tool_mode") not in (None, "no_builtin"):
        raise RuntimeError("Issue 269 Codex session must leave tool_mode unset or no_builtin")
    if session.get("mcp_servers"):
        raise RuntimeError("Issue 269 config must let AlphaApollo own the MCP bridge")


def _enrich_case_rows(rows: list[dict[str, Any]], case_id: str) -> None:
    for row in rows:
        task_id = row.get("task_id")
        if not (
            task_id == case_id or (isinstance(task_id, str) and task_id.startswith(f"{case_id}:"))
        ):
            continue
        metadata = row.setdefault("metadata", {})
        metadata.update(
            {
                "condition": "codex_pi05_only",
                "agent": "codex_via_pi",
                "agent_model": AGENT_MODEL,
                "reasoning_effort": AGENT_REASONING_EFFORT,
                "tool_grant": list(AGENT_TOOL_GRANT),
            }
        )


def _enrich_workflow_rows(rows: list[dict[str, Any]], case_id: str) -> None:
    for row in rows:
        if row.get("input_id") != case_id:
            continue
        output = row.get("output")
        if isinstance(output, dict):
            metadata = output.setdefault("metadata", {})
            metadata.update(
                {
                    "condition": "codex_pi05_only",
                    "agent": "codex_via_pi",
                    "agent_model": AGENT_MODEL,
                    "reasoning_effort": AGENT_REASONING_EFFORT,
                    "tool_grant": list(AGENT_TOOL_GRANT),
                }
            )


def run_case(*, case_id: str, config_path: Path = _DEFAULT_CONFIG) -> dict[str, Any]:
    if case_id not in CASE_ORDER:
        raise ValueError(f"case must be one of {list(CASE_ORDER)}")
    dataset_root = Path(_required_env("ISSUE269_DATASET_ROOT")).resolve()
    condition_root = Path(_required_env("ISSUE269_CONDITION_ROOT")).resolve()
    _required_env("ISSUE269_VLA_ENDPOINT")
    verify_dataset(dataset_root)
    refuse_existing_case(condition_root, case_id)
    install_case_manifest(dataset_root, condition_root)
    condition_root.mkdir(parents=True, exist_ok=True)
    previous_case = os.environ.get("ISSUE269_CASE_ID")
    previous_output = os.environ.get("ISSUE269_WORKFLOW_OUTPUT")
    os.environ["ISSUE269_CASE_ID"] = case_id
    error: BaseException | None = None
    try:
        with tempfile.TemporaryDirectory(prefix=f"issue269-codex-{case_id}-") as temp:
            os.environ["ISSUE269_WORKFLOW_OUTPUT"] = temp
            raw = compose_config_mapping(config_path.resolve())
            validate_agent_config(raw)
            config = parse_run_config(raw, base_dir=config_path.resolve().parent)
            try:
                run_workflow(config)
            except Exception as exc:  # retain runtime failures as experiment data
                error = exc
            finalize_case_recording(condition_root, case_id, normalize_workflow_task_id=True)
            workflow_rows = read_jsonl(Path(temp) / "workflow_results.jsonl")
            trajectory_rows = read_jsonl(Path(temp) / "trajectories.jsonl")
            _enrich_workflow_rows(workflow_rows, case_id)
            _enrich_case_rows(trajectory_rows, case_id)
            if error is not None and not trajectory_rows:
                message = sanitized_error(
                    error,
                    secrets=(str(dataset_root), str(condition_root)),
                )
                trajectory_rows = [
                    {
                        "agent_trajectory_schema_version": 1,
                        "task_id": case_id,
                        "final_text": "",
                        "termination_reason": "runtime_failure",
                        "output_truncated": False,
                        "metadata": {
                            "condition": "codex_pi05_only",
                            "agent": "codex_via_pi",
                            "agent_model": AGENT_MODEL,
                            "reasoning_effort": AGENT_REASONING_EFFORT,
                            "tool_grant": list(AGENT_TOOL_GRANT),
                            "runtime_error": message,
                        },
                        "turns": [],
                    }
                ]
                workflow_rows = [
                    {
                        "workflow_result_schema_version": 1,
                        "input_id": case_id,
                        "workflow_name": "issue269_libero_codex_pi05_only",
                        "status": "incomplete",
                        "selected_step_id": None,
                        "selected_branch_index": None,
                        "trajectory_refs": [case_id],
                        "output": None,
                        "steps": [],
                    }
                ]
            append_jsonl(condition_root / "workflow_results.jsonl", workflow_rows)
            append_jsonl(condition_root / "trajectories.jsonl", trajectory_rows)
    finally:
        if previous_case is None:
            os.environ.pop("ISSUE269_CASE_ID", None)
        else:
            os.environ["ISSUE269_CASE_ID"] = previous_case
        if previous_output is None:
            os.environ.pop("ISSUE269_WORKFLOW_OUTPUT", None)
        else:
            os.environ["ISSUE269_WORKFLOW_OUTPUT"] = previous_output
    summary = write_condition_summary(condition_root, condition="codex_pi05_only")
    if error is not None:
        raise error
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=os.environ.get("ISSUE269_CASE_ID"), choices=CASE_ORDER)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.case is None:
        parser.error("--case or ISSUE269_CASE_ID is required")
    result = run_case(case_id=args.case, config_path=args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
