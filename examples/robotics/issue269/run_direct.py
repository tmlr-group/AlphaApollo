"""Run one Direct frozen-Pi0.5 Issue 269 episode without an AgentRuntime."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics import RobotTask
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.tools.robotics import VLARequest
from alphaapollo.common.execution.tools.robotics.mcp import MCPVLAProvider, StreamableHTTPMCPClient
from alphaapollo.common.execution.workspace import ArtifactStore

from .artifacts import (
    append_jsonl,
    finalize_case_recording,
    install_case_manifest,
    refuse_existing_case,
    sanitized_error,
    write_condition_summary,
)
from .build_dataset import validate_case_payload, verify_dataset
from .spec import (
    CASE_ORDER,
    CASES_BY_ID,
    ENVIRONMENT_VERSION,
    EVALUATION_SEED,
    MAX_EPISODE_STEPS,
    PI05_CHECKPOINT_REVISION,
    PI05_CHUNK_SIZE,
    PI05_MODEL,
    PI05_RUNTIME,
    PI05_TOKENIZER_SHA256,
)

_DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "issue269" / "libero_direct_pi05.yaml"


def load_direct_config(path: Path) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:  # pragma: no cover - base dependency
        raise RuntimeError("OmegaConf is required to load the Direct config") from exc
    raw = OmegaConf.to_container(OmegaConf.load(path.resolve()), resolve=True)
    if not isinstance(raw, dict):
        raise RuntimeError("Issue 269 Direct config must be a mapping")
    vla = raw.get("vla") if isinstance(raw.get("vla"), dict) else {}
    environment = raw.get("environment") if isinstance(raw.get("environment"), dict) else {}
    checks = {
        "schema_version": (raw.get("schema_version"), 1),
        "condition": (raw.get("condition"), "direct"),
        "case_order": (tuple(raw.get("case_order", ())), CASE_ORDER),
        "VLA model": (vla.get("model"), PI05_MODEL),
        "checkpoint revision": (
            vla.get("checkpoint_revision"),
            PI05_CHECKPOINT_REVISION,
        ),
        "tokenizer SHA256": (vla.get("tokenizer_sha256"), PI05_TOKENIZER_SHA256),
        "runtime": (vla.get("runtime"), PI05_RUNTIME),
        "chunk size": (vla.get("chunk_size"), PI05_CHUNK_SIZE),
        "flow steps": (vla.get("flow_steps"), 5),
        "backend": (environment.get("backend"), "libero"),
        "camera height": (environment.get("camera_height"), 256),
        "camera width": (environment.get("camera_width"), 256),
        "environment version": (environment.get("environment_version"), ENVIRONMENT_VERSION),
        "image orientation": (environment.get("image_orientation"), "upright"),
        "settle steps": (environment.get("settle_steps"), 0),
        "step budget": (environment.get("max_episode_steps"), MAX_EPISODE_STEPS),
        "evaluation seed": (environment.get("evaluation_seed"), EVALUATION_SEED),
    }
    mismatches = {name: values for name, values in checks.items() if values[0] != values[1]}
    if mismatches:
        raise RuntimeError(f"Issue 269 Direct config violates the fixed contract: {mismatches}")
    return raw


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def _payload(dataset_root: Path, case_id: str) -> dict[str, Any]:
    for line in (dataset_root / "robot_task_payloads.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("task_id") == case_id:
            payload = row.get("env_payload")
            if not isinstance(payload, dict):
                raise RuntimeError(f"prepared payload for {case_id} must be an object")
            return payload
    raise RuntimeError(f"prepared payload is missing {case_id}")


def _standard_records(
    *, case_id: str, success: bool, termination_reason: str, steps: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = {
        "condition": "direct",
        "runtime_type": "direct_vla",
        "agent_runtime_instantiated": False,
        "tool_grant": [],
        "backend_owned_success": success,
        "environment_steps": steps,
        "pi05_model": PI05_MODEL,
        "pi05_checkpoint_revision": PI05_CHECKPOINT_REVISION,
    }
    trajectory = {
        "agent_trajectory_schema_version": 1,
        "task_id": case_id,
        "final_text": "",
        "termination_reason": termination_reason,
        "output_truncated": False,
        "metadata": metadata,
        "turns": [],
    }
    output = {
        "kind": "agent",
        "task_id": case_id,
        "trajectory_ref": case_id,
        "termination_reason": termination_reason,
        "final_text": "",
        "metadata": metadata,
    }
    workflow = {
        "workflow_result_schema_version": 1,
        "input_id": case_id,
        "workflow_name": "issue269_libero_direct_pi05",
        "status": "completed" if success else "incomplete",
        "selected_step_id": "direct",
        "selected_branch_index": 0,
        "trajectory_refs": [case_id],
        "output": output,
        "steps": [
            {
                "input_id": case_id,
                "step_id": "direct",
                "role": "direct_pi05",
                "iteration": 0,
                "branch_index": 0,
                "output": {
                    key: value
                    for key, value in output.items()
                    if key not in {"final_text", "metadata"}
                },
            }
        ],
    }
    return workflow, trajectory


def run_case(*, case_id: str, config_path: Path = _DEFAULT_CONFIG) -> dict[str, Any]:
    if case_id not in CASE_ORDER:
        raise ValueError(f"case must be one of {list(CASE_ORDER)}")
    config = load_direct_config(config_path)
    dataset_root = Path(str(config["dataset_root"])).resolve()
    condition_root = Path(str(config["condition_root"])).resolve()
    endpoint = str(config["vla"]["endpoint"]).strip()
    if not endpoint:
        raise RuntimeError("Issue 269 Direct VLA endpoint must be non-empty")
    verify_dataset(dataset_root)
    refuse_existing_case(condition_root, case_id)
    install_case_manifest(dataset_root, condition_root)
    payload = _payload(dataset_root, case_id)
    validate_case_payload(payload, case_id)
    instruction = CASES_BY_ID[case_id].instruction
    metadata = dict(payload)
    benchmark = metadata.pop("benchmark")
    environment_version = metadata.pop("environment_version")
    task = RobotTask(
        task_id=case_id,
        benchmark=benchmark,
        instruction=instruction,
        environment_version=environment_version,
        backend_metadata=metadata,
    )
    artifact_store = ArtifactStore(condition_root / "camera_artifacts")
    backend = LiberoBackend(
        artifact_store=artifact_store,
        camera_height=256,
        camera_width=256,
        max_episode_steps=CASES_BY_ID[case_id].max_episode_steps,
        environment_version=ENVIRONMENT_VERSION,
        image_orientation="upright",
        settle_steps=0,
        record_dir=condition_root / "artifacts" / case_id,
        record_fps=20,
    )
    client: StreamableHTTPMCPClient | None = None
    vla_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    success = False
    termination_reason = "runtime_failure"
    error: str | None = None
    try:
        reset = backend.reset(task)
        observation = reset.observation
        client = StreamableHTTPMCPClient(endpoint, default_timeout_s=1200)
        provider = MCPVLAProvider(client, provider="pi05-vla", model=PI05_MODEL)
        call_index = 0
        while not (backend.terminated or backend.truncated):
            before = backend.steps_used
            call_started = time.monotonic()
            result = provider.predict(
                VLARequest(
                    instruction=instruction,
                    observation=observation,
                    max_actions=PI05_CHUNK_SIZE,
                    timeout_s=1200,
                )
            )
            if len(result.actions) != PI05_CHUNK_SIZE:
                raise RuntimeError(
                    f"Pi0.5 returned {len(result.actions)} actions, expected {PI05_CHUNK_SIZE}"
                )
            executed: list[dict[str, Any]] = []
            terminal_flags = {"terminated": False, "truncated": False, "success": None}
            for action in result.actions:
                transition = backend.execute(action)
                observation = transition.observation
                executed.append(action.to_dict())
                terminal_flags = {
                    "terminated": transition.terminated,
                    "truncated": transition.truncated,
                    "success": transition.success,
                }
                if transition.done:
                    termination_reason = transition.termination_reason or "terminal"
                    success = transition.success is True
                    break
            vla_rows.append(
                {
                    "schema_version": 1,
                    "case_id": case_id,
                    "condition": "direct",
                    "instruction": instruction,
                    "call_index": call_index,
                    "chunk_index": call_index,
                    "requested_actions": PI05_CHUNK_SIZE,
                    "returned_actions": len(result.actions),
                    "executed_actions": len(executed),
                    "actions": executed,
                    "environment_step_start": before,
                    "environment_step_end": backend.steps_used,
                    "provider": result.provider,
                    "model": result.model,
                    "checkpoint_revision": PI05_CHECKPOINT_REVISION,
                    "tokenizer_sha256": PI05_TOKENIZER_SHA256,
                    "elapsed_s": time.monotonic() - call_started,
                    "terminal": terminal_flags,
                    "termination_reason": (
                        termination_reason if any(terminal_flags.values()) else None
                    ),
                    "provider_metadata": dict(result.metadata),
                }
            )
            call_index += 1
        if backend.termination_reason is not None:
            termination_reason = backend.termination_reason
            success = backend.success is True
    except Exception as exc:
        error = sanitized_error(exc, secrets=(endpoint, str(dataset_root), str(condition_root)))
        raise
    finally:
        if client is not None:
            client.close()
        backend.close()
        finalize_case_recording(condition_root, case_id)
        append_jsonl(condition_root / "vla_calls.jsonl", vla_rows)
        workflow, trajectory = _standard_records(
            case_id=case_id,
            success=success,
            termination_reason=termination_reason,
            steps=backend.steps_used,
        )
        if error is not None:
            trajectory["metadata"]["runtime_error"] = error
            workflow["output"]["metadata"]["runtime_error"] = error
        append_jsonl(condition_root / "workflow_results.jsonl", [workflow])
        append_jsonl(condition_root / "trajectories.jsonl", [trajectory])
        summary = write_condition_summary(condition_root, condition="direct")
    return {
        "case_id": case_id,
        "success": success,
        "termination_reason": termination_reason,
        "steps": backend.steps_used,
        "vla_calls": len(vla_rows),
        "elapsed_s": time.monotonic() - started,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASE_ORDER)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    args = parser.parse_args()
    result = run_case(case_id=args.case, config_path=args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
