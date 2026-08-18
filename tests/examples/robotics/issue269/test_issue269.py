"""Contract tests for the Issue 269 bundle, configs, and launchers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.workflows import resources as workflow_resources
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from examples.robotics.issue269 import build_dataset as builder
from examples.robotics.issue269 import run_all, run_direct
from examples.robotics.issue269.artifacts import finalize_case_recording
from examples.robotics.issue269.run_agent_case import _enrich_case_rows, validate_agent_config
from examples.robotics.issue269.run_direct import _standard_records, load_direct_config
from examples.robotics.issue269.spec import (
    AGENT_MODEL,
    AGENT_REASONING_EFFORT,
    CASE_ORDER,
    CASES,
    ENVIRONMENT_VERSION,
)


class _Task:
    name = "task"
    language = "instruction"
    problem_folder = "suite"
    bddl_file = "task.bddl"
    init_states_file = "task.pruned_init"


class _Suite:
    def __init__(self, state: np.ndarray) -> None:
        self.state = state

    def get_task(self, index: int) -> _Task:
        return _Task()

    def get_task_init_states(self, index: int) -> list[np.ndarray]:
        return [self.state]


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _build_test_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "source"
    bddl = b"bddl\n"
    init = b"init\n"
    (source / "bddl/suite").mkdir(parents=True)
    (source / "init/suite").mkdir(parents=True)
    (source / "bddl/suite/task.bddl").write_bytes(bddl)
    (source / "init/suite/task.pruned_init").write_bytes(init)
    state = np.arange(3, dtype=np.float64)
    case = SimpleNamespace(
        case_id="C1",
        suite="suite",
        task_index=0,
        initial_state_index=0,
        task_name="task",
        instruction="instruction",
        bddl_sha256=_sha(bddl),
        init_states_sha256=_sha(init),
        selected_state_sha256=_sha(state.tobytes()),
        max_episode_steps=300,
    )
    monkeypatch.setattr(builder, "CASES", (case,))
    monkeypatch.setattr(builder, "CASE_ORDER", ("C1",))
    monkeypatch.setattr(
        builder,
        "_package_resources",
        lambda: (lambda suite: lambda: _Suite(state), None, source / "bddl", source / "init"),
    )
    output = tmp_path / "bundle"
    builder.build_dataset(output)
    return output


def test_dataset_builder_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _build_test_bundle(tmp_path / "first", monkeypatch)
    first_files = {
        path.relative_to(first): path.read_bytes() for path in first.rglob("*") if path.is_file()
    }

    second = _build_test_bundle(tmp_path / "second", monkeypatch)
    second_files = {
        path.relative_to(second): path.read_bytes() for path in second.rglob("*") if path.is_file()
    }

    assert first_files == second_files
    manifest = builder.verify_dataset(second)
    assert manifest["case_order"] == ["C1"]


def test_dataset_verifier_rejects_an_edited_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _build_test_bundle(tmp_path, monkeypatch)
    (output / "public.jsonl").write_text("edited\n")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        builder.verify_dataset(output)


def test_dataset_verifier_rejects_a_checksum_consistent_wrong_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _build_test_bundle(tmp_path, monkeypatch)
    private_path = output / "robot_task_payloads.jsonl"
    row = json.loads(private_path.read_text())
    row["env_payload"]["task_index"] = 99
    private_path.write_text(json.dumps(row, sort_keys=True) + "\n")
    builder._write_checksums(output)

    with pytest.raises(RuntimeError, match="prepared contract mismatch"):
        builder.verify_dataset(output)


def test_agent_config_uses_bounded_codex_via_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    condition = tmp_path / "condition"
    monkeypatch.setenv("ISSUE269_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("ISSUE269_CONDITION_ROOT", str(condition))
    monkeypatch.setenv("ISSUE269_WORKFLOW_OUTPUT", str(condition / "workflow"))
    monkeypatch.setenv("ISSUE269_CASE_ID", "C1")
    monkeypatch.setenv("ISSUE269_VLA_ENDPOINT", "http://127.0.0.1:8002/mcp")
    path = Path("examples/robotics/configs/issue269/libero_codex_pi05_only.yaml")
    raw = compose_config_mapping(path.resolve())
    validate_agent_config(raw)
    config = parse_run_config(raw, base_dir=path.resolve().parent)
    workflow_resources._validate_composition_config(config)

    options = config.runtimes["solver"].options
    assert config.runtimes["solver"].type == "external"
    assert options["agent"] == "codex_via_pi"
    assert options["model"] == AGENT_MODEL
    assert options["session"]["thinking"] == AGENT_REASONING_EFFORT
    assert tuple(options["tools"]) == ("vla_act",)
    assert config.environment.options["backend"]["type"] == "libero"
    assert config.environment.options["backend"]["options"]["environment_version"] == (
        ENVIRONMENT_VERSION
    )

    session = workflow_resources._external_session_options(
        config.runtimes["solver"],
        ("vla_act",),
        where="runtimes.solver",
        environment_backed=True,
    )
    assert session["tool_mode"] == "no_builtin"
    assert "alphaapollo" in session["mcp_servers"]


def test_agent_config_rejects_extra_tool() -> None:
    raw = {
        "workflow": {"roles": [{"tools": ["vla_act", "finish"]}]},
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {
                    "agent": "codex_via_pi",
                    "model": "gpt-5.5",
                    "tools": ["vla_act", "finish"],
                    "session": {"thinking": "low"},
                },
            }
        },
        "environment": {
            "options": {
                "backend": {
                    "type": "libero",
                    "options": {
                        "environment_version": ENVIRONMENT_VERSION,
                        "max_episode_steps": 520,
                    },
                },
                "max_episode_steps": 520,
            }
        },
    }
    with pytest.raises(RuntimeError, match="fixed contract|forbidden"):
        validate_agent_config(raw)


def test_direct_config_is_fixed_and_has_no_agent_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ISSUE269_DATASET_ROOT", str(tmp_path / "dataset"))
    monkeypatch.setenv("ISSUE269_CONDITION_ROOT", str(tmp_path / "direct"))
    monkeypatch.setenv("ISSUE269_VLA_ENDPOINT", "http://127.0.0.1:8002/mcp")
    path = Path("examples/robotics/configs/issue269/libero_direct_pi05.yaml")
    config = load_direct_config(path)

    assert config["condition"] == "direct"
    assert config["case_order"] == list(CASE_ORDER)
    assert config["vla"]["chunk_size"] == 5
    assert config["environment"]["backend"] == "libero"
    assert config["environment"]["settle_steps"] == 0
    assert "AgentRuntime" not in path.read_text(encoding="utf-8")


def test_direct_runner_repeats_the_original_instruction_until_backend_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset"
    condition = tmp_path / "direct"
    monkeypatch.setenv("ISSUE269_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("ISSUE269_CONDITION_ROOT", str(condition))
    monkeypatch.setenv("ISSUE269_VLA_ENDPOINT", "http://127.0.0.1:8002/mcp")
    monkeypatch.setattr(run_direct, "verify_dataset", lambda root: {})
    monkeypatch.setattr(run_direct, "install_case_manifest", lambda dataset_root, root: None)
    monkeypatch.setattr(run_direct, "validate_case_payload", lambda payload, case_id: None)
    monkeypatch.setattr(
        run_direct,
        "_payload",
        lambda root, case_id: {
            "benchmark": "liberopro",
            "environment_version": ENVIRONMENT_VERSION,
        },
    )
    monkeypatch.setattr(run_direct, "finalize_case_recording", lambda root, case_id: None)
    monkeypatch.setattr(
        run_direct,
        "write_condition_summary",
        lambda root, condition: {"condition": condition},
    )

    observation = RobotObservation(state={}, backend_metadata={})

    class _Backend:
        def __init__(self, **kwargs: object) -> None:
            self.terminated = False
            self.truncated = False
            self.steps_used = 0
            self.termination_reason = None
            self.success = None

        def reset(self, task: object) -> RobotResetResult:
            return RobotResetResult(observation=observation)

        def execute(self, action: RobotAction) -> RobotTransition:
            self.steps_used += 1
            self.terminated = self.steps_used == 5
            self.success = True if self.terminated else None
            self.termination_reason = "task_success" if self.terminated else None
            return RobotTransition(
                observation=observation,
                steps_used=1,
                terminated=self.terminated,
                truncated=False,
                success=self.success,
                termination_reason=self.termination_reason,
            )

        def close(self) -> None:
            return None

    class _Client:
        def __init__(self, endpoint: str, *, default_timeout_s: float) -> None:
            self.endpoint = endpoint

        def close(self) -> None:
            return None

    requests = []

    class _Provider:
        def __init__(self, client: object, *, provider: str, model: str) -> None:
            return None

        def predict(self, request: object) -> VLAResult:
            requests.append(request)
            actions = tuple(
                RobotAction(kind="continuous", arguments={"values": [0.0] * 7}) for _ in range(5)
            )
            return VLAResult(actions=actions, provider="pi05-vla", model="model")

    monkeypatch.setattr(run_direct, "LiberoBackend", _Backend)
    monkeypatch.setattr(run_direct, "StreamableHTTPMCPClient", _Client)
    monkeypatch.setattr(run_direct, "MCPVLAProvider", _Provider)

    result = run_direct.run_case(case_id="C1")

    assert result["success"] is True
    assert result["steps"] == 5
    assert len(requests) == 1
    assert requests[0].instruction == "Put the cream cheese on the bowl"
    assert requests[0].max_actions == 5
    row = json.loads((condition / "vla_calls.jsonl").read_text())
    assert row["instruction"] == "Put the cream cheese on the bowl"


def test_direct_standard_records_declare_no_agent_runtime() -> None:
    workflow, trajectory = _standard_records(
        case_id="C1", success=False, termination_reason="time_limit", steps=300
    )
    assert trajectory["turns"] == []
    assert trajectory["metadata"]["agent_runtime_instantiated"] is False
    assert trajectory["metadata"]["tool_grant"] == []
    assert workflow["input_id"] == "C1"


def test_run_all_preserves_order_and_retains_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_runner(case_id: str) -> dict[str, object]:
        calls.append(case_id)
        if case_id == "C2":
            raise RuntimeError("expected failure")
        return {"case_id": case_id}

    monkeypatch.setitem(run_all._RUNNERS, "direct", fake_runner)
    results, failed = run_all.run_cases("direct")

    assert calls == list(CASE_ORDER)
    assert [row["case_id"] for row in results] == list(CASE_ORDER)
    assert results[1]["status"] == "runtime_failure"
    assert failed is True


def test_run_all_rejects_out_of_order_subset() -> None:
    with pytest.raises(ValueError, match="declared order"):
        run_all.run_cases("direct", case_ids=("C2", "C1"))


def test_launchers_share_prelude_and_select_matched_conditions() -> None:
    common = Path("examples/robotics/_issue269_common.sh").read_text()
    direct = Path("examples/robotics/run_issue269_direct.sh").read_text()
    codex = Path("examples/robotics/run_issue269_codex_pi05_only.sh").read_text()

    assert "--verify-only" in common
    assert "--condition direct" in direct
    assert "--condition codex_pi05_only" in codex
    assert "command -v pi" in codex


def test_issue269_uses_official_liberopro_suite_horizons() -> None:
    assert {case.case_id: case.max_episode_steps for case in CASES} == {
        "C1": 300,
        "C2": 300,
        "C3": 300,
        "C4": 520,
    }


def test_finalize_agent_recording_normalizes_workflow_qualified_task_id(
    tmp_path: Path,
) -> None:
    episode_dir = tmp_path / "artifacts" / "C1" / "episode-000"
    episode_dir.mkdir(parents=True)
    workflow_task_id = "C1:branch-0:solve:iteration-1"
    (episode_dir / "episode.json").write_text(json.dumps({"task_id": workflow_task_id}) + "\n")
    (episode_dir / "trace.jsonl").write_text('{"step": 0}\n')
    (episode_dir / "episode.mp4").write_bytes(b"mp4")

    finalize_case_recording(tmp_path, "C1", normalize_workflow_task_id=True)

    episode = json.loads((tmp_path / "artifacts" / "C1" / "episode.json").read_text())
    assert episode["task_id"] == "C1"
    assert episode["workflow_task_id"] == workflow_task_id


def test_agent_trajectory_enrichment_accepts_workflow_qualified_task_id() -> None:
    rows = [
        {"task_id": "C1:branch-0:solve:iteration-1", "metadata": {}},
        {"task_id": "C2:branch-0:solve:iteration-1", "metadata": {}},
    ]

    _enrich_case_rows(rows, "C1")

    assert rows[0]["metadata"] == {
        "condition": "codex_pi05_only",
        "agent": "codex_via_pi",
        "agent_model": "gpt-5.5",
        "reasoning_effort": "low",
        "tool_grant": ["vla_act"],
    }
    assert rows[1]["metadata"] == {}
