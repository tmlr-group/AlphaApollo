from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backends
import alphaapollo.workflows._robotics.deployment as robot_deployment
from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.common.generation import GenerationResponse, ToolCall
from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY
from alphaapollo.data_preprocess import OutputFormat
from alphaapollo.data_preprocess.core import BuildRequest, prepare_dataset
from alphaapollo.data_preprocess.robotics._prepare_libero.provenance import (
    PINNED_LIBERO_REVISION,
)
from alphaapollo.data_preprocess.robotics._prepare_libero.rows import (
    canonical_normalizer,
)
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import main as run_cli

RUN_CONFIGS = Path("examples/robotics/configs/runs")


def _prepare_offline_libero_split(tmp_path: Path) -> Path:
    rows = [
        {
            "source_record_id": f"libero_spatial:0:0:task_0:{state_index}",
            "suite": "libero_spatial",
            "task_order_index": 0,
            "task_index": 0,
            "task_name": "task_0",
            "language": "pick up the red block",
            "problem_folder": "libero_spatial",
            "bddl_file": "task_0.bddl",
            "init_states_file": "task_0.init",
            "initial_state_index": state_index,
        }
        for state_index in range(50)
    ]
    prepared = prepare_dataset(
        BuildRequest(
            dataset_name="libero_spatial",
            dataset_version="v1",
            data_source="libero://offline-cli-test/libero_spatial/0",
            revision=PINNED_LIBERO_REVISION,
            splits=("test",),
            output_root=tmp_path / "prepared",
            output_format=OutputFormat.JSONL,
        ),
        canonical_normalizer(
            suite="libero_spatial",
            environment_version="libero-offline-test-v1",
            source_revision=PINNED_LIBERO_REVISION,
            dataset_license="test-only",
            original_content_owner="test-only",
            original_content_license="test-only",
        ),
        builder_name="offline-cli-test",
        builder_version="1",
        build_options={"suite": "libero_spatial", "task_order_index": 0},
        source_rows={"test": rows},
    )
    return prepared.root


@pytest.fixture
def robotics_run_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _prepare_offline_libero_split(tmp_path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name, value in {
        "ALPHAAPOLLO_LIBERO_DATASET": str(dataset),
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "ALPHAAPOLLO_OPENPI_CHECKPOINT": str(checkpoint),
        "ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY": "openpi-assets/pi05_libero",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": str(tmp_path / "run"),
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:8001/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "served-model",
    }.items():
        monkeypatch.setenv(name, value)


def _install_offline_robotics_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[Any], list[Any], list[FakeBackend], list[Any]]:
    policies: list[Any] = []
    adapters: list[Any] = []
    backends: list[FakeBackend] = []
    generation_backends: list[Any] = []

    class _OfflineManagedProcess:
        code_identity = {
            "launcher_content_sha256": "a" * 64,
            "server_content_sha256": "b" * 64,
        }

        def raise_if_exited(self) -> None:
            return None

        def close(self) -> None:
            return None

    managed_process = _OfflineManagedProcess()

    class _OfflinePolicy:
        def __init__(
            self,
            *,
            host: str,
            port: int,
            api_key: str | None,
            expected: Mapping[str, Any],
            startup_timeout_s: float,
            infer_timeout_s: float,
            accepted_source_revisions: tuple[str, ...],
            startup_probe: object | None = None,
        ) -> None:
            del host, port, api_key, startup_timeout_s, infer_timeout_s
            assert callable(startup_probe)
            startup_probe()
            assert expected["openpi_source_revision"] in accepted_source_revisions
            observed = dict(expected)
            observed["checkpoint_identity_verified"] = False
            self.provenance = {
                "server_reported": {"alphaapollo": observed},
                "client": "offline-cli-test.OpenPIClientPolicy",
            }
            self.close_calls = 0
            policies.append(self)

        def close(self) -> None:
            self.close_calls += 1

    class _OfflineAdapter:
        def __init__(self, *, policy: object, load_artifact: object) -> None:
            del policy, load_artifact
            self.inference_calls = 0
            adapters.append(self)

        def infer(self, *, observation: object, prompt: str) -> VLAResult:
            del observation, prompt
            self.inference_calls += 1
            action = RobotAction(
                kind="continuous",
                arguments={"values": [0.0] * 7},
                provenance={"provider": "offline-openpi"},
            )
            return VLAResult(
                actions=(action,) * 10,
                provider="openpi",
                model="pi05_libero",
                metadata={"fixture": "offline-cli-test"},
            )

    class _ToolCallingBackend:
        def __init__(self) -> None:
            self.generate_calls = 0
            self.close_calls = 0
            generation_backends.append(self)

        def generate_batch(
            self,
            requests: Sequence[Any],
        ) -> Sequence[GenerationResponse]:
            self.generate_calls += len(requests)
            return tuple(
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(
                        ToolCall(
                            id=f"vla-{self.generate_calls}-{index}",
                            name="vla_act",
                            arguments=json.dumps(
                                {
                                    "instruction": "pick up the red block",
                                    "max_actions": 25,
                                }
                            ),
                        ),
                    ),
                    usage={"prompt_tokens": 1, "completion_tokens": 1},
                )
                for index, request in enumerate(requests)
            )

        def close(self) -> None:
            self.close_calls += 1

    def build_backend(*_args: object, **_kwargs: object) -> FakeBackend:
        initial = RobotObservation(state={"step": 0})
        transitions = tuple(
            RobotTransition(
                observation=RobotObservation(state={"step": step}),
                steps_used=step,
                terminated=step == 15,
                truncated=False,
                success=True if step == 15 else None,
                termination_reason="task_success" if step == 15 else None,
            )
            for step in range(1, 16)
        )
        backend = FakeBackend(
            initial_observation=initial,
            transitions=transitions,
        )
        backends.append(backend)
        return backend

    monkeypatch.setattr(
        robot_deployment,
        "_start_managed_openpi",
        lambda _spec: managed_process,
    )
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", _OfflinePolicy)
    monkeypatch.setattr(vla_module, "LiberoOpenPIAdapter", _OfflineAdapter)
    monkeypatch.setattr(robot_backends, "_libero_robot_backend", build_backend)
    monkeypatch.setattr(
        runtime_resources,
        "_build_backend",
        lambda *_args, **_kwargs: _ToolCallingBackend(),
    )
    return policies, adapters, backends, generation_backends


@pytest.mark.parametrize(
    ("filename", "driver_type", "runtime_names"),
    [
        ("libero_openpi_pi05_direct.yaml", "direct", ()),
        ("libero_openpi_pi05_agentic.yaml", "agent", ("robot_agent",)),
    ],
)
def test_real_diagnostic_run_configs_compose_and_pass_static_preflight(
    robotics_run_environment: None,
    filename: str,
    driver_type: str,
    runtime_names: tuple[str, ...],
) -> None:
    path = RUN_CONFIGS / filename
    config = parse_run_config(
        compose_config_mapping(path),
        base_dir=path.parent.resolve(),
    )

    validate_composition_config(config)

    assert config.driver is not None and config.driver.type == driver_type
    assert tuple(config.runtimes) == runtime_names
    assert config.execution.scope == "diagnostic"
    assert config.execution.concurrency == 1
    assert config.execution.resume is False
    assert config.execution.coverage is not None
    assert config.execution.coverage.suites == ("libero_spatial",)
    assert config.execution.coverage.rollouts == (0,)
    assert config.evaluation_profile is not None
    assert config.evaluation_profile.prediction_horizon == (
        LIBERO_OPENPI_ADAPTER_IDENTITY.native_action_chunk_size
    )
    assert config.evaluation_profile.replan_steps == 5

    if driver_type == "agent":
        runtime = config.runtimes["robot_agent"]
        assert runtime.options["tools"] == ("vla_act", "finish")
        assert runtime.options["sampling"]["provider_options"] == {}
        # One vla_act may perform several OpenPI re-predictions. Keep the
        # call-level timeout unset and rely on the finite per-inference timeout.
        assert "tool_timeout_s" not in config.driver.options


def test_agentic_leaf_prompt_is_benchmark_neutral_and_never_waits_for_success() -> None:
    """The shipped Agent + VLA prompt must hold three properties.

    It must not name the benchmark, it must describe the environment
    generically, and it must not tell the agent to wait for
    ``environment_success`` to become true: that field is ``null`` on every
    turn the agent is ever shown, because a successful episode ends before a
    further turn is built.
    """

    path = RUN_CONFIGS / "libero_openpi_pi05_agentic.yaml"
    prompt = yaml.safe_load(path.read_text())["driver"]["options"]["system_prompt"]

    assert "LIBERO" not in prompt.upper()
    assert "current manipulation environment" in prompt
    assert re.search(r"environment_success (is|becomes|==) true", prompt) is None


def test_issue_374_pi_config_composes_as_one_configured_default_episode(
    robotics_run_environment: None,
) -> None:
    path = RUN_CONFIGS / "libero_openpi_pi05_pi_configured_default.yaml"
    config = parse_run_config(
        compose_config_mapping(path),
        base_dir=path.parent.resolve(),
    )

    validate_composition_config(config)

    assert config.driver is not None and config.driver.type == "agent"
    assert config.execution.scope == "diagnostic"
    assert config.execution.concurrency == 1
    assert config.execution.coverage is not None
    assert len(config.execution.coverage.tasks) == 1
    assert config.execution.coverage.rollouts == (0,)
    runtime = config.runtimes["robot_agent"]
    assert runtime.type == "external"
    assert runtime.options["agent"] == "pi"
    assert runtime.options["model"] == "pi-configured-default"
    assert runtime.options["tools"] == ("vla_act", "finish")
    assert runtime.options["session"] == {
        "configured_default": True,
        "image_history_messages": 2,
        "timeout_s": 900,
    }
    for excluded in ("sampling", "max_turns", "image_history_messages"):
        assert excluded not in runtime.options


@pytest.mark.parametrize(
    ("filename", "agentic"),
    [
        ("libero_openpi_pi05_direct.yaml", False),
        ("libero_openpi_pi05_agentic.yaml", True),
    ],
)
def test_real_diagnostic_run_configs_complete_canonical_cli_offline_slice(
    robotics_run_environment: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    agentic: bool,
) -> None:
    policies, adapters, backends, generation_backends = _install_offline_robotics_resources(
        monkeypatch
    )
    config_path = RUN_CONFIGS / filename
    dataset = tmp_path / "prepared/libero_spatial/v1"

    exit_code = run_cli(
        [
            "--config",
            str(config_path),
            "--set",
            f"dataset.path={dataset / 'public/test.jsonl'}",
            "--set",
            f"dataset.task_payload_path={dataset / 'private/test.jsonl'}",
            "--set",
            "dataset.format=jsonl",
            "--set",
            'execution.coverage.tasks=["libero_spatial:0:task_0"]',
            "--quiet",
        ]
    )

    assert exit_code == 0
    assert len(policies) == len(adapters) == len(backends) == 1
    assert policies[0].close_calls == 1
    assert adapters[0].inference_calls == 1
    assert len(backends[0].actions) == 15
    assert (tmp_path / "run" / "run_manifest.json").is_file()
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))
    result_paths = list((tmp_path / "run" / "episodes").glob("*/result.json"))
    evidence_paths = list((tmp_path / "run" / "episodes").glob("*/episode.json"))
    assert len(result_paths) == len(evidence_paths) == 1
    result = json.loads(result_paths[0].read_text(encoding="utf-8"))
    evidence = json.loads(evidence_paths[0].read_text(encoding="utf-8"))
    assert Path(result["trajectory_location"]).resolve() == evidence_paths[0].resolve()
    assert len(result["evaluation"]["evidence_digest"]) == 64
    assert evidence["actions"]
    assert evidence["driver_attempts"]
    assert report["type"] == "robotics_evaluation"
    assert report["status"] == "DIAGNOSTIC_COMPLETE"
    assert report["suites"]["libero_spatial"]["expected_episodes"] == 1
    assert report["suites"]["libero_spatial"]["successes"] == 1
    if agentic:
        assert manifest["method"]["generation_backend"] == {
            "type": "openai_compatible",
            "model": "served-model",
            "identity_verified": False,
            "config": {
                "max_retries": 0,
                "timeout": 300,
                "return_token_ids": False,
            },
        }
        assert "service_sha256" not in json.dumps(manifest["method"], sort_keys=True)
        assert len(generation_backends) == 1
        assert generation_backends[0].generate_calls == 1
        assert generation_backends[0].close_calls == 1
    else:
        assert generation_backends == []


@pytest.mark.parametrize(
    "existing_artifact",
    [
        "run_manifest.json",
        "episodes/stale/result.json",
        "report.json",
        "report.md",
    ],
)
def test_real_run_refuses_existing_artifacts_before_acquiring_resources(
    robotics_run_environment: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_artifact: str,
) -> None:
    artifact = tmp_path / "run" / existing_artifact
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("stale evidence", encoding="utf-8")
    acquisitions: list[str] = []
    monkeypatch.setattr(
        robot_deployment,
        "_start_managed_openpi",
        lambda _spec: acquisitions.append("managed process"),
    )

    exit_code = run_cli(
        [
            "--config",
            str(RUN_CONFIGS / "libero_openpi_pi05_direct.yaml"),
            "--quiet",
        ]
    )

    assert exit_code == 2
    assert acquisitions == []
    assert artifact.read_text(encoding="utf-8") == "stale evidence"


def test_agentic_cli_slice_carries_one_episode_outcome_into_the_next(
    robotics_run_environment: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory through the real evaluation route, end to end.

    Two rollouts of one task under the shipped agentic recipe: the first
    episode's terminal outcome must reach the second episode's model call.
    Only the leaf resources (policy, backend, generation) are offline; the
    runner, evaluator, controller, agentic method, and memory session are the
    production ones.
    """

    _install_offline_robotics_resources(monkeypatch)
    dataset = tmp_path / "prepared/libero_spatial/v1"
    # `memory` is null in the composition root, so `--set` cannot descend into
    # it; a recipe declares the block the way a deployment would.
    recipe = RUN_CONFIGS / "libero_openpi_pi05_agentic_memory.yaml"
    recipe.write_text(
        "defaults:\n"
        "  - libero_openpi_pi05_agentic\n"
        "  - _self_\n"
        "\n"
        "memory:\n"
        "  adapter: robotics\n"
        "  profile: full\n"
        "  top_k: 3\n",
        encoding="utf-8",
    )

    try:
        exit_code = run_cli(
            [
                "--config",
                str(recipe),
                "--set",
                f"dataset.path={dataset / 'public/test.jsonl'}",
                "--set",
                f"dataset.task_payload_path={dataset / 'private/test.jsonl'}",
                "--set",
                "dataset.format=jsonl",
                "--set",
                'execution.coverage.tasks=["libero_spatial:0:task_0"]',
                "--set",
                "execution.coverage.rollouts=[0, 1]",
                "--quiet",
            ]
        )
    finally:
        recipe.unlink(missing_ok=True)

    assert exit_code == 0
    journal = tmp_path / "run" / "workflow-memory.jsonl"
    assert journal.is_file()
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    committed = [event["entry_id"] for event in events if event["kind"] == "write_committed"]
    retrievals = [event for event in events if event["kind"] == "memory_retrieve"]

    # One committed outcome per episode, and the second episode's retrieval
    # returns the first episode's entry — the recall that was impossible
    # before memory reached this route.
    assert len(committed) == 2
    assert retrievals, "the second episode recalled nothing"
    assert retrievals[0]["entry_ids"] == committed[:1]


@pytest.mark.parametrize("agent", ["codex", "pi"])
def test_external_robotics_recipes_use_shared_sessions(
    robotics_run_environment: None, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    monkeypatch.setenv("ALPHAAPOLLO_PI_PROVIDER", "openai-codex")
    path = RUN_CONFIGS / f"libero_openpi_pi05_{agent}_agentic.yaml"
    config = parse_run_config(compose_config_mapping(path), base_dir=path.parent.resolve())
    validate_composition_config(config)
    options = config.runtimes["robot_agent"].options
    if agent == "codex":
        assert options["agent"] == "codex_app_server"
        assert options["model"] == options["session"]["model"] == "served-model"
        assert options["tools"] == ("control_arm", "vla_act")
    else:
        assert options["agent"] == agent
        assert options["model"] == options["session"]["model"] == "served-model"
        assert options["tools"] == ("vla_act", "finish")
