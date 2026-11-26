"""Real Dojo CLI/Workflow/Pi/MCP, constructed numeric RPC and local fake SSE.

No SDK, model inference or physical qualification is involved. The real adapter
and policy tool consume public robot facts from the explicitly fake native peer.
"""

import copy
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.environment import RobotEnvironment
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.runtime.backends.harness import REVISION
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.tool_execution.workspace import ArtifactStore
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from alphaapollo.workflows.robotics import main as run_cli
from alphaapollo.workflows.setup.robotics import resources
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared
from tests.unit.common.execution.tools.test_robotics_act_typed_grippers import NumericRPC


@pytest.mark.parametrize(
    ("enabled", "public_time_budget"),
    [(None, False), (False, False), (True, False), (True, True)],
    ids=["absent", "false", "true", "true-with-public-budget"],
)
def test_standard_dojo_cli_pi_consumes_explicit_motion_policy_mode(
    tmp_path, monkeypatch, prepared, enabled, public_time_budget
):
    cli = os.environ.get("ALPHAAPOLLO_TEST_PI_CLI")
    if not cli:
        pytest.skip("exact Pi 1.5.0 supplied by allocated CPU runner")
    requests, factories, environments, interactions, bound = [], [], [], [], {}
    tool_args = {
        "arm": "left",
        "frame": "environment_origin",
        "control_point": "eef_link",
        "profile": "precise",
        "until": "max_steps",
        "max_steps": 1,
        "waypoints": [{"mode": "relative", "offset_m": [0.02, 0, 0]}],
        "gripper_commands": {
            "left": {"mode": "opening_fraction", "opening_fraction": 0.99867},
            "right": {"mode": "opening_fraction", "opening_fraction": 1.0},
        },
    }

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            index = len(requests)
            assert index <= 3
            if index <= 2:
                name, arguments = (
                    ("act", tool_args)
                    if index == 1
                    else ("finish", {"status": "stuck", "summary": "CPU wire fixture complete"})
                )
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"policy-{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                delta, finish = {"role": "assistant", "content": "CPU complete"}, "stop"
            data = b""
            for choice in [
                {"index": 0, "delta": delta, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": finish},
            ]:
                data += (
                    "data: "
                    + json.dumps(
                        {"id": f"policies-{index}", "model": "fixture", "choices": [choice]}
                    )
                    + "\n\n"
                ).encode()
            data += b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    operator = tmp_path / "operator"
    operator.mkdir(mode=0o700)
    audit = tmp_path / "pi-audit"
    audit.mkdir(mode=0o700)
    (operator / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "fixture": {
                        "baseUrl": f"http://127.0.0.1:{server.server_port}/v1",
                        "api": "openai-completions",
                        "apiKey": "CPU-NOT-A-CREDENTIAL",
                        "models": [
                            {
                                "id": "fixture",
                                "input": ["text", "image"],
                                "contextWindow": 1048576,
                                "maxTokens": 32,
                                "compat": {"maxTokensField": "max_tokens"},
                            }
                        ],
                    }
                }
            }
        )
    )
    (operator / "settings.json").write_text(
        json.dumps(
            {
                "compaction": {"enabled": False},
                "retry": {"enabled": False, "provider": {"maxRetries": 0}},
            }
        )
    )
    raw = copy.deepcopy(prepared.raw)
    raw["output"]["directory"] = str(tmp_path / "output")
    raw["execution"].update(resume=False, run_id="CPU-motion-policies")
    raw["environment"]["options"]["backend"]["options"]["enable_depth"] = enabled is True
    raw["execution"]["coverage"]["rollouts"] = [0]
    raw["evaluation_profile"]["episode_timeout_s"] = 40
    raw["driver"] = {
        "type": "agent",
        "options": {
            "runtime": "robot_agent",
            "system_prompt": "Use only the declared public act schema.",
            "max_vla_actions": 1,
        },
    }
    if public_time_budget:
        raw["driver"]["options"]["public_time_budget"] = True
    if enabled is not None:
        raw["driver"]["options"]["act_motion_policies"] = enabled
    raw["runtimes"] = {
        "robot_agent": {
            "type": "external",
            "options": {
                "agent": "pi",
                "model": "fixture",
                "tools": ["act", "finish"],
                "post_termination_grace_s": 2,
                "session": {
                    "cli": cli,
                    "audit_directory": str(audit),
                    "provider": "fixture",
                    "model": "fixture",
                    "timeout_s": 40,
                    "context_limit": None,
                    "sampling": {"temperature": 0, "top_p": 1, "seed": 7, "max_tokens": 32},
                    "env": {
                        "PATH": os.environ["PATH"],
                        "HOME": str(tmp_path),
                        "PI_CODING_AGENT_DIR": str(operator),
                        "PI_OFFLINE": "1",
                    },
                },
            },
        }
    }
    config = parse_robotics_run_config(raw)
    task = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="CPU")[
        0
    ].task

    class Peer(NumericRPC):
        def __init__(self):
            super().__init__()
            self.reset_count = 0

        def request(self, op, **arguments):
            if op == "metadata":
                return {
                    **super().request(op, **arguments),
                    "task": task.backend_metadata["native_task"],
                    "max_episode_steps": 1050,
                    "harness_revision": REVISION,
                    "episode_lifecycle": "task",
                    "capture_lifecycle": "soft_reset_reuse_v1",
                }
            if op == "reset":
                self.reset_count += 1
                self.reset_started = time.monotonic()
                assert arguments["seed"] == 0
                return {
                    "episode_id": "native",
                    "step_id": 0,
                    "instruction": task.instruction,
                    "metadata": {
                        "eval_seed": 0,
                        "layout_id": 0,
                        "layout_selection": "native_harness",
                        "rollout_index": 0,
                        "evaluation_case": {
                            "case_id": task.backend_metadata["case"]["case_id"],
                            "panel_sha256": task.backend_metadata["panel_sha256"],
                        },
                    },
                }
            result = super().request(op, **arguments)
            if op == "teacher_observation":
                result["instruction"] = task.instruction
                if enabled:
                    result.update(
                        camera_calibration={"fixed_camera": {}},
                        metric_depth_cameras=["fixed_camera"],
                    )
            return result

    def bind(config, *, services, root, owned, robodojo_worker=None):
        assert robodojo_worker is None, "the serial fixture has no parallel worker assignment"
        store = ArtifactStore(Path(config.environment.options["artifact_root"]))
        peer = Peer()
        backend = RoboDojoBackend(client=peer, artifact_store=store)
        owned.append(backend)
        bound.update(backend=backend, peer=peer)
        return resources._ResourceBinding(
            load_artifact=store.get,
            adapter=None,
            backend_factory=lambda: backend,
            adapter_identity={"type": "CPU-no-VLA"},
            deployment_identity={"type": "CPU-no-service"},
            backend_identity={"type": "CPU-fake-RPC"},
            checkpoint_identity_verified=False,
        )

    import alphaapollo.domains.robotics.tools as public_tools

    original_factory = public_tools.build_robotics_tool_executors
    original_env = RobotEnvironment.__init__
    original_interaction = EpisodeInteraction.__init__

    def factory(*a, **kw):
        out = original_factory(*a, **kw)
        factories.append(
            {
                "flag": kw.get("act_motion_policies"),
                "deadline": kw.get("act_episode_deadline_monotonic"),
                "type": type(out["act"]).__name__,
            }
        )
        return out

    def environment(self, *a, **kw):
        result = original_env(self, *a, **kw)
        environments.append(
            {
                "object": self,
                "flag": kw.get("act_motion_policies"),
                "deadline": kw.get("deadline_monotonic"),
                "publishes_time": kw["publish_remaining_time"],
            }
        )
        return result

    def interaction(self, *a, **kw):
        result = original_interaction(self, *a, **kw)
        interactions.append(self)
        return result

    monkeypatch.setattr(EpisodeInteraction, "__init__", interaction)
    monkeypatch.setattr(resources, "_bind_managed_robodojo_resources", bind)
    monkeypatch.setattr(public_tools, "build_robotics_tool_executors", factory)
    monkeypatch.setattr(RobotEnvironment, "__init__", environment)
    import yaml

    source = tmp_path / "policies.yaml"
    source.write_text(yaml.safe_dump(raw, sort_keys=False))
    started = time.monotonic()
    try:
        result = run_cli(["--config", str(source), "--quiet"])
    finally:
        server.shutdown()
        server.server_close()
        (tmp_path / "Pi-motion-policy-wire.json").write_text(json.dumps(requests, indent=2))
    report = json.loads((tmp_path / "output/report.json").read_text())
    assert result == 0, report
    assert report["provenance"]["n_records"] == 1
    assert report["coverage"]["invalid"] == report["coverage"]["rejected"] == 0
    assert len(requests) >= 2
    from alphaapollo.domains.robotics.robodojo_requirements import planner_instruction

    expected_instruction = planner_instruction(task.backend_metadata["native_task"], None)
    assert json.dumps(expected_instruction, ensure_ascii=False)[1:-1] in json.dumps(
        requests[0]["messages"], ensure_ascii=False
    )
    for request in requests:
        messages = json.dumps(request["messages"])
        for private_field in (
            "simulator_seed",
            "layout_id",
            "panel_sha256",
            "native_success",
            "deadline_monotonic",
        ):
            assert private_field not in messages
    tool_messages = [
        message["content"]
        for request in requests
        for message in request["messages"]
        if message["role"] == "tool"
    ]
    assert tool_messages
    assert any("remaining_time_s" in message for message in tool_messages) is public_time_budget
    published = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
    assert set(published) == {"act", "finish"}
    properties = published["act"]["parameters"]["properties"]
    assert ("profile" in properties) is (enabled is True)
    assert ("until" in properties) is (enabled is True)
    assert ("recover" in properties) is (enabled is True)
    assert all(x["flag"] is (enabled is True) for x in factories + environments)
    assert factories[-1]["type"] == ("MotionPolicyActTools" if enabled else "ActTools")
    assert environments[-1]["deadline"] == interactions[-1].deadline_monotonic
    assert environments[-1]["publishes_time"] is public_time_budget
    assert factories[-1]["deadline"] == interactions[-1].deadline_monotonic
    assert started < interactions[-1].deadline_monotonic
    assert (
        bound["peer"].reset_started < factories[-1]["deadline"] <= bound["peer"].reset_started + 40
    )
    assert bound["backend"].steps_used == (1 if enabled else 0)
    assert bound["peer"].reset_count == 1
    accounting = next(iter(report["accounting"]["episodes"].values()))
    assert accounting["status"] == "available"
    assert accounting["rejection"] is None
    for name in (
        "handler_entries",
        "backend_entries",
        "native_action_attempts",
        "confirmed_policy_steps",
    ):
        assert accounting["metrics"][name]["value"] == int(enabled is True)
        assert accounting["metrics"][name]["coverage"] == "complete"
    assert accounting["metrics"]["confirmed_settling_steps"]["value"] == 0
    assert "must not leak" not in json.dumps(requests)
    if enabled:
        assert "criterion_satisfied" in json.dumps(requests[1]["messages"])
        assert (
            "target increments/tolerances, not physical speed/Hz"
            in properties["profile"]["description"]
        )
    manifest = json.loads((tmp_path / "output/run_manifest.json").read_text())
    assert manifest["method"].get("act_motion_policies", False) is (enabled is True)
    assert ("act_motion_policies" in manifest["method"]) is (enabled is True)
