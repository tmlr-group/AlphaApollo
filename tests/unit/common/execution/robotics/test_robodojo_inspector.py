"""Unit tests for the read-only RoboDojo Harness Inspector HTTP server."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
INSPECTOR_DIR = ROOT / "docs/domains/robotics/robodojo-inspector"
PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture
def inspector_mod(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location(
        "robodojo_inspector_server", INSPECTOR_DIR / "server.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "robodojo_inspector_server", module)
    spec.loader.exec_module(module)
    return module


def _write_fixture_episode(batch_dir: Path, name: str = "T8-fold_clothes-l0") -> tuple[Path, str]:
    ep_dir = batch_dir / name
    img_hash = hashlib.sha256(PNG_1X1).hexdigest()
    art_file = ep_dir / "artifacts" / img_hash[:2] / img_hash
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_bytes(PNG_1X1)

    obs_block = {
        "state": {
            "arms": {
                "left": {
                    "end_effector_position_m": [-0.3, -0.35, 0.92],
                    "end_effector_quaternion_xyzw": [0.0, 0.0, 0.7071, 0.7071],
                    "gripper_opening": 1.0,
                },
                "right": {
                    "end_effector_position_m": [0.3, -0.35, 0.92],
                    "end_effector_quaternion_xyzw": [0.0, 0.0, 0.7071, 0.7071],
                    "gripper_opening": 1.0,
                },
            }
        },
        "backend_metadata": {
            "detailed_instruction": "Fold the garment neatly.",
            "artifact_roles": {
                "fixed_camera": img_hash,
                "left_wrist_camera": img_hash,
                "right_wrist_camera": img_hash,
            },
            "environment": {
                "image_orientation": "upright",
                "cameras": {
                    "fixed_camera": {
                        "width": 640,
                        "height": 480,
                        "intrinsics": [[288.0, 0.0, 319.5], [0.0, 288.0, 239.5], [0.0, 0.0, 1.0]],
                        "extrinsics": [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, -0.866, 0.5, -0.41],
                            [0.0, -0.5, -0.866, 1.31],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                    }
                },
            },
        },
    }

    usage_entry = {"input": 100, "cacheRead": 400, "output": 20, "totalTokens": 520}
    receipt_json = json.dumps(
        {
            "executed": True,
            "stop_reason": "completed",
            "arms": {"left": {"contact": False, "opening_m": 0.0}},
            "steps_used": 1,
            "steps_remaining": 499,
            "seconds_remaining": 5990,
        }
    )
    turn_entry = {
        "index": 0,
        "generation_request": {
            "model": "gpt-6.1-terra",
            "messages": [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "Task prompt"},
            ],
        },
        "generation_response": {
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "grasp",
                        "arguments": json.dumps({"arms": ["left"]}),
                    },
                }
            ],
        },
        "environment_transition": {
            "observation": receipt_json,
            "metadata": {
                "observation": {"max_episode_steps": 500, "episode_steps_used": 1},
                "robotics_execution": {
                    "turn": {
                        "episode_steps_before": 0,
                        "episode_steps_after": 1,
                    }
                },
            },
        },
    }

    episode_payload = {
        "result": {
            "validity": "valid",
            "outcome": "task_failure",
            "terminal_reason": "driver_stop:completed",
            "policy_steps": 1,
        },
        "reset": {"observation": obs_block},
        "actions": [
            {
                "action": {"arguments": {"targets": {}}},
                "transition": {"observation": obs_block, "info": {"native_score": 0.2}},
            }
        ],
        "driver_attempts": [
            {
                "decision": {
                    "evidence": {
                        "agent": {
                            "trajectory": {
                                "final_text": "Sleeves folded.",
                                "termination_reason": "completed",
                                "metadata": {
                                    "external": {
                                        "agent": "pi",
                                        "model": "gpt-6.1-terra",
                                        "usage_by_message": [usage_entry],
                                    }
                                },
                                "turns": [turn_entry],
                            }
                        }
                    }
                }
            }
        ],
    }

    ep_sub = ep_dir / "run" / "episodes" / "ep001"
    ep_sub.mkdir(parents=True, exist_ok=True)
    (ep_sub / "episode.json").write_text(json.dumps(episode_payload), encoding="utf-8")
    (ep_sub / "result.json").write_text(json.dumps(episode_payload["result"]), encoding="utf-8")

    worker = ep_dir / "run" / "native" / "nat001" / "worker"
    worker.mkdir(parents=True, exist_ok=True)
    (worker / "evaluation_outcome.json").write_text(
        json.dumps({"native_score": 0.2, "score_tiers": [{"score": 0.2, "achieved": True}]}),
        encoding="utf-8",
    )
    return ep_dir, img_hash


def test_resolve_initial_roots_has_no_personal_defaults(
    inspector_mod, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(inspector_mod.ENV_ROOTS_VAR, raising=False)
    assert inspector_mod.resolve_initial_roots(None) == []
    monkeypatch.setenv(inspector_mod.ENV_ROOTS_VAR, "/tmp/batch_a:/tmp/batch_b")
    assert inspector_mod.resolve_initial_roots(None) == ["/tmp/batch_a", "/tmp/batch_b"]
    assert inspector_mod.resolve_initial_roots(["/tmp/override"]) == ["/tmp/override"]


def test_inspector_http_endpoints_cache_headers_and_live_rescan(inspector_mod, tmp_path: Path):
    scan_root = tmp_path / "runs"
    batch_a = scan_root / "r001"
    _, img_hash = _write_fixture_episode(batch_a, "T8-fold_clothes-l0")

    server = inspector_mod.create_server(host="127.0.0.1", port=0, roots=[str(scan_root)])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        # 1. Static files must disable browser caching so code updates take effect on refresh.
        with opener.open(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate"
            assert b"RoboDojo Inspector" in resp.read()

        # 2. Health and initial catalog scan.
        with opener.open(f"http://127.0.0.1:{port}/api/health") as resp:
            assert json.loads(resp.read())["ok"] is True

        with opener.open(f"http://127.0.0.1:{port}/api/catalog") as resp:
            cat1 = json.loads(resp.read())
            assert len(cat1["batches"]) == 1
            ep_id = cat1["batches"][0]["episodes"][0]["id"]

        # 3. Episode payload, multimodal turn context, and immutable artifact PNG.
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/episode?id={ep_id}",
            headers={"Accept-Encoding": "gzip"},
        )
        with opener.open(req) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            ep_data = json.loads(raw)
            assert ep_data["meta"]["native_score"] == 0.2
            assert ep_data["diagnostics"]["grasp_contact_false"] == 1

        with opener.open(f"http://127.0.0.1:{port}/api/turn_context?id={ep_id}&turn=0") as resp:
            ctx = json.loads(resp.read())
            assert ctx["message_count"] == 2
            assert ctx["image_block_count"] == 3

        art_url = f"http://127.0.0.1:{port}/api/artifact?id={ep_id}&hash={img_hash}"
        with opener.open(art_url) as resp:
            assert resp.headers.get("Cache-Control") == "public, max-age=86400, immutable"
            assert resp.read() == PNG_1X1

        # Optional JPEG streaming endpoint (transcodes when Pillow is available, else PNG fallback).
        jpeg_url = f"{art_url}&fmt=jpeg"
        with opener.open(jpeg_url) as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "public, max-age=86400, immutable"
            ctype = resp.headers.get("Content-Type", "")
            payload = resp.read()
            if inspector_mod._PILImage is not None:
                assert ctype == "image/jpeg"
                assert payload.startswith(b"\xff\xd8")
            else:
                assert ctype == "image/png"
                assert payload == PNG_1X1

        # 4. New batch directory added on disk is discovered without restarting the server.
        _write_fixture_episode(scan_root / "r002", "T5-classify_objects-l1")
        with opener.open(f"http://127.0.0.1:{port}/api/catalog") as resp:
            cat2 = json.loads(resp.read())
            assert {b["name"] for b in cat2["batches"]} == {"r001", "r002"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_diagnostics_full_tool_inventory_and_skill_stats(inspector_mod, tmp_path: Path):
    batch_dir = tmp_path / "r003_skills"
    ep_dir, _ = _write_fixture_episode(batch_dir, "T3-arrange_largest_number-l0")
    ep_file = ep_dir / "run" / "episodes" / "ep001" / "episode.json"
    payload = json.loads(ep_file.read_text(encoding="utf-8"))

    sys_prompt = (
        "You control a bimanual robot.\n\n"
        "## Skills\n"
        "Read a skill's SKILL.md before you use it.\n"
        "- pick_place (skills/pick_place/SKILL.md): Reliable pick and place routine.\n"
        "- towel_fold (skills/towel_fold/SKILL.md): Two-arm cloth folding routine.\n\n"
        "## Rules\n"
        "Be careful."
    )
    (ep_dir / "recipe.yaml").write_text(
        "driver:\n  options:\n    workspace:\n      skills:\n        enabled: true\n",
        encoding="utf-8",
    )

    turn0 = payload["driver_attempts"][0]["decision"]["evidence"]["agent"]["trajectory"]["turns"][0]
    turn0["generation_request"]["messages"][0]["content"] = sys_prompt
    turn0["generation_request"]["tools"] = [
        {"type": "function", "function": {"name": "vla_act"}},
        {"type": "function", "function": {"name": "custom_probe"}},
    ]
    # Multi-tool turn: read SKILL.md + bash script run + grasp
    turn0["generation_response"]["tool_calls"] = [
        {
            "id": "call-read",
            "function": {
                "name": "read",
                "arguments": json.dumps({"path": "/workspace/skills/pick_place/SKILL.md"}),
            },
        },
        {
            "id": "call-bash",
            "function": {
                "name": "bash",
                "arguments": json.dumps({"command": "python3 skills/pick_place/run.py --dry"}),
            },
        },
        {
            "id": "call-grasp",
            "function": {"name": "grasp", "arguments": json.dumps({"arms": ["left"]})},
        },
    ]
    turn1 = {
        "index": 1,
        "generation_request": {"model": "gpt-6.1-terra", "messages": []},
        "generation_response": {"content": "Done.", "tool_calls": []},
        "environment_transition": {"observation": "", "metadata": {}},
    }
    payload["driver_attempts"][0]["decision"]["evidence"]["agent"]["trajectory"]["turns"].append(
        turn1
    )
    ep_file.write_text(json.dumps(payload), encoding="utf-8")

    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    cat = catalog.list_catalog()
    ep_id = cat["batches"][0]["episodes"][0]["id"]
    ep_data = catalog.get_episode_payload(ep_id)
    diag = ep_data["diagnostics"]

    # Every tool call across all turns is counted, and 0-count standard tools are included.
    counts = diag["tool_counts"]
    assert counts["read"] == 1
    assert counts["bash"] == 1
    assert counts["grasp"] == 1
    assert counts["text_only"] == 1
    for zero_tool in ("observe", "locate", "move", "release", "wait", "finish", "edit", "write"):
        assert counts[zero_tool] == 0
    assert counts["vla_act"] == 0
    assert counts["custom_probe"] == 0

    inv = diag["tool_inventory"]
    assert inv["total_calls"] == 3
    assert inv["text_only_turns"] == 1
    group_ids = [g["id"] for g in inv["groups"]]
    assert group_ids == ["robot", "general", "other"]

    # Skills stats accurately reflect mounted skills, doc reads, and script runs.
    sk = diag["skill_stats"]
    assert sk["enabled"] is True
    assert sk["mounted_count"] == 2
    assert sk["total_doc_reads"] == 1
    assert sk["total_script_runs"] == 1
    by_name = {c["name"]: c for c in sk["calls"]}
    assert by_name["pick_place"]["doc_reads"] == 1
    assert by_name["pick_place"]["script_runs"] == 1
    assert by_name["towel_fold"]["doc_reads"] == 0
    assert by_name["towel_fold"]["script_runs"] == 0


def test_diagnostics_skill_stats_when_disabled(inspector_mod, tmp_path: Path):
    batch_dir = tmp_path / "r004_no_skills"
    _write_fixture_episode(batch_dir, "T1-basic-l0")
    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    ep_id = catalog.list_catalog()["batches"][0]["episodes"][0]["id"]
    sk = catalog.get_episode_payload(ep_id)["diagnostics"]["skill_stats"]
    assert sk["enabled"] is False
    assert sk["mounted_count"] == 0
    assert sk["mounted"] == []
    assert sk["calls"] == []


def test_catalog_summary_reads_env_steps_and_credits_from_episodes_jsonl(
    inspector_mod, tmp_path: Path
):
    batch_dir = tmp_path / "r002_live_schema"
    ep_dir, _ = _write_fixture_episode(batch_dir, "T10-cover_blocks-l0")
    # Simulate real AlphaApollo result.json (uses solver_tool_calls & termination_reason)
    (ep_dir / "run" / "episodes" / "ep001" / "result.json").write_text(
        json.dumps(
            {
                "correct": True,
                "termination_reason": "task_success",
                "solver_tool_calls": 522,
                "prompt_tokens": 3391513,
                "completion_tokens": 3393,
                "wall_seconds": 1486.4,
            }
        ),
        encoding="utf-8",
    )
    # Simulate real episodes.jsonl (uses env_steps, credits, tokens_total, terminal)
    (batch_dir / "episodes.jsonl").write_text(
        json.dumps(
            {
                "episode": "T10-cover_blocks-l0",
                "terminal": "task_success",
                "native_score": 1.0,
                "env_steps": 522,
                "model_turns": 80,
                "credits": 6.8,
                "tokens_total": 3394906,
                "wall_s": 1486,
                "model": "gpt-6.1-terra",
                "layout": 0,
                "success": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    cat = catalog.list_catalog()
    batch = cat["batches"][0]
    ep = batch["episodes"][0]
    assert ep["policy_steps"] == 522
    assert ep["turns"] == 80
    assert ep["credits"] == 6.8
    assert ep["total_tokens"] == 3394906
    assert ep["wall_s"] == 1486
    assert ep["terminal_reason"] == "task_success"
    assert ep["outcome"] == "task_success"
    assert batch["total_credits"] == 6.8


def test_program_relayed_subactions_post_cameras_and_metrics(inspector_mod, tmp_path: Path):
    batch_dir = tmp_path / "r033_p1_programs"
    ep_dir = batch_dir / "T5-classify_objects-l0"
    img_hash = hashlib.sha256(PNG_1X1).hexdigest()
    art_file = ep_dir / "artifacts" / img_hash[:2] / img_hash
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_bytes(PNG_1X1)

    def make_obs(left_pos: list[float], opening: float) -> dict:
        return {
            "state": {
                "arms": {
                    "left": {
                        "end_effector_position_m": left_pos,
                        "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "gripper_opening": opening,
                    },
                    "right": {
                        "end_effector_position_m": [0.30, -0.35, 0.92],
                        "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "gripper_opening": 1.0,
                    },
                }
            },
            "backend_metadata": {
                "detailed_instruction": "Place the red cube into the bin.",
                "artifact_roles": {
                    "fixed_camera": img_hash,
                    "left_wrist_camera": img_hash,
                    "right_wrist_camera": img_hash,
                },
                "environment": {"cameras": {}},
            },
        }

    # Build 38 control steps to test delayed lift (>25 steps after grasp, <=120 window):
    # step 0: reset; Turn 0 = multi-pair locate with outline_from_points schema (0 steps)
    # Turn 1 = parallel [read(SKILL.md), bash(heredoc)] relaying 4 sub-actions across steps 1..38:
    #   sub #0 move approach (steps 1..3, cube at [0.0, -0.20, 0.78])
    #   sub #1 grasp left (steps 4..4, gripper opening 0.30 -> 26.4mm > 4mm)
    #   sub #2 move carry (steps 5..37: cube stays at z=0.78 through step 34 [step_g + 30],
    #     then lifts to z=0.86 at step 35..36 and moves to [0.16, -0.04, 0.84] at step 37)
    #   sub #3 release left (steps 38..38, cube rests at [0.16, -0.04, 0.78], xy disp > 5cm)
    # Turn 2 = finish (0 steps, sees fresh 3 cameras from Turn 1 parallel read+bash @ step 38)
    cube_traj = [[0.00, -0.20, 0.78]] * 35 + [
        [0.04, -0.15, 0.85],
        [0.10, -0.10, 0.86],
        [0.16, -0.04, 0.84],
        [0.16, -0.04, 0.78],
    ]
    arm_openings = [1.0] * 4 + [0.30] * 34 + [1.0]
    actions_ep = []
    worker_rows = []
    for s in range(1, 39):
        c_pos = cube_traj[s]
        op_norm = arm_openings[s]
        eef_x = c_pos[0] - 0.1493
        obs_s = make_obs([eef_x, c_pos[1], c_pos[2]], op_norm)
        actions_ep.append(
            {
                "action": {"arguments": {"targets": {}}},
                "transition": {
                    "observation": obs_s,
                    "info": {"native_score": 1.0 if s == 38 else 0.0},
                },
            }
        )
        worker_rows.append(
            {
                "score": 1.0 if s == 38 else 0.0,
                "observed_state": {
                    "bodies": {"/rigid/red_cube": {"pos": c_pos, "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}
                },
            }
        )

    locate_rc = {
        "points": [
            {"valid": True, "point": [-0.02, -0.20, 0.78], "reprojection_error_px": [0.8, 1.1]},
            {"valid": True, "point": [0.02, -0.20, 0.78], "reprojection_error_px": [0.9, 1.2]},
        ],
        "outline": {
            "center": [0.0, -0.20, 0.78],
            "long_axis_yaw": 0.0,
            "length_m": 0.04,
            "width_m": 0.04,
        },
        "steps_used": 0,
        "steps_remaining": 500,
        "seconds_remaining": 5995,
    }
    heredoc_cmd = (
        "python3 - <<'EOF'\n"
        "from robot import move, grasp, release\n"
        "move(targets=[{'arm': 'left', 'pose': [0.0, -0.20, 0.78, 0, 1.57, 0]}],"
        " profile='approach')\n"
        "grasp(arms=['left'])\n"
        "move(targets=[{'arm': 'left', 'pose': [0.16, -0.04, 0.84, 0, 1.57, 0]}],"
        " profile='approach')\n"
        "release(arms=['left'])\n"
        "EOF"
    )
    bash_obs = json.dumps({"stdout": "pick-place ok\n", "stderr": "", "exit_code": 0})
    finish_rc = json.dumps({"executed": True, "status": "completed", "steps_used": 0})

    turns = [
        {
            "index": 0,
            "generation_request": {
                "model": "gpt-6.1-terra",
                "messages": [
                    {"role": "system", "content": "System prompt"},
                    {"role": "user", "content": "Task prompt"},
                ],
            },
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-loc",
                        "function": {
                            "name": "locate",
                            "arguments": json.dumps(
                                {
                                    "points": [
                                        {"camera": "head", "x": 300, "y": 240},
                                        {"camera": "left_wrist", "x": 310, "y": 250},
                                        {"camera": "head", "x": 320, "y": 240},
                                        {"camera": "left_wrist", "x": 330, "y": 250},
                                    ]
                                }
                            ),
                        },
                    }
                ],
            },
            "environment_transition": {
                "done": False,
                "observation": json.dumps(locate_rc),
                "metadata": {
                    "observation": {"max_episode_steps": 500, "episode_steps_used": 0},
                    "robotics_execution": {
                        "turn": {"episode_steps_before": 0, "episode_steps_after": 0}
                    },
                },
            },
        },
        {
            "index": 1,
            "generation_request": {
                "model": "gpt-6.1-terra",
                "messages": [
                    {"role": "system", "content": "System prompt"},
                    {"role": "user", "content": "Task prompt"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call-loc"}]},
                    {"role": "tool", "tool_call_id": "call-loc", "content": json.dumps(locate_rc)},
                ],
            },
            "generation_response": {
                "content": "Reading skill doc and running pick-and-place program.",
                "tool_calls": [
                    {
                        "id": "call-read-1",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": "skills/pick_place/SKILL.md"}),
                        },
                    },
                    {
                        "id": "call-bash-1",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": heredoc_cmd}),
                        },
                    },
                ],
            },
            "environment_transition": {
                "done": False,
                "observation": bash_obs,
                "metadata": {
                    "observation": {"max_episode_steps": 500, "episode_steps_used": 38},
                    "robotics_execution": {
                        "turn": {"episode_steps_before": 0, "episode_steps_after": 38}
                    },
                },
            },
        },
        {
            "index": 2,
            "generation_request": {
                "model": "gpt-6.1-terra",
                "messages": [
                    {"role": "system", "content": "System prompt"},
                    {"role": "user", "content": "Task prompt"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call-loc"}]},
                    {"role": "tool", "tool_call_id": "call-loc", "content": json.dumps(locate_rc)},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "call-read-1"}, {"id": "call-bash-1"}],
                    },
                    {"role": "tool", "tool_call_id": "call-read-1", "content": "# Skill doc"},
                    {"role": "tool", "tool_call_id": "call-bash-1", "content": bash_obs},
                ],
            },
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-fin",
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps({"status": "completed"}),
                        },
                    }
                ],
            },
            "environment_transition": {
                "done": True,
                "observation": finish_rc,
                "metadata": {
                    "observation": {"max_episode_steps": 500, "episode_steps_used": 38},
                    "robotics_execution": {
                        "turn": {"episode_steps_before": 38, "episode_steps_after": 38}
                    },
                },
            },
        },
    ]

    rob_exec = {
        "turns": [
            {
                "request": {"call_id": "call-loc", "tool_id": "locate", "arguments": {}},
                "tool_response": locate_rc,
            },
            {
                "request": {
                    "call_id": "call-read-1",
                    "tool_id": "read",
                    "arguments": {"path": "skills/pick_place/SKILL.md"},
                },
                "tool_response": {"result": "# Skill doc"},
            },
            {
                "request": {
                    "call_id": "call-bash-1",
                    "tool_id": "bash",
                    "arguments": {"command": heredoc_cmd},
                },
                "program_actions": 4,
                "tool_response": {"stdout": "pick-place ok\n", "stderr": "", "exit_code": 0},
            },
            {
                "request": {"call_id": "call-fin", "tool_id": "finish", "arguments": {}},
                "tool_response": {"executed": True},
            },
        ],
        "workspace": {
            "calls": [
                {
                    "call_id": "call-bash-1",
                    "tool_name": "bash",
                    "shell": {"exit_code": 0, "duration_s": 1.25, "timed_out": False},
                }
            ]
        },
        "robot_relay": {
            "calls": [
                {
                    "call_id": "call-bash-1",
                    "actions": 4,
                    "refused": {},
                    "ended_episode": False,
                    "program_stopped": False,
                    "elapsed_s": 1.18,
                }
            ]
        },
    }

    episode_payload = {
        "result": {
            "validity": "valid",
            "outcome": "task_success",
            "terminal_reason": "task_success",
            "policy_steps": 38,
        },
        "reset": {"observation": make_obs([-0.1493, -0.20, 0.78], 1.0)},
        "actions": actions_ep,
        "driver_attempts": [
            {
                "decision": {
                    "evidence": {
                        "agent": {
                            "robotics_execution": rob_exec,
                            "trajectory": {
                                "final_text": "Classified.",
                                "termination_reason": "task_success",
                                "metadata": {"external": {"agent": "pi", "model": "gpt-6.1-terra"}},
                                "turns": turns,
                            },
                        }
                    }
                }
            }
        ],
    }

    ep_sub = ep_dir / "run" / "episodes" / "ep001"
    ep_sub.mkdir(parents=True, exist_ok=True)
    (ep_sub / "episode.json").write_text(json.dumps(episode_payload), encoding="utf-8")
    (ep_sub / "result.json").write_text(json.dumps(episode_payload["result"]), encoding="utf-8")

    worker = ep_dir / "run" / "native" / "nat001" / "worker"
    worker.mkdir(parents=True, exist_ok=True)
    (worker / "initial_state.json").write_text(
        json.dumps(
            {
                "observed_state": {
                    "bodies": {
                        "/rigid/red_cube": {
                            "pos": cube_traj[0],
                            "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (worker / "actions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in worker_rows) + "\n", encoding="utf-8"
    )
    (worker / "evaluation_outcome.json").write_text(
        json.dumps({"native_score": 1.0, "native_success": True}), encoding="utf-8"
    )

    harness_dir = ep_dir / "run" / "workspace-archive" / "ws001" / "harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    receipts_rows = [
        {
            "seq": 1,
            "call_id": "call-loc",
            "tool": "locate",
            "sim_step": 0,
            "args": {"points": []},
            "result": locate_rc,
        },
        {
            "seq": 2,
            "call_id": "call-bash-1.r1",
            "origin": {"via": "bash", "call_id": "call-bash-1"},
            "tool": "move",
            "sim_step": 3,
            "args": {
                "profile": "approach",
                "targets": [{"arm": "left", "pose": [0.0, -0.20, 0.78, 0.0, 1.57, 0.0]}],
            },
            "result": {
                "executed": True,
                "stop_reason": "reached",
                "steps_used": 3,
                "arms": {
                    "left": {
                        "pose": [0.0, -0.20, 0.78, 0.0, 1.57, 0.0],
                        "pose_reached": True,
                        "position_error_m": 0.002,
                        "opening_m": 0.088,
                    }
                },
            },
        },
        {
            "seq": 3,
            "call_id": "call-bash-1.r2",
            "origin": {"via": "bash", "call_id": "call-bash-1"},
            "tool": "grasp",
            "sim_step": 4,
            "args": {"arms": ["left"]},
            "result": {
                "executed": True,
                "stop_reason": "completed",
                "steps_used": 1,
                "arms": {
                    "left": {
                        "pose": [0.0, -0.20, 0.78, 0.0, 1.57, 0.0],
                        "contact": True,
                        "opening_m": 0.0264,
                        "opening_change_since_grasp_m": 0.0,
                        "slip_suspected": False,
                    }
                },
            },
        },
        {
            "seq": 4,
            "call_id": "call-bash-1.r3",
            "origin": {"via": "bash", "call_id": "call-bash-1"},
            "tool": "move",
            "sim_step": 37,
            "args": {
                "profile": "approach",
                "targets": [{"arm": "left", "pose": [0.16, -0.04, 0.84, 0.0, 1.57, 0.0]}],
            },
            "result": {
                "executed": True,
                "stop_reason": "reached",
                "steps_used": 33,
                "arms": {
                    "left": {
                        "pose": [0.16, -0.04, 0.84, 0.0, 1.57, 0.0],
                        "pose_reached": True,
                        "position_error_m": 0.003,
                        "position_residual_m": [-0.001, 0.002, -0.001],
                        "opening_m": 0.0260,
                        "opening_change_since_grasp_m": -0.0004,
                        "slip_suspected": False,
                    }
                },
            },
        },
        {
            "seq": 5,
            "call_id": "call-bash-1.r4",
            "origin": {"via": "bash", "call_id": "call-bash-1"},
            "tool": "release",
            "sim_step": 38,
            "args": {"arms": ["left"]},
            "result": {
                "executed": True,
                "stop_reason": "completed",
                "steps_used": 1,
                "arms": {"left": {"opening_m": 0.088}},
            },
        },
    ]
    (harness_dir / "receipts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in receipts_rows) + "\n", encoding="utf-8"
    )

    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    ep_id = catalog.list_catalog()["batches"][0]["episodes"][0]["id"]
    ep_data = catalog.get_episode_payload(ep_id)

    # 1. Multi-pair v1.2.4 locate overlay & 3D points
    t0 = ep_data["turns"][0]
    assert t0["locate_overlay"]["valid"] is True
    assert len(t0["locate_overlay"]["pairs"]) == 2
    assert t0["locate_overlay"]["outline"] == {
        "center": [0.0, -0.20, 0.78],
        "long_axis_yaw": 0.0,
        "length_m": 0.04,
        "width_m": 0.04,
    }
    assert len(ep_data["locate_points_3d"]) == 2

    # 2. Parallel [read, bash] turn: relay-active bash call selected, post-program 3-camera refresh
    t1 = ep_data["turns"][1]
    assert t1["primary_tool"] == "read"
    prog = t1["program"]
    assert prog is not None
    assert prog["call_id"] == "call-bash-1"
    assert prog["is_heredoc"] is True
    assert prog["code"].startswith("from robot import move, grasp, release")
    assert "EOF" not in prog["code"]
    assert len(prog["sub_actions"]) == 4
    spans = [
        (s["tool"], s["step_before"], s["step_after"], s["steps_used"]) for s in prog["sub_actions"]
    ]
    assert spans == [
        ("move", 0, 3, 3),
        ("grasp", 3, 4, 1),
        ("move", 4, 37, 33),
        ("release", 37, 38, 1),
    ]
    assert ep_data["steps"][3]["sub_action_index"] == 0
    assert ep_data["steps"][4]["sub_action_index"] == 1
    assert ep_data["steps"][35]["sub_action_index"] == 2
    assert ep_data["steps"][38]["sub_action_index"] == 3
    assert t1["returned_cameras"] == ["head", "left_wrist", "right_wrist"]

    # Turn 2 sees all 3 cameras fresh at step 38, and turn_context attaches the 3 post-program views
    t2 = ep_data["turns"][2]
    for cam in ("head", "left_wrist", "right_wrist"):
        assert t2["planner_input_views"][cam]["step"] == 38
        assert t2["planner_input_views"][cam]["is_stale"] is False
    ctx2 = catalog.get_turn_context(ep_id, 2)
    loc_tool_msg = next(m for m in ctx2["messages"] if m.get("tool_call_id") == "call-loc")
    read_tool_msg = next(m for m in ctx2["messages"] if m.get("tool_call_id") == "call-read-1")
    bash_tool_msg = next(m for m in ctx2["messages"] if m.get("tool_call_id") == "call-bash-1")
    assert len(loc_tool_msg["images"]) == 2
    assert read_tool_msg["images"] == []
    assert len(bash_tool_msg["images"]) == 3

    # 3. Diagnostics & Program Metrics (S-0..S-3, M-5t, P_consistency)
    diag = ep_data["diagnostics"]
    assert diag["tool_counts"]["read"] == 1
    assert diag["tool_counts"]["bash"] == 1
    assert diag["tool_counts"]["move"] == 0
    assert diag["tool_inventory"]["relayed_total"] == 4
    by_item = {it["name"]: it for it in diag["tool_inventory"]["items"]}
    assert by_item["move"]["relayed_count"] == 2
    assert by_item["grasp"]["relayed_count"] == 1
    assert by_item["release"]["relayed_count"] == 1
    assert diag["locate_valid"] == 1
    assert diag["grasp_contact_true"] == 1

    pm = diag["program_metrics"]
    assert pm["has_programs"] is True
    assert pm["consistency"] == "ok"
    assert pm["origin_receipts"] == 4
    assert pm["program_actions_recorded"] == 4
    assert pm["s0"]["attempts"] == 1
    assert pm["s0"]["acted_calls"] == 1
    assert pm["s0"]["read_skill_md"] is True
    assert pm["s0"]["read_skill_md_via_read_tool"] is True
    assert pm["s0"]["exit_counts"]["exit0"] == 1
    assert pm["s1a"] == {
        "n": 4,
        "program_n": 4,
        "call_share": 1.0,
        "steps": 38,
        "program_steps": 38,
        "step_share": 1.0,
    }
    assert pm["s1b"]["n"] == 5
    assert pm["s1b"]["program_n"] == 4
    assert pm["s1b"]["call_share"] == 0.8
    assert pm["s2"]["counts"] == {"completed": 1}
    assert prog["relay"]["primary_outcome"] == "completed"
    assert pm["s3"]["mean_actions"] == 4.0
    assert pm["s3"]["mean_physical_actions"] == 4.0
    assert pm["m5t"]["has_rigid_truth"] is True
    assert pm["m5t"]["transports_n"] == 1
    assert pm["m5t"]["program_transports_n"] == 1
    assert pm["m5t"]["mean_turns"] == 1.0
    assert pm["m5t"]["mean_calls"] == 3.0


def test_program_faults_runner_error_refusals_slip_and_inconsistency(inspector_mod, tmp_path: Path):
    batch_dir = tmp_path / "r040_faults"
    ep_dir, _ = _write_fixture_episode(batch_dir, "T6-stack_bowls-l0")
    ep_file = ep_dir / "run" / "episodes" / "ep001" / "episode.json"
    payload = json.loads(ep_file.read_text(encoding="utf-8"))

    # Replace turns with:
    # Turn 0: bash hitting #840 runner_error (exit_code: None)
    # Turn 1: bash hitting action_limit refusal + gripwatch slip_suspected + count mismatch
    turns = [
        {
            "index": 0,
            "generation_request": {"model": "gpt-6.1-terra", "messages": []},
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-err",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo hi"}),
                        },
                    }
                ],
            },
            "environment_transition": {
                "done": False,
                "observation": "Command terminated without an exit code",
                "metadata": {
                    "robotics_execution": {
                        "turn": {"episode_steps_before": 0, "episode_steps_after": 0}
                    }
                },
            },
        },
        {
            "index": 1,
            "generation_request": {"model": "gpt-6.1-terra", "messages": []},
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-lim",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "python3 skills/carry/go.py"}),
                        },
                    }
                ],
            },
            "environment_transition": {
                "done": False,
                "observation": json.dumps({"stdout": "", "stderr": "", "exit_code": 0}),
                "metadata": {
                    "robotics_execution": {
                        "turn": {"episode_steps_before": 0, "episode_steps_after": 1}
                    }
                },
            },
        },
    ]
    ag = payload["driver_attempts"][0]["decision"]["evidence"]["agent"]
    ag["trajectory"]["turns"] = turns
    ag["robotics_execution"] = {
        "turns": [
            {
                "request": {
                    "call_id": "call-err",
                    "tool_id": "bash",
                    "arguments": {"command": "echo hi"},
                },
                "program_actions": 0,
                "tool_response": {"stdout": "", "stderr": ""},
            },
            {
                "request": {
                    "call_id": "call-lim",
                    "tool_id": "bash",
                    "arguments": {"command": "python3 skills/carry/go.py"},
                },
                "program_actions": 2,  # Deliberate mismatch vs 1 origin receipt -> INCONSISTENT
                "tool_response": {"stdout": "", "stderr": "", "exit_code": 0},
            },
        ],
        "workspace": {
            "calls": [
                {
                    "call_id": "call-err",
                    "tool_name": "bash",
                    "shell": {
                        "exit_code": None,
                        "runner_error": "ResourceTemporarilyUnavailable: fork failed",
                        "container_restarted": True,
                    },
                },
                {
                    "call_id": "call-lim",
                    "tool_name": "bash",
                    "shell": {"exit_code": 0, "duration_s": 0.4},
                },
            ]
        },
        "robot_relay": {
            "calls": [
                {
                    "call_id": "call-lim",
                    "actions": 2,
                    "refused": {"action_limit": 1},
                    "ended_episode": False,
                    "program_stopped": True,
                }
            ]
        },
    }
    ep_file.write_text(json.dumps(payload), encoding="utf-8")

    harness_dir = ep_dir / "run" / "workspace-archive" / "ws001" / "harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    (harness_dir / "receipts.jsonl").write_text(
        json.dumps(
            {
                "seq": 1,
                "call_id": "call-lim.r1",
                "origin": {"via": "bash", "call_id": "call-lim"},
                "tool": "move",
                "sim_step": 1,
                "args": {"profile": "approach", "targets": [{"arm": "left", "pose": [0, 0, 0.8]}]},
                "result": {
                    "executed": True,
                    "stop_reason": "reached",
                    "steps_used": 1,
                    "arms": {
                        "left": {
                            "pose_reached": True,
                            "opening_m": 0.002,
                            "opening_change_since_grasp_m": -0.018,
                            "slip_suspected": True,
                        }
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    ep_id = catalog.list_catalog()["batches"][0]["episodes"][0]["id"]
    ep_data = catalog.get_episode_payload(ep_id)

    t0, t1 = ep_data["turns"][0], ep_data["turns"][1]
    assert t0["program"]["shell"]["exit_class"] == "no_exit_code"
    assert "ResourceTemporarilyUnavailable" in t0["program"]["shell"]["runner_error"]
    assert t0["returned_cameras"] == []

    assert t1["program"]["shipped_script"] == "skills/carry/go.py"
    assert t1["program"]["relay"]["primary_outcome"] == "refused_action_limit"
    assert t1["program"]["relay"]["slip_suspected"] is True
    assert t1["program"]["sub_actions"][0]["warn"] is True

    diag = ep_data["diagnostics"]
    pm = diag["program_metrics"]
    assert pm["consistency"] == "INCONSISTENT"
    assert pm["s0"]["runner_error_calls"] == 1
    assert pm["s0"]["shipped_script_calls"] == 1
    assert pm["s2"]["counts"] == {"refused_action_limit": 1}
    assert pm["s2"]["refusal_codes"] == {"action_limit": 1}
    kinds = {a["kind"] for a in diag["anomalies"]}
    assert "runner_error" in kinds
    assert "relay_refused_action_limit" in kinds
    assert "program_inconsistent" in kinds
    assert "slip_suspected" in kinds


def test_locate_outline_error_and_projected_bash_receipt_fallback(inspector_mod, tmp_path: Path):
    batch_dir = tmp_path / "r041_fallback"
    ep_dir, _ = _write_fixture_episode(batch_dir, "T3-arrange_largest_number-l0")
    ep_file = ep_dir / "run" / "episodes" / "ep001" / "episode.json"
    payload = json.loads(ep_file.read_text(encoding="utf-8"))

    # No robotics_execution block and no receipts.jsonl: projected receipt.result / receipt.error
    loc_obs = {
        "points": [
            {"valid": True, "point": [0.0, -0.1, 0.78]},
            {"valid": True, "point": [0.05, -0.1, 0.85]},
        ],
        "outline_error": "points are not coplanar",
    }
    bash_err_obs = {
        "error": "Traceback (most recent call last):\n  File '<stdin>', line 1\nZeroDivisionError"
    }
    turns = [
        {
            "index": 0,
            "generation_request": {"model": "gpt-6.1-terra", "messages": []},
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-loc-oe",
                        "function": {"name": "locate", "arguments": json.dumps({"points": []})},
                    }
                ],
            },
            "environment_transition": {"observation": json.dumps(loc_obs), "metadata": {}},
        },
        {
            "index": 1,
            "generation_request": {"model": "gpt-6.1-terra", "messages": []},
            "generation_response": {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-bash-fb",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "python3 -c '1/0'"}),
                        },
                    }
                ],
            },
            "environment_transition": {"observation": json.dumps(bash_err_obs), "metadata": {}},
        },
    ]
    payload["driver_attempts"][0]["decision"]["evidence"]["agent"]["trajectory"]["turns"] = turns
    ep_file.write_text(json.dumps(payload), encoding="utf-8")

    catalog = inspector_mod.TrajectoryCatalog([str(tmp_path)])
    ep_id = catalog.list_catalog()["batches"][0]["episodes"][0]["id"]
    ep_data = catalog.get_episode_payload(ep_id)

    assert ep_data["turns"][0]["locate_overlay"]["outline_error"] == "points are not coplanar"
    prog1 = ep_data["turns"][1]["program"]
    assert prog1["shell"]["exit_class"] == "nonzero"
    assert prog1["shell"]["traceback"] is True
    assert "ZeroDivisionError" in prog1["stderr"]

    diag = ep_data["diagnostics"]
    assert any(a["kind"] == "outline_error" for a in diag["anomalies"])
    assert diag["program_metrics"]["s0"]["exit_counts"]["nonzero"] == 1
    assert diag["program_metrics"]["s0"]["traceback_calls"] == 1
