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
