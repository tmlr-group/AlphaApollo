"""Tests for RoboDojo v1.1 3-view VLM Rubric video export."""

from __future__ import annotations

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from alphaapollo.domains.robotics.runtime.backends.robodojo.rubric_export import (
    ROBODOJO_CAMERAS,
    VLM_RUBRIC_TASKS,
    RubricExportError,
    discover_episode_records,
    encode_mp4_ffmpeg,
    export_rubric_videos,
)

# Exact regex from RoboDojo v1.1 src/vlm_rubric/media.py.
_UPSTREAM_VIDEO_RE = re.compile(
    r"^episode_(?P<episode>\d+)_cam_(?P<camera>head|left_wrist|right_wrist)(?:_[^.]*)?(?P<suffix>\.[^.]+)$"
)


def _store_png(
    artifact_root: Path, color: tuple[int, int, int], size: tuple[int, int] = (8, 6)
) -> str:
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    path = artifact_root / digest[:2] / digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return digest


def _write_episode(
    root: Path,
    artifact_root: Path,
    *,
    ep_name: str,
    task: str,
    eval_seed: int,
    layout_id: int,
    success: bool,
    score: float,
    num_steps: int = 2,
    unstable: bool = False,
    corrupt_last_frame: bool = False,
    frame_size: tuple[int, int] = (8, 6),
    second_step_size: tuple[int, int] | None = None,
    run_name: str | None = None,
    validity: str | None = None,
) -> Path:
    # As the session lays a run out: episodes/<key>/ beside native/<sha256(episode id)>/worker.
    run_dir = root / (run_name or ep_name) / "run"
    episode_id = f"{ep_name}:robodojo"
    ep_dir = run_dir / "episodes" / ep_name
    ep_dir.mkdir(parents=True, exist_ok=True)
    worker_dir = run_dir / "native" / hashlib.sha256(episode_id.encode()).hexdigest() / "worker"
    worker_dir.mkdir(parents=True, exist_ok=True)

    outcome = {
        "status": "native_unstable_excluded" if unstable else "native_completed",
        "native_unstable": unstable,
        "native_success": success,
        "native_score": score,
        "score": score,
        "layout_id": layout_id,
    }
    (worker_dir / "evaluation_outcome.json").write_text(json.dumps(outcome), encoding="utf-8")

    def _obs(step: int) -> dict:
        sz = second_step_size if (second_step_size and step > 0) else frame_size
        roles = {
            "fixed_camera": _store_png(artifact_root, (step * 10, 1, 2), sz),
            "left_wrist_camera": _store_png(artifact_root, (step * 10, 3, 4), sz),
            "right_wrist_camera": _store_png(artifact_root, (step * 10, 5, 6), sz),
        }
        if corrupt_last_frame and step == num_steps:
            bad = roles["right_wrist_camera"]
            (artifact_root / bad[:2] / bad).write_bytes(b"corrupted-bytes")
        return {"backend_metadata": {"artifact_roles": roles}}

    episode_doc = {
        "task": {
            "benchmark": "robodojo",
            "name": task,
            "backend_metadata": {"native_task": task},
        },
        "reset": {
            "observation": _obs(0),
            "info": {
                "apollo_episode_id": episode_id,
                "native_output": str(worker_dir),
                "native_reset": {
                    "metadata": {
                        "eval_seed": eval_seed,
                        "layout_id": layout_id,
                        "rollout_index": layout_id,
                        "evaluation_case": {
                            "case_id": f"{task}__standard__g{eval_seed}__l{layout_id}",
                            "runtime_task": task,
                            "eval_seed": eval_seed,
                            "layout_id": layout_id,
                            "rollout_index": layout_id,
                        },
                    }
                },
            },
        },
        "actions": [{"transition": {"observation": _obs(i)}} for i in range(1, num_steps + 1)],
    }
    if validity is not None:
        episode_doc["result"] = {"validity": validity}
    ep_json = ep_dir / "episode.json"
    ep_json.write_text(json.dumps(episode_doc), encoding="utf-8")
    return ep_json


def test_export_produces_upstream_vlm_rubric_layout_and_result_json(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    artifact_root = tmp_path / "artifacts"
    out_root = tmp_path / "eval_result"

    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_fold_l1",
        task="fold_clothes",
        eval_seed=1,
        layout_id=1,
        success=False,
        score=0.4,
        num_steps=2,
    )
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_fold_l0",
        task="fold_clothes",
        eval_seed=1,
        layout_id=0,
        success=True,
        score=1.0,
        num_steps=3,
    )
    # Non-rubric task (filtered out when only_rubric_tasks=True)
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_tower_l0",
        task="build_tower",
        eval_seed=1,
        layout_id=0,
        success=True,
        score=1.0,
        num_steps=1,
    )
    # Unstable episode (excluded by default)
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_fold_unstable",
        task="fold_clothes",
        eval_seed=1,
        layout_id=2,
        success=False,
        score=0.0,
        unstable=True,
    )

    recorded: list[tuple[Path, tuple[int, int], float, int]] = []

    def fake_encoder(frames, size, fps, output_path: Path) -> None:
        raw_frames = list(frames)
        w, h = size
        assert all(len(buf) == w * h * 3 for buf in raw_frames)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"FAKE_MP4")
        recorded.append((output_path, size, fps, len(raw_frames)))

    runs = export_rubric_videos(
        run_root=run_root,
        artifact_root=artifact_root,
        output_root=out_root,
        policy_name="alphaapollo",
        config_name="arx_x5",
        additional_info="fast50",
        run_id="2026-12-03_17-00-00",
        fps=15.0,
        only_rubric_tasks=True,
        encode_video=fake_encoder,
    )

    assert len(runs) == 1
    run = runs[0]
    assert run.task == "fold_clothes"
    assert run.eval_seed == 1
    assert run.episode_count == 2
    assert run.run_dir == (
        out_root
        / "RoboDojo"
        / "fold_clothes"
        / "alphaapollo"
        / "arx_x5"
        / "1_fast50"
        / "2026-12-03_17-00-00"
    )

    # Every exported MP4 matches RoboDojo v1.1 src/vlm_rubric/media.py VIDEO_RE.
    assert len(run.video_paths) == 6
    by_ep: dict[str, set[str]] = {}
    for path in run.video_paths:
        match = _UPSTREAM_VIDEO_RE.match(path.name)
        assert match is not None, f"Filename {path.name} rejected by RoboDojo VIDEO_RE"
        by_ep.setdefault(match.group("episode"), set()).add(match.group("camera"))
    assert by_ep == {"0000000": set(ROBODOJO_CAMERAS), "0000001": set(ROBODOJO_CAMERAS)}

    # Layout 0 (success, 3 steps -> 4 frames) sorts before layout 1 (fail, 2 steps -> 3 frames).
    frame_counts = {p.name: n for p, _, _, n in recorded}
    assert frame_counts["episode_0000000_cam_head_success.mp4"] == 4
    assert frame_counts["episode_0000000_cam_left_wrist_success.mp4"] == 4
    assert frame_counts["episode_0000000_cam_right_wrist_success.mp4"] == 4
    assert frame_counts["episode_0000001_cam_head_fail.mp4"] == 3
    assert frame_counts["episode_0000001_cam_left_wrist_fail.mp4"] == 3
    assert frame_counts["episode_0000001_cam_right_wrist_fail.mp4"] == 3

    result = json.loads(run.result_path.read_text(encoding="utf-8"))
    assert result["eval_time"] == 2
    assert result["success_rate"] == pytest.approx(0.5)
    assert result["score"] == pytest.approx(70.0)
    assert result["details"]["0"] == {
        "layout_id": 0,
        "success": True,
        "score": 1.0,
        "case_id": "fold_clothes__standard__g1__l0",
    }
    assert result["details"]["1"] == {
        "layout_id": 1,
        "success": False,
        "score": 0.4,
        "case_id": "fold_clothes__standard__g1__l1",
    }


def test_export_fails_loudly_on_corrupt_artifact_or_resolution_change(tmp_path: Path) -> None:
    run_root = tmp_path / "runs_bad"
    artifact_root = tmp_path / "artifacts_bad"
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_corrupt",
        task="push_T",
        eval_seed=0,
        layout_id=0,
        success=True,
        score=1.0,
        corrupt_last_frame=True,
    )

    def consume_encoder(frames, size, fps, output_path: Path) -> None:
        list(frames)

    with pytest.raises(RubricExportError, match="sha256 mismatch"):
        export_rubric_videos(
            run_root=run_root,
            artifact_root=artifact_root,
            output_root=tmp_path / "out_bad",
            encode_video=consume_encoder,
        )

    run_res = tmp_path / "runs_res"
    art_res = tmp_path / "artifacts_res"
    _write_episode(
        run_res,
        art_res,
        ep_name="ep_res",
        task="align_blocks",
        eval_seed=0,
        layout_id=0,
        success=True,
        score=1.0,
        frame_size=(8, 6),
        second_step_size=(10, 6),
    )
    with pytest.raises(RubricExportError, match="resolution changed"):
        export_rubric_videos(
            run_root=run_res,
            artifact_root=art_res,
            output_root=tmp_path / "out_res",
            encode_video=consume_encoder,
        )


def test_only_sim_success_and_unsafe_path_component_validation(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    artifact_root = tmp_path / "artifacts"
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_ok",
        task="organize_table",
        eval_seed=0,
        layout_id=0,
        success=True,
        score=1.0,
    )
    _write_episode(
        run_root,
        artifact_root,
        ep_name="ep_fail",
        task="organize_table",
        eval_seed=0,
        layout_id=1,
        success=False,
        score=0.25,
    )
    records = discover_episode_records(run_root, only_sim_success=True)
    assert len(records) == 1 and records[0].layout_id == 0
    assert len(VLM_RUBRIC_TASKS) == 11

    runs = export_rubric_videos(
        run_root=run_root,
        artifact_root=artifact_root,
        output_root=tmp_path / "out_only_succ",
        run_id="only-succ",
        only_sim_success=True,
        encode_video=_discarding_encoder,
    )
    assert len(runs) == 1
    run = runs[0]
    assert run.episode_count == 2
    assert [p.name for p in run.video_paths] == [
        "episode_0000000_cam_head_success.mp4",
        "episode_0000000_cam_left_wrist_success.mp4",
        "episode_0000000_cam_right_wrist_success.mp4",
    ]
    result = json.loads(run.result_path.read_text(encoding="utf-8"))
    assert result["eval_time"] == 2
    assert result["success_rate"] == pytest.approx(0.5)
    assert result["score"] == pytest.approx(62.5)
    assert set(result["details"]) == {"0", "1"}
    assert result["details"]["0"]["success"] is True
    assert result["details"]["1"]["success"] is False

    with pytest.raises(RubricExportError, match="unsafe policy_name"):
        export_rubric_videos(
            run_root=run_root,
            artifact_root=artifact_root,
            output_root=tmp_path / "out",
            policy_name="../escape",
        )


def test_only_counted_episodes_are_exported_and_a_moved_run_keeps_its_outcomes(
    tmp_path: Path,
) -> None:
    def episode(name: str, layout_id: int, success: bool, score: float, validity: str, **extra):
        _write_episode(
            tmp_path / "runs",
            tmp_path / "artifacts",
            ep_name=name,
            run_name="one_run",
            task="push_T",
            eval_seed=1,
            layout_id=layout_id,
            success=success,
            score=score,
            validity=validity,
            **extra,
        )

    episode("passed", 0, True, 1.0, "VALID")
    episode("failed", 1, False, 0.4, "VALID")
    # Stopped by a budget before native termination: outside Apollo's success rate.
    episode("censored", 2, False, 0.0, "EVIDENCE_INVALID")
    episode("unstable", 3, False, 0.0, "EVIDENCE_INVALID", unstable=True)

    # Each trace records the absolute native path of the time it ran.
    moved = tmp_path / "moved"
    (tmp_path / "runs").rename(moved)

    records = discover_episode_records(moved)
    assert [(r.layout_id, r.success, r.score) for r in records] == [(0, True, 1.0), (1, False, 0.4)]
    with_unstable = discover_episode_records(moved, include_unstable=True)
    assert [r.layout_id for r in with_unstable] == [0, 1, 3]

    # A counted episode without its native outcome is an error, not a guessed result.
    digest = hashlib.sha256(b"failed:robodojo").hexdigest()
    (moved / "one_run/run/native" / digest / "worker/evaluation_outcome.json").unlink()
    with pytest.raises(RubricExportError, match="evaluation_outcome.json"):
        discover_episode_records(moved)


def _discarding_encoder(frames, size, fps, output_path: Path) -> None:
    for _ in frames:
        pass
    output_path.write_bytes(b"FAKE_MP4")


def test_a_run_directory_is_written_once(tmp_path: Path) -> None:
    _write_episode(
        tmp_path / "runs",
        tmp_path / "artifacts",
        ep_name="ep",
        task="push_T",
        eval_seed=0,
        layout_id=0,
        success=True,
        score=1.0,
    )
    options = dict(
        run_root=tmp_path / "runs",
        artifact_root=tmp_path / "artifacts",
        output_root=tmp_path / "out",
        run_id="fixed",
        encode_video=_discarding_encoder,
    )
    export_rubric_videos(**options)
    # Videos of an earlier export would be read upstream as episodes of the next one.
    with pytest.raises(RubricExportError, match="not empty"):
        export_rubric_videos(**options)


def test_ffmpeg_that_exits_at_startup_reports_its_own_message(tmp_path: Path) -> None:
    stub = tmp_path / "ffmpeg"
    stub.write_text("#!/bin/sh\necho 'Unknown encoder libx264' >&2\nexit 1\n", encoding="utf-8")
    stub.chmod(0o755)
    # More than a pipe holds, so frames are still being sent when the process exits.
    frames = (bytes(640 * 480 * 3) for _ in range(4))
    with pytest.raises(RubricExportError, match="Unknown encoder libx264"):
        encode_mp4_ffmpeg(frames, (640, 480), 20.0, tmp_path / "out.mp4", ffmpeg_bin=str(stub))
    assert [path.name for path in tmp_path.iterdir()] == ["ffmpeg"]
