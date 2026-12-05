"""Export synchronized 3-view MP4 videos and ``_result.json`` for RoboDojo VLM Rubric audit.

Reads completed AlphaApollo RoboDojo episode traces (``episode.json`` plus
content-addressed PNG frames from ``ArtifactStore``) and writes the exact
directory layout, filename convention, and ``_result.json`` schema consumed by
RoboDojo v1.1 ``scripts/vlm_rubric.sh`` (``eval`` / ``judge`` / ``status``)::

    <output>/RoboDojo/<task>/<policy>/<config>/<eval_seed>_<info>/<run_id>/
        _result.json
        episode_0000000_cam_head_<success|fail>.mp4
        episode_0000000_cam_left_wrist_<success|fail>.mp4
        episode_0000000_cam_right_wrist_<success|fail>.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

# Maps AlphaApollo public camera roles to RoboDojo vlm_rubric camera suffixes.
ROLE_TO_ROBODOJO_CAMERA: dict[str, str] = {
    "fixed_camera": "head",
    "left_wrist_camera": "left_wrist",
    "right_wrist_camera": "right_wrist",
}
ROBODOJO_CAMERAS: tuple[str, ...] = ("head", "left_wrist", "right_wrist")

# The 11 process-dependent tasks configured in RoboDojo v1.1 src/vlm_rubric/rubrics.py.
VLM_RUBRIC_TASKS: frozenset[str] = frozenset(
    {
        "align_blocks",
        "fasten_screws",
        "fold_clothes",
        "fold_clothes_random",
        "organize_table",
        "pour_balls_into_vase",
        "push_T",
        "push_T_random",
        "put_bottles_into_dustbin",
        "sweep_blocks",
        "sweep_blocks_random",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class RubricExportError(RuntimeError):
    """Raised when episode traces, artifacts, or video encoding fail validation."""


@dataclass(frozen=True)
class EpisodeRecord:
    """Normalized metadata and synchronized 3-view frame hashes for one episode."""

    episode_path: Path
    task: str
    eval_seed: int
    layout_id: int
    rollout_index: int
    success: bool
    score: float
    case_id: str | None
    camera_digests: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ExportedRun:
    """Summary of one exported ``<task>/<eval_seed>`` VLM Rubric run directory."""

    task: str
    eval_seed: int
    run_dir: Path
    result_path: Path
    episode_count: int
    video_paths: tuple[Path, ...]


VideoEncoder = Callable[[Iterable[bytes], tuple[int, int], float, Path], None]


def _safe_component(value: str, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RubricExportError(f"{label} must be a string")
    if not value:
        if allow_empty:
            return ""
        raise RubricExportError(f"{label} must be non-empty")
    if value in {".", ".."} or not _SAFE_COMPONENT_RE.fullmatch(value):
        raise RubricExportError(f"unsafe {label} path component: {value!r}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RubricExportError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RubricExportError(f"expected JSON object in {path}")
    return data


def _find_native_outcome(
    episode_path: Path, episode_doc: Mapping[str, Any]
) -> dict[str, Any] | None:
    """This episode's ``worker/evaluation_outcome.json``.

    ``{}`` when the trace names no native output; ``None`` when it names one that is not there.
    """
    reset_info = (episode_doc.get("reset") or {}).get("info") or {}
    workers: list[Path] = []
    episode_id = reset_info.get("apollo_episode_id")
    if isinstance(episode_id, str) and episode_id:
        # The session writes <run>/native/<sha256(episode id)>/worker beside
        # <run>/episodes/<key>/episode.json, so a run that was moved still resolves here.
        digest = hashlib.sha256(episode_id.encode()).hexdigest()
        workers.append(episode_path.parent.parent.parent / "native" / digest / "worker")
    native_output = reset_info.get("native_output")
    if isinstance(native_output, str) and native_output:
        workers.append(Path(native_output))  # absolute path at run time
    for worker in workers:
        candidate = worker / "evaluation_outcome.json"
        if candidate.is_file():
            return _load_json(candidate)
    return None if workers else {}


def _extract_observation_cameras(observation: Mapping[str, Any], where: str) -> dict[str, str]:
    bmeta = observation.get("backend_metadata")
    if not isinstance(bmeta, Mapping):
        raise RubricExportError(f"{where} missing backend_metadata")
    roles = bmeta.get("artifact_roles")
    if not isinstance(roles, Mapping):
        raise RubricExportError(f"{where} missing backend_metadata.artifact_roles")
    extracted: dict[str, str] = {}
    for public_role, robodojo_cam in ROLE_TO_ROBODOJO_CAMERA.items():
        digest = roles.get(public_role)
        if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
            raise RubricExportError(f"{where} missing valid sha256 artifact for {public_role}")
        extracted[robodojo_cam] = digest
    return extracted


def _parse_episode(episode_path: Path, *, include_unstable: bool = False) -> EpisodeRecord | None:
    doc = _load_json(episode_path)
    reset = doc.get("reset")
    if not isinstance(reset, Mapping):
        return None
    reset_info = reset.get("info") or {}
    native_reset = reset_info.get("native_reset")
    task_doc = doc.get("task") or {}
    benchmark = task_doc.get("benchmark")
    if benchmark is not None and benchmark != "robodojo":
        return None
    if benchmark is None and not isinstance(native_reset, Mapping):
        return None

    reset_meta = (native_reset or {}).get("metadata") or {}
    eval_case = reset_meta.get("evaluation_case") or {}
    task_bmeta = task_doc.get("backend_metadata") or {}
    case_meta = task_bmeta.get("case") or {}

    task_name = (
        eval_case.get("runtime_task")
        or case_meta.get("runtime_task")
        or task_bmeta.get("native_task")
        or task_doc.get("task_name")
        or task_doc.get("name")
    )
    if not isinstance(task_name, str) or not task_name.strip():
        raise RubricExportError(f"cannot determine RoboDojo task name from {episode_path}")
    task_name = _safe_component(task_name.strip(), "task")

    # Apollo's verdict on the attempt. Traces without one (hand-built) are taken as counted.
    verdict = doc.get("result")
    validity = verdict.get("validity") if isinstance(verdict, Mapping) else None
    counted = validity in (None, "VALID")
    outcome = _find_native_outcome(episode_path, doc)
    if outcome is None:
        if counted:
            raise RubricExportError(
                f"native evaluation_outcome.json of {episode_path} not found; export from a "
                "run directory that still holds episodes/ and native/ together"
            )
        outcome = {}
    if (
        outcome.get("status") == "native_unstable_excluded"
        or outcome.get("native_unstable") is True
    ):
        if not include_unstable:
            return None
    elif not counted:
        # Censored or invalid attempts are outside the success rate; as exported failures
        # they would enlarge the denominators of _result.json.
        return None

    raw_seed = reset_meta.get(
        "eval_seed", eval_case.get("eval_seed", case_meta.get("eval_seed", 0))
    )
    raw_layout = outcome.get(
        "layout_id",
        reset_meta.get("layout_id", eval_case.get("layout_id", case_meta.get("layout_id", 0))),
    )
    raw_rollout = reset_meta.get(
        "rollout_index",
        eval_case.get("rollout_index", case_meta.get("rollout_index", raw_layout)),
    )
    try:
        eval_seed = int(raw_seed)
        layout_id = int(raw_layout)
        rollout_index = int(raw_rollout)
    except (TypeError, ValueError) as exc:
        raise RubricExportError(f"invalid seed/layout metadata in {episode_path}: {exc}") from exc

    # Authoritative success & tiered score in [0, 1].
    if "native_success" in outcome:
        success = bool(outcome["native_success"])
    else:
        status_doc = doc.get("status") or doc.get("final_status") or {}
        if "success" in status_doc and status_doc["success"] is not None:
            success = bool(status_doc["success"])
        else:
            result_path = episode_path.with_name("result.json")
            res_doc = _load_json(result_path) if result_path.is_file() else {}
            success = bool(res_doc.get("correct", False))

    raw_score = outcome.get("native_score")
    if raw_score is None:
        raw_score = outcome.get("score")
    if raw_score is None:
        actions = doc.get("actions") or []
        if actions:
            last_info = ((actions[-1] or {}).get("transition") or {}).get("info") or {}
            raw_score = last_info.get("native_score")
    score = 1.0 if success else (float(raw_score) if isinstance(raw_score, (int, float)) else 0.0)
    if not 0.0 <= score <= 1.0:
        raise RubricExportError(f"episode score {score} outside [0, 1] in {episode_path}")

    # Collect synchronized 3-view frame hashes: reset (step 0) + every executed transition.
    per_cam: dict[str, list[str]] = {cam: [] for cam in ROBODOJO_CAMERAS}
    reset_obs = reset.get("observation")
    if not isinstance(reset_obs, Mapping):
        raise RubricExportError(f"{episode_path} missing reset.observation")
    cams0 = _extract_observation_cameras(reset_obs, f"{episode_path}:reset")
    for cam in ROBODOJO_CAMERAS:
        per_cam[cam].append(cams0[cam])

    for step_idx, action_rec in enumerate(doc.get("actions") or (), start=1):
        trans = (action_rec or {}).get("transition") or {}
        obs = trans.get("observation")
        if not isinstance(obs, Mapping):
            raise RubricExportError(
                f"{episode_path}:step {step_idx} missing transition.observation"
            )
        cams = _extract_observation_cameras(obs, f"{episode_path}:step {step_idx}")
        for cam in ROBODOJO_CAMERAS:
            per_cam[cam].append(cams[cam])

    lengths = {len(per_cam[cam]) for cam in ROBODOJO_CAMERAS}
    if len(lengths) != 1 or next(iter(lengths)) == 0:
        raise RubricExportError(f"desynchronized or empty camera frames in {episode_path}")

    case_id = eval_case.get("case_id") or case_meta.get("case_id")
    return EpisodeRecord(
        episode_path=episode_path,
        task=task_name,
        eval_seed=eval_seed,
        layout_id=layout_id,
        rollout_index=rollout_index,
        success=success,
        score=score,
        case_id=str(case_id) if isinstance(case_id, str) and case_id else None,
        camera_digests={cam: tuple(per_cam[cam]) for cam in ROBODOJO_CAMERAS},
    )


def discover_episode_records(
    run_root: Path,
    *,
    tasks: set[str] | None = None,
    only_rubric_tasks: bool = False,
    only_sim_success: bool = False,
    include_unstable: bool = False,
) -> list[EpisodeRecord]:
    """Discover RoboDojo episodes under ``run_root`` and sort deterministically."""
    resolved = Path(run_root).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"run root not found: {run_root}")
    candidates = [resolved] if resolved.is_file() else sorted(resolved.rglob("episode.json"))
    records: list[EpisodeRecord] = []
    for path in candidates:
        record = _parse_episode(path, include_unstable=include_unstable)
        if record is None:
            continue
        if only_rubric_tasks and record.task not in VLM_RUBRIC_TASKS:
            continue
        if tasks and record.task not in tasks:
            continue
        if only_sim_success and not record.success:
            continue
        records.append(record)
    records.sort(
        key=lambda rec: (
            rec.task,
            rec.eval_seed,
            rec.layout_id,
            rec.rollout_index,
            rec.episode_path.as_posix(),
        )
    )
    return records


def _load_verified_rgb_frame(artifact_root: Path, digest: str) -> tuple[bytes, tuple[int, int]]:
    """Read and SHA-256 verify one PNG artifact, returning ``(rgb24_bytes, (width, height))``."""
    path = artifact_root / digest[:2] / digest
    if not path.is_file():
        raise RubricExportError(f"missing PNG artifact {digest} under {artifact_root}")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest:
        raise RubricExportError(f"corrupt PNG artifact {digest}: sha256 mismatch ({actual})")
    try:
        with Image.open(BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            size = rgb.size
            payload = rgb.tobytes()
    except Exception as exc:  # noqa: BLE001 - wrap Pillow decode errors cleanly
        raise RubricExportError(f"cannot decode PNG artifact {digest}: {exc}") from exc
    return payload, size


def encode_mp4_ffmpeg(
    frames: Iterable[bytes],
    size: tuple[int, int],
    fps: float,
    output_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> None:
    """Encode raw RGB24 frames into an H.264 MP4 via ffmpeg with atomic publish."""
    executable = shutil.which(ffmpeg_bin)
    if executable is None:
        raise RubricExportError(
            f"ffmpeg executable {ffmpeg_bin!r} not found on PATH; install ffmpeg or pass --ffmpeg"
        )
    width, height = size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.mp4")
    cmd = [
        executable,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        stopped_early = False
        try:
            for frame_bytes in frames:
                proc.stdin.write(frame_bytes)
            proc.stdin.close()
        except BrokenPipeError:
            # ffmpeg exited before it read every frame; its stderr says why.
            stopped_early = True
            try:
                proc.stdin.close()
            except OSError:
                pass
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        returncode = proc.wait()
        if returncode != 0 or stopped_early:
            raise RubricExportError(
                f"ffmpeg exited {returncode} for {output_path}: {stderr.strip()}"
            )
        os.replace(tmp_path, output_path)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def export_rubric_videos(
    *,
    run_root: Path,
    artifact_root: Path,
    output_root: Path,
    policy_name: str = "alphaapollo",
    config_name: str = "arx_x5",
    additional_info: str = "apollo",
    run_id: str | None = None,
    fps: float = 20.0,
    tasks: set[str] | None = None,
    only_rubric_tasks: bool = False,
    only_sim_success: bool = False,
    include_unstable: bool = False,
    ffmpeg_bin: str = "ffmpeg",
    encode_video: VideoEncoder | None = None,
) -> list[ExportedRun]:
    """Export discovered episodes into RoboDojo's ``vlm_rubric`` directory layout."""
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
        raise RubricExportError(f"fps must be positive, got {fps!r}")
    policy_comp = _safe_component(policy_name, "policy_name")
    config_comp = _safe_component(config_name, "config_name")
    info_comp = _safe_component(additional_info, "additional_info", allow_empty=True)
    resolved_run_id = _safe_component(
        run_id or datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S"),
        "run_id",
    )
    resolved_artifacts = Path(artifact_root).expanduser().resolve()
    if not resolved_artifacts.is_dir():
        raise FileNotFoundError(f"artifact root not found: {artifact_root}")
    resolved_output = Path(output_root).expanduser().resolve()

    records = discover_episode_records(
        run_root,
        tasks=tasks,
        only_rubric_tasks=only_rubric_tasks,
        only_sim_success=False,
        include_unstable=include_unstable,
    )
    if not records:
        return []

    encoder: VideoEncoder = (
        encode_video
        if encode_video is not None
        else (
            lambda frames, size, rate, out: encode_mp4_ffmpeg(
                frames, size, rate, out, ffmpeg_bin=ffmpeg_bin
            )
        )
    )

    grouped: dict[tuple[str, int], list[EpisodeRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.task, rec.eval_seed), []).append(rec)

    # Upstream reads every episode_* video in a run directory, so files left by an earlier
    # export would be judged as episodes of this one. Check all destinations before writing.
    destinations: dict[tuple[str, int], Path] = {}
    for task_name, eval_seed in sorted(grouped):
        seed_dir = f"{eval_seed}_{info_comp}" if info_comp else f"{eval_seed}_"
        dest_dir = (
            resolved_output
            / "RoboDojo"
            / task_name
            / policy_comp
            / config_comp
            / seed_dir
            / resolved_run_id
        )
        if dest_dir.is_dir() and any(dest_dir.iterdir()):
            raise RubricExportError(
                f"run directory {dest_dir} is not empty; choose another run id or remove it"
            )
        destinations[(task_name, eval_seed)] = dest_dir

    exported: list[ExportedRun] = []
    for (task_name, eval_seed), dest_dir in destinations.items():
        group = grouped[(task_name, eval_seed)]
        dest_dir.mkdir(parents=True, exist_ok=True)
        details: dict[str, dict[str, Any]] = {}
        video_paths: list[Path] = []
        success_count = 0
        total_score = 0.0

        for idx, rec in enumerate(group):
            if not only_sim_success or rec.success:
                tag = "success" if rec.success else "fail"
                for cam in ROBODOJO_CAMERAS:
                    digests = rec.camera_digests[cam]
                    first_bytes, size = _load_verified_rgb_frame(resolved_artifacts, digests[0])

                    def _iter_frames(
                        first: bytes = first_bytes,
                        expected_size: tuple[int, int] = size,
                        rest: tuple[str, ...] = digests[1:],
                        camera_name: str = cam,
                    ) -> Iterable[bytes]:
                        yield first
                        for digest in rest:
                            payload, frame_size = _load_verified_rgb_frame(
                                resolved_artifacts, digest
                            )
                            if frame_size != expected_size:
                                raise RubricExportError(
                                    f"resolution changed mid-episode for {camera_name}: "
                                    f"{frame_size} != {expected_size}"
                                )
                            yield payload

                    video_path = dest_dir / f"episode_{idx:07d}_cam_{cam}_{tag}.mp4"
                    encoder(_iter_frames(), size, float(fps), video_path)
                    video_paths.append(video_path)

            entry: dict[str, Any] = {
                "layout_id": rec.layout_id,
                "success": rec.success,
                "score": rec.score,
            }
            if rec.case_id is not None:
                entry["case_id"] = rec.case_id
            details[str(idx)] = entry
            if rec.success:
                success_count += 1
            total_score += rec.score

        count = len(group)
        result_payload = {
            "success_rate": success_count / count if count else 0.0,
            "score": (total_score / count * 100.0) if count else 0.0,
            "eval_time": count,
            "details": details,
        }
        result_path = dest_dir / "_result.json"
        _atomic_write_json(result_path, result_payload)
        exported.append(
            ExportedRun(
                task=task_name,
                eval_seed=eval_seed,
                run_dir=dest_dir,
                result_path=result_path,
                episode_count=count,
                video_paths=tuple(video_paths),
            )
        )
    return exported


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", required=True, help="AlphaApollo run or episode root directory"
    )
    parser.add_argument(
        "--artifact-root",
        required=True,
        help="ArtifactStore root holding content-addressed episode PNG frames",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination RoboDojo eval_result root for scripts/vlm_rubric.sh",
    )
    parser.add_argument("--policy", default="alphaapollo", help="Policy directory name")
    parser.add_argument("--config", default="arx_x5", help="Embodiment/config directory name")
    parser.add_argument(
        "--additional-info",
        default="apollo",
        help="Suffix in RoboDojo <eval_seed>_<additional_info> directory",
    )
    parser.add_argument("--run-id", default=None, help="Timestamp/run_id folder name")
    parser.add_argument("--fps", type=float, default=20.0, help="Output MP4 frame rate")
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Export only the named RoboDojo task (repeatable)",
    )
    parser.add_argument(
        "--only-rubric-tasks",
        action="store_true",
        help="Export only the 11 tasks configured in RoboDojo v1.1 src/vlm_rubric/rubrics.py",
    )
    parser.add_argument(
        "--only-sim-success",
        action="store_true",
        help=(
            "Encode MP4 videos only for episodes with native simulator success while keeping "
            "all counted episodes in _result.json (matches RoboDojo vlm_rubric_eval.py)"
        ),
    )
    parser.add_argument(
        "--include-unstable",
        action="store_true",
        help="Include episodes flagged native_unstable_excluded",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable name or path")
    args = parser.parse_args(argv)
    runs = export_rubric_videos(
        run_root=Path(args.run_dir),
        artifact_root=Path(args.artifact_root),
        output_root=Path(args.output),
        policy_name=args.policy,
        config_name=args.config,
        additional_info=args.additional_info,
        run_id=args.run_id,
        fps=args.fps,
        tasks=set(args.task) if args.task else None,
        only_rubric_tasks=args.only_rubric_tasks,
        only_sim_success=args.only_sim_success,
        include_unstable=args.include_unstable,
        ffmpeg_bin=args.ffmpeg,
    )
    summary = [
        {
            "task": run.task,
            "eval_seed": run.eval_seed,
            "run_dir": str(run.run_dir),
            "result_path": str(run.result_path),
            "episode_count": run.episode_count,
            "video_count": len(run.video_paths),
        }
        for run in runs
    ]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
