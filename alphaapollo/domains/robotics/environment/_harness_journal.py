"""Write an episode's public record into its workspace as the episode runs.

Everything written here is something the model already received: the task
text, the formatted tool response and the camera frames as projected for the
planner. Nothing private (scores, success, simulator state) is read, so the
workspace cannot become a side channel.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.environment.projection import load_observation_image_blocks
from alphaapollo.tool_execution.tools.episode_workspace import WORKSPACE_TOOL_IDS

logger = logging.getLogger(__name__)

_MAX_RESULT_CHARS = 8000
# Receipt fields are bounded in UTF-8 bytes so one receipt always fits a 16 KiB
# jsonl line, whatever the language of the text.
_MAX_ARGS_BYTES = 4 * 1024
_MAX_RESULT_BYTES = 8 * 1024
_MAX_SUMMARY_BYTES = 256 * 1024
_CAMERA = re.compile(r"[^a-z0-9_.-]+")
_CALL_DIR = re.compile(r"call_\d+")
# Distinct error kinds kept in evidence; repeats only raise a count.
_MAX_ERROR_KINDS = 32
_EXTENSIONS = {"image/jpeg": "jpg", "image/png": "png"}
# Public geometry reference fields of a measured locate result kept in entities.jsonl.
_ENTITY_FIELDS = ("ref_id", "frame", "point_m", "uncertainty_m", "cameras", "method", "issued_step")


def public_payload(observation_text: object) -> dict[str, Any]:
    """Decode the JSON body of a model-visible tool response."""

    if not isinstance(observation_text, str):
        return {}
    text = observation_text.strip()
    for prefix, suffix in (("<tool_response>", "</tool_response>"),):
        if text.startswith(prefix) and text.endswith(suffix):
            text = text[len(prefix) : -len(suffix)].strip()
    try:
        value = json.loads(text)
    except ValueError:
        return {"text": text[:_MAX_RESULT_CHARS]}
    return value if isinstance(value, dict) else {"value": value}


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode())


def _bounded(value: Any, limit: int = _MAX_RESULT_BYTES) -> Any:
    """Return ``value``, or a marked prefix of its JSON, within ``limit`` bytes as JSON."""

    if _json_bytes(value) <= limit:
        return value
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    # The prefix is escaped again when stored, so measure it as stored.
    text, budget = encoded, limit - 64
    while (size := _json_bytes(text)) > budget:
        text = text[: min(len(text) - 1, len(text) * budget // size)]
    return {"truncated": True, "bytes": len(encoded.encode()), "text": text}


def _receipt_result(tool: object, result: Any) -> Any:
    """Workspace text is already in the workspace; record its digest, not a copy."""

    inner = result.get("result") if isinstance(result, dict) else None
    text = inner.get("text") if isinstance(inner, dict) else None
    if tool not in WORKSPACE_TOOL_IDS or not isinstance(text, str):
        return _bounded(result)
    data = text.encode("utf-8")
    digest = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return _bounded({**result, "result": digest})


def _frames(
    observation: Any, blocks: tuple[Mapping[str, Any], ...]
) -> list[tuple[str, str, bytes]]:
    """Pair each projected image block with its camera, in view order."""

    images = [block for block in blocks if block.get("type") == "image_url"]
    frames = []
    for view, block in zip(observation.rgb_views, images, strict=False):
        header, _, data = block["image_url"]["url"].partition(",")
        media = header.removeprefix("data:").removesuffix(";base64")
        name = _CAMERA.sub("_", str(view.name).lower()).strip("_.") or "camera"
        frames.append((name, media, base64.b64decode(data)))
    return frames


class HarnessJournal:
    """Fixed-layout writes for one RobotEnvironment; failures never end the episode."""

    def __init__(
        self,
        workspace: Any,
        *,
        load_artifact: Callable[[Any], bytes] | None,
        image_frame: str,
        image_pointers: bool = False,
    ) -> None:
        self._workspace = workspace
        self._load_artifact = load_artifact
        self._image_frame = image_frame
        self._image_pointers = image_pointers
        # Frame files written by the latest start/turn, until the Environment takes them.
        self._new_frames: list[str] = []
        self._last_obs: str | None = None
        # Error text -> occurrences. A full receipts file fails on every later
        # call, so repeats are counted rather than listed or logged again.
        self._errors: dict[str, int] = {}

    @property
    def errors(self) -> list[dict[str, Any]]:
        """Distinct write failures with their counts; empty when the record is complete."""

        return [{"error": error, "count": count} for error, count in self._errors.items()]

    def start(
        self,
        *,
        instruction: str,
        payload: Mapping[str, Any],
        observation: Any,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self._new_frames = []
        self._guard(self._start, instruction, payload, observation, context)

    def turn(self, evidence: Mapping[str, Any], transition: Any, observation: Any) -> None:
        self._new_frames = []
        self._guard(self._turn, evidence, transition, observation)

    def take_image_pointer(self) -> dict[str, str] | None:
        """A text block naming the frames the last start/turn wrote, at most once.

        The Environment places it before those frames. When the runtime later
        drops the images from its context, this text stays, so the model can
        still read the frames from the workspace. Only files actually written
        are named; ``None`` when pointers are off or no frame was written.
        """

        frames, self._new_frames = self._new_frames, []
        if not self._image_pointers or not frames:
            return None
        return {"type": "text", "text": f"These camera frames are saved as {', '.join(frames)}."}

    def report_incomplete(self) -> None:
        """Log once, at the end of the episode, that the record has gaps."""

        if self._errors:
            logger.warning(
                "episode workspace record is incomplete (%d write failures): %s",
                sum(self._errors.values()),
                "; ".join(f"{error} x{count}" for error, count in self._errors.items()),
            )

    def summary(self, text: str) -> bool:
        if not isinstance(text, str) or not text.strip():
            return False
        return self._guard(self._put_summary, text) is not None

    def image_blocks(self, request: Any) -> tuple[Mapping[str, Any], ...] | None:
        """Images for a workspace call: only an image it read, never the frames again.

        A workspace call moves nothing, so re-attaching the unchanged camera
        frames would only repeat them and push earlier frames out of the
        planner's image history. ``None`` leaves other tools unchanged.
        """

        if request.tool_id not in WORKSPACE_TOOL_IDS:
            return None
        attached = self._workspace.take_image(request.call_id)
        if attached is None:
            return ()
        media, data = attached
        return (
            {"type": "text", "text": "workspace image"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media};base64,{base64.b64encode(data).decode()}"},
            },
        )

    def export(self, destination: Path) -> str | None:
        return self._guard(self._workspace.export, destination)

    # -- writers ---------------------------------------------------------
    def _start(
        self,
        instruction: str,
        payload: Mapping[str, Any],
        observation: Any,
        context: Mapping[str, Any] | None,
    ) -> None:
        text = f"## Task\n\n{instruction.strip()}\n"
        if context:
            # The prompt layers sent with the first observation (robot card, task
            # requirements, skills), kept so they can be read again after compaction.
            layers = json.dumps(context, ensure_ascii=False, indent=2, sort_keys=True)
            text += f"\n## Prompt layers\n\n```json\n{layers}\n```\n"
        self._workspace.put("CONTEXT.md", text.encode())
        self._write_observation(0, 0, payload, observation)

    def _turn(self, evidence: Mapping[str, Any], transition: Any, observation: Any) -> None:
        sequence = evidence.get("request_sequence")
        if not isinstance(sequence, int):
            return  # Prose and malformed turns have no tool call to record.
        payload = public_payload(transition.observation)
        before, after = evidence.get("episode_steps_before"), evidence.get("episode_steps_after")
        obs_before, obs_after = self._last_obs, None
        moved = isinstance(before, int) and isinstance(after, int) and after > before
        if moved:
            # The stored frames no longer show the scene; until new ones are
            # written, later receipts and entities point at no frames.
            self._last_obs = None
        if moved and observation is not None and not transition.done:
            # A failed frame write must not also lose this call's receipt.
            try:
                obs_after = self._write_observation(sequence, after, payload, observation)
            except Exception as exc:  # noqa: BLE001 - the workspace is an auxiliary record
                self._record_error(exc)
        request = evidence.get("request", {})
        scope = evidence.get("scope")
        self._workspace.append(
            "receipts.jsonl",
            {
                "seq": sequence,
                "sim_step": after,
                "call_id": request.get("call_id"),
                "tool": request.get("tool_id"),
                "args": _bounded(request.get("arguments", {}), _MAX_ARGS_BYTES),
                "disposition": evidence.get("disposition"),
                "result": _receipt_result(request.get("tool_id"), payload.get("tool", payload)),
                **self._shell_receipt(request),
                "done": bool(transition.done),
                "obs_before": obs_before,
                "obs_after": obs_after,
                # Present only for an action a program relayed (robot module).
                **(
                    {"origin": scope["origin"]}
                    if isinstance(scope, Mapping) and "origin" in scope
                    else {}
                ),
            },
        )
        try:
            self._record_entity(sequence, after, request, payload)
        except Exception as exc:  # noqa: BLE001 - the receipt is already written
            self._record_error(exc)

    def _shell_receipt(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """For a ``bash`` call: exit code, time and output sizes before and after truncation."""

        take = getattr(self._workspace, "take_shell_receipt", None)
        receipt = (
            take(request.get("call_id")) if request.get("tool_id") == "bash" and take else None
        )
        return {} if receipt is None else {"shell": receipt}

    def _record_entity(
        self, sequence: int, sim_step: Any, request: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> None:
        """One registry line per measured locate result, as the model received it."""

        if request.get("tool_id") != "locate":
            return
        tool = payload.get("tool")
        result = tool.get("result") if isinstance(tool, Mapping) else None
        if not isinstance(result, Mapping) or result.get("status") != "measured":
            return
        reference = result.get("reference")
        if not isinstance(reference, Mapping):
            return
        entry = {
            "seq": sequence,
            "sim_step": sim_step,
            "call_id": request.get("call_id"),
            "query": result.get("query"),
            # locate moves nothing, so the latest frames are the ones it measured.
            "obs": self._last_obs,
        }
        entry.update({key: reference[key] for key in _ENTITY_FIELDS if key in reference})
        self._workspace.append("entities.jsonl", entry)

    def _put_summary(self, text: str) -> None:
        # A lone surrogate from the runtime becomes "?" instead of failing the
        # write, and the byte cut never splits a character.
        data = text.encode("utf-8", "replace")[:_MAX_SUMMARY_BYTES]
        self._workspace.put("summary.md", data.decode("utf-8", "ignore").encode("utf-8"))

    def _write_observation(
        self, sequence: int, sim_step: Any, payload: Mapping[str, Any], observation: Any
    ) -> str | None:
        if self._load_artifact is None or not getattr(observation, "rgb_views", None):
            return None
        directory = f"obs/call_{sequence:04d}"
        files = []
        blocks = load_observation_image_blocks(
            observation, self._load_artifact, image_frame=self._image_frame
        )
        for camera, media, data in _frames(observation, blocks):
            name = f"{camera}.{_EXTENSIONS.get(media, 'png')}"
            try:
                self._workspace.put(f"{directory}/{name}", data)
            except Exception as exc:  # noqa: BLE001 - keep the other cameras
                self._record_error(exc)
                continue
            files.append(name)
        # Exactly the observation fields the model received with this step.
        # The prompt layers of the first observation are kept in CONTEXT.md.
        state = {
            key: value for key, value in payload.items() if key not in ("tool", "prompt_layers")
        }
        self._workspace.put(
            f"{directory}/state.json",
            json.dumps(_bounded(state), ensure_ascii=False, sort_keys=True).encode(),
        )
        files.append("state.json")
        self._workspace.append(
            "obs/index.jsonl",
            {"seq": sequence, "sim_step": sim_step, "dir": directory, "files": files},
        )
        self._last_obs = directory
        self._new_frames = [f"{directory}/{name}" for name in files if name != "state.json"]
        return directory

    def _guard(self, function: Callable[..., Any], *args: Any) -> Any:
        try:
            result = function(*args)
        except Exception as exc:  # noqa: BLE001 - the workspace is an auxiliary record
            self._record_error(exc)
            return None
        return True if result is None else result

    def _record_error(self, exc: Exception) -> None:
        # Per-call paths differ only in N; count them as one kind of failure.
        error = _CALL_DIR.sub("call_N", f"{type(exc).__name__}: {exc}")[:500]
        if error not in self._errors and len(self._errors) >= _MAX_ERROR_KINDS:
            error = "further distinct harness write failures"
        first = error not in self._errors
        self._errors[error] = self._errors.get(error, 0) + 1
        if first:
            logger.exception("episode workspace write failed; repeats are only counted")
