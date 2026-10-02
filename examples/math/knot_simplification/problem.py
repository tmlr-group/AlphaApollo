"""Strict task data and trusted certificate replay for knot simplification."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.common.execution.tools.math import KnotState
from alphaapollo.common.execution.tools.math.regina import validate_move

SCHEMA_VERSION = 1
MAX_SUBMISSION_BYTES = 512 * 1024


class KnotSubmissionError(ValueError):
    """A task instance or Agent submission violates the closed contract."""


class ReginaReplayClient(Protocol):
    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class KnotTask:
    instance_id: str
    statement: str
    initial_state: KnotState
    max_certificate_length: int
    max_temporary_crossing_increase: int


@dataclass(frozen=True, slots=True)
class CertificateStep:
    move: Mapping[str, int | str]
    before_digest: str
    after_digest: str
    after_state: KnotState


@dataclass(frozen=True, slots=True)
class KnotSubmission:
    instance_id: str
    base_digest: str
    final_state: KnotState
    certificate: tuple[CertificateStep, ...]
    strategy: str


@dataclass(frozen=True, slots=True)
class ReplayResult:
    submission: KnotSubmission
    states: tuple[KnotState, ...]
    diagnostics: tuple[Mapping[str, Any], ...]
    regina_version: str
    peak_crossings: int


def load_task(path: Path) -> KnotTask:
    payload = _read_json(path, maximum_bytes=MAX_SUBMISSION_BYTES, name="task")
    required = {
        "schema_version",
        "instance_id",
        "statement",
        "initial_state",
        "max_certificate_length",
        "max_temporary_crossing_increase",
    }
    _require_exact_fields(payload, required, "task")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise KnotSubmissionError("unsupported knot task schema_version")
    instance_id = _non_empty_string(payload["instance_id"], "task.instance_id")
    statement = _non_empty_string(payload["statement"], "task.statement")
    maximum = _bounded_int(
        payload["max_certificate_length"],
        "task.max_certificate_length",
        minimum=1,
        maximum=256,
    )
    temporary = _bounded_int(
        payload["max_temporary_crossing_increase"],
        "task.max_temporary_crossing_increase",
        minimum=0,
        maximum=32,
    )
    try:
        state = KnotState.from_mapping(payload["initial_state"])
    except ValueError as exc:
        raise KnotSubmissionError(f"invalid task.initial_state: {exc}") from exc
    if state.component_count < 1:
        raise KnotSubmissionError("task.initial_state must contain a link component")
    return KnotTask(instance_id, statement, state, maximum, temporary)


def load_submission(path: Path, task: KnotTask) -> KnotSubmission:
    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise KnotSubmissionError(f"could not read submission: {exc}") from exc
    return parse_submission(encoded, task)


def parse_submission(value: str | bytes, task: KnotTask) -> KnotSubmission:
    payload = _parse_submission_json(value)
    required = {
        "schema_version",
        "instance_id",
        "base_digest",
        "final_state",
        "certificate",
        "strategy",
    }
    _require_exact_fields(payload, required, "submission")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise KnotSubmissionError("unsupported submission schema_version")
    if payload["instance_id"] != task.instance_id:
        raise KnotSubmissionError("submission.instance_id does not match the trusted task")
    base_digest = _digest(payload["base_digest"], "submission.base_digest")
    strategy = _non_empty_string(payload["strategy"], "submission.strategy")
    try:
        final_state = KnotState.from_mapping(payload["final_state"])
    except ValueError as exc:
        raise KnotSubmissionError(f"invalid submission.final_state: {exc}") from exc
    raw_certificate = payload["certificate"]
    if not isinstance(raw_certificate, list) or not raw_certificate:
        raise KnotSubmissionError("submission.certificate must be a non-empty array")
    if len(raw_certificate) > task.max_certificate_length:
        raise KnotSubmissionError(
            "submission.certificate exceeds the trusted maximum length "
            f"{task.max_certificate_length}"
        )
    certificate: list[CertificateStep] = []
    fields = {"move", "before_digest", "after_digest", "after_state"}
    for index, raw_step in enumerate(raw_certificate):
        where = f"submission.certificate[{index}]"
        _require_exact_fields(raw_step, fields, where)
        try:
            move = validate_move(raw_step["move"])
            after_state = KnotState.from_mapping(raw_step["after_state"])
        except ValueError as exc:
            raise KnotSubmissionError(f"invalid {where}: {exc}") from exc
        certificate.append(
            CertificateStep(
                move=move,
                before_digest=_digest(raw_step["before_digest"], f"{where}.before_digest"),
                after_digest=_digest(raw_step["after_digest"], f"{where}.after_digest"),
                after_state=after_state,
            )
        )
    return KnotSubmission(
        instance_id=task.instance_id,
        base_digest=base_digest,
        final_state=final_state,
        certificate=tuple(certificate),
        strategy=strategy,
    )


def replay_submission(
    submission: KnotSubmission,
    *,
    task: KnotTask,
    incumbent: KnotState,
    client: ReginaReplayClient,
    timeout_s: float,
) -> ReplayResult:
    """Replay every Agent-authored move from the trusted retained incumbent."""

    if submission.base_digest != incumbent.digest:
        raise KnotSubmissionError("submission.base_digest is not the retained incumbent")
    current = incumbent
    states = [current]
    diagnostics: list[Mapping[str, Any]] = []
    peak = current.crossing_count
    deadline = time.monotonic() + timeout_s
    initial_diagnostics, regina_version = inspect_state(
        incumbent,
        client=client,
        timeout_s=max(0.001, deadline - time.monotonic()),
    )
    diagnostics.append(initial_diagnostics)
    for index, step in enumerate(submission.certificate):
        where = f"certificate[{index}]"
        if step.before_digest != current.digest:
            raise KnotSubmissionError(f"{where}.before_digest does not match replay state")
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise KnotSubmissionError("certificate replay exceeded its total timeout")
        result = client.invoke(
            {
                "action": "apply",
                "state": current.to_dict(),
                "move": dict(step.move),
                "max_temporary_crossing_increase": task.max_temporary_crossing_increase,
            },
            timeout_s=remaining_s,
        )
        try:
            replayed = KnotState.from_mapping(result["after_state"])
        except (KeyError, ValueError) as exc:
            raise KnotSubmissionError(f"trusted Regina returned invalid {where} state") from exc
        if _input_state_digest(result) != current.digest:
            raise KnotSubmissionError(f"trusted Regina returned the wrong {where} input digest")
        version = _regina_version(result)
        if version != regina_version:
            raise KnotSubmissionError("trusted Regina version changed during certificate replay")
        if step.after_digest != replayed.digest or step.after_state != replayed:
            raise KnotSubmissionError(f"{where} does not match trusted Regina replay")
        if replayed.component_count != incumbent.component_count:
            raise KnotSubmissionError(f"{where} changed the number of link components")
        peak = max(peak, replayed.crossing_count)
        if peak > incumbent.crossing_count + task.max_temporary_crossing_increase:
            raise KnotSubmissionError(f"{where} exceeds the temporary crossing-height bound")
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise KnotSubmissionError("certificate replay exceeded its total timeout")
        after_diagnostics, inspected_version = inspect_state(
            replayed,
            client=client,
            timeout_s=remaining_s,
        )
        if inspected_version != regina_version:
            raise KnotSubmissionError("trusted Regina version changed during certificate replay")
        current = replayed
        states.append(current)
        diagnostics.append(after_diagnostics)
    if submission.final_state != current:
        raise KnotSubmissionError("submission.final_state does not match certificate replay")
    return ReplayResult(submission, tuple(states), tuple(diagnostics), regina_version, peak)


def inspect_state(
    state: KnotState,
    *,
    client: ReginaReplayClient,
    timeout_s: float,
) -> tuple[Mapping[str, Any], str]:
    result = client.invoke(
        {"action": "inspect", "state": state.to_dict()},
        timeout_s=timeout_s,
    )
    if _input_state_digest(result) != state.digest:
        raise KnotSubmissionError("trusted Regina returned the wrong inspect input digest")
    try:
        inspected = KnotState.from_mapping(result["state"])
    except (KeyError, ValueError) as exc:
        raise KnotSubmissionError("trusted Regina returned an invalid inspected state") from exc
    if inspected != state:
        raise KnotSubmissionError("trusted Regina inspect changed the supplied state")
    return _diagnostics(result.get("diagnostics"), "inspect diagnostics"), _regina_version(result)


def _regina_version(result: Mapping[str, Any]) -> str:
    version = result.get("regina_version")
    if not isinstance(version, str) or not version:
        raise KnotSubmissionError("trusted Regina omitted its version")
    return version


def _input_state_digest(result: Mapping[str, Any]) -> object:
    """Recover the supplied-state digest without weakening the full request digest."""

    if "input_state_digest" in result:
        return result["input_state_digest"]
    receipt = result.get("receipt")
    if isinstance(receipt, Mapping):
        return receipt.get("before_digest")
    state = result.get("state")
    if isinstance(state, Mapping):
        return state.get("digest")
    # Compatibility for evidence emitted before input_digest covered the full
    # action payload rather than only the supplied state.
    return result.get("input_digest")


def _diagnostics(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise KnotSubmissionError(f"trusted Regina omitted {where}")
    raw = dict(value)
    if set(raw) != {"pd_ambiguous", "oriented_gauss"}:
        raise KnotSubmissionError(f"trusted Regina returned invalid {where}")
    if not isinstance(raw["pd_ambiguous"], bool):
        raise KnotSubmissionError(f"trusted Regina returned invalid {where}.pd_ambiguous")
    gauss = raw["oriented_gauss"]
    if gauss is not None and (
        not isinstance(gauss, list) or any(not isinstance(token, str) for token in gauss)
    ):
        raise KnotSubmissionError(f"trusted Regina returned invalid {where}.oriented_gauss")
    return raw


def submission_template(task: KnotTask, incumbent: KnotState) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "instance_id": task.instance_id,
        "base_digest": incumbent.digest,
        "final_state": incumbent.to_dict(),
        "certificate": [],
        "strategy": "replace with a concise description of the attempted move sequence",
    }


def task_payload(task: KnotTask) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "instance_id": task.instance_id,
        "statement": task.statement,
        "initial_state": task.initial_state.to_dict(),
        "max_certificate_length": task.max_certificate_length,
        "max_temporary_crossing_increase": task.max_temporary_crossing_increase,
    }


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.KNOT_SIMPLIFICATION_RUN={encoded};\n", encoding="utf-8")


def _read_json(path: Path, *, maximum_bytes: int, name: str) -> dict[str, Any]:
    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise KnotSubmissionError(f"could not read {name}: {exc}") from exc
    return _parse_json(encoded, maximum_bytes=maximum_bytes, name=name)


def _parse_json(value: str | bytes, *, maximum_bytes: int, name: str) -> dict[str, Any]:
    encoded = value.encode("utf-8") if isinstance(value, str) else value
    if not isinstance(encoded, bytes):
        raise KnotSubmissionError(f"{name} must be UTF-8 JSON text")
    if len(encoded) > maximum_bytes:
        raise KnotSubmissionError(f"{name} exceeds {maximum_bytes} bytes")
    try:
        value = json.loads(
            encoded,
            parse_constant=lambda token: (_ for _ in ()).throw(
                KnotSubmissionError(f"{name} contains non-finite number {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise KnotSubmissionError(f"could not parse {name} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise KnotSubmissionError(f"{name} must be one JSON object")
    return value


def _parse_submission_json(value: str | bytes) -> dict[str, Any]:
    """Extract one trailing model submission before applying the strict schema."""

    encoded = value.encode("utf-8") if isinstance(value, str) else value
    if not isinstance(encoded, bytes):
        raise KnotSubmissionError("submission must be UTF-8 JSON text")
    if len(encoded) > MAX_SUBMISSION_BYTES:
        raise KnotSubmissionError(f"submission exceeds {MAX_SUBMISSION_BYTES} bytes")
    try:
        text = encoded.decode("utf-8").rstrip()
    except UnicodeDecodeError as exc:
        raise KnotSubmissionError("submission must be UTF-8 JSON text") from exc
    if text.endswith("```"):
        text = text[:-3].rstrip()
    decoder = json.JSONDecoder(
        parse_constant=lambda token: (_ for _ in ()).throw(
            KnotSubmissionError(f"submission contains non-finite number {token}")
        )
    )
    start = _trailing_json_object_start(text)
    if start is None:
        raise KnotSubmissionError("could not parse one trailing submission JSON object")
    try:
        payload, consumed = decoder.raw_decode(text, start)
    except KnotSubmissionError:
        raise
    except RecursionError as exc:
        raise KnotSubmissionError("submission JSON nesting is too deep") from exc
    except ValueError as exc:
        raise KnotSubmissionError("could not parse one trailing submission JSON object") from exc
    if consumed != len(text) or not isinstance(payload, dict):
        raise KnotSubmissionError("could not parse one trailing submission JSON object")
    return payload


def _trailing_json_object_start(text: str) -> int | None:
    """Find the opening brace paired with the final byte in one linear scan.

    Searching every ``{`` with ``raw_decode`` is quadratic and an arbitrary
    candidate cap rejects valid long certificates. Walking backwards from the
    required trailing ``}`` finds exactly one candidate while respecting JSON
    string escapes; the JSON decoder remains the authority on syntax.
    """

    if not text.endswith("}"):
        return None
    depth = 0
    in_string = False
    for index in range(len(text) - 1, -1, -1):
        character = text[index]
        if character == '"':
            backslashes = 0
            cursor = index - 1
            while cursor >= 0 and text[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2 == 0:
                in_string = not in_string
            continue
        if in_string:
            continue
        if character in "}]":
            depth += 1
        elif character in "[{":
            depth -= 1
            if depth == 0:
                return index if character == "{" else None
            if depth < 0:
                return None
    return None


def _require_exact_fields(value: object, fields: set[str], where: str) -> None:
    if not isinstance(value, dict) or set(value) != fields:
        raise KnotSubmissionError(f"{where} fields must be exactly {sorted(fields)}")


def _non_empty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KnotSubmissionError(f"{where} must be a non-empty string")
    return value.strip()


def _digest(value: object, where: str) -> str:
    text = _non_empty_string(value, where)
    if len(text) != 71 or not text.startswith("sha256:"):
        raise KnotSubmissionError(f"{where} must be a sha256 digest")
    try:
        int(text[7:], 16)
    except ValueError as exc:
        raise KnotSubmissionError(f"{where} must be a sha256 digest") from exc
    return text


def _bounded_int(value: object, where: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise KnotSubmissionError(f"{where} must be an integer in [{minimum}, {maximum}]")
    return value
