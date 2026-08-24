"""Compact deterministic extraction for verified result and failure entries."""

from __future__ import annotations

import re

from alphaapollo.common.grader import extract_boxed_answer

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_EXTRACT_CAP = 500
_INTERMEDIATE_CAP = 3
_SIGNATURE_CAP = 240
_SPACE_RE = re.compile(r"\s+")
_INTERMEDIATE_MARKERS = (
    "therefore",
    "hence",
    "thus",
    "so ",
    "implies",
    "we get",
    "we have",
    "it follows",
    "mod ",
    "gcd",
    "lcm",
)
_FAILURE_MARKERS = (
    "error",
    "exception",
    "failed",
    "failure",
    "assert",
    "invalid",
    "timeout",
    "no solution",
    "contradiction",
)


def extract_memory_content(
    completion: str,
    *,
    is_solve: bool,
    failure_feedback: str = "",
) -> str:
    """Extract one replayable entry without an LLM distillation call."""

    region = _visible_region(completion)
    lines = [compact for raw in region.splitlines() if (compact := _SPACE_RE.sub(" ", raw).strip())]
    boxed = extract_boxed_answer(region)
    if is_solve:
        return _extract_result(lines, boxed)
    return _extract_failure(lines, boxed, failure_feedback=failure_feedback)


def _visible_region(completion: str) -> str:
    region = str(completion).rsplit(_THINK_CLOSE, 1)[-1]
    think_open = region.find(_THINK_OPEN)
    if think_open != -1:
        region = region[:think_open]
    return region.strip() or "(empty completion)"


def _extract_result(lines: list[str], boxed: str | None) -> str:
    final_line = next(
        (line for line in reversed(lines) if extract_boxed_answer(line) is not None),
        "",
    )
    intermediate: list[str] = []
    for line in lines:
        lowered = line.casefold()
        if line != final_line and (
            "=" in line or any(marker in lowered for marker in _INTERMEDIATE_MARKERS)
        ):
            if line not in intermediate:
                intermediate.append(line)
        if len(intermediate) >= _INTERMEDIATE_CAP:
            break
    records = [f"verified answer: {boxed}" if boxed else "verified result:"]
    records.extend(f"verified intermediate: {line}" for line in intermediate)
    if final_line:
        records.append(final_line)
    elif lines:
        records.append("\n".join(lines[-min(3, len(lines)) :]))
    return "\n".join(records)[:_EXTRACT_CAP]


def _extract_failure(
    lines: list[str],
    boxed: str | None,
    *,
    failure_feedback: str,
) -> str:
    feedback = _SPACE_RE.sub(" ", str(failure_feedback)).strip()[:_SIGNATURE_CAP]
    completion_signature = next(
        (line for line in lines if any(marker in line.casefold() for marker in _FAILURE_MARKERS)),
        "",
    )
    records = [f"failed candidate: {boxed if boxed is not None else 'none'}"]
    if signature := feedback or completion_signature:
        records.append(f"failure signature: {signature}")
    records.extend(lines[: min(2, len(lines))])
    return "\n".join(dict.fromkeys(records))[:_EXTRACT_CAP]


__all__ = ["extract_memory_content"]
