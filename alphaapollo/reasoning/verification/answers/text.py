"""Compatibility exports for AlphaCore's neutral text-marker primitives."""

from alphacore.text import (
    ANSWER_PREFIX_RE,
    ANSWER_STATEMENT_RE,
    BOXED_MARKER,
    THINK_CLOSE_TAG,
    after_thinking,
    answer_block,
    json_tail_answer,
    scan_boxed,
    strip_presentation,
    tail,
)

__all__ = [
    "ANSWER_PREFIX_RE",
    "ANSWER_STATEMENT_RE",
    "BOXED_MARKER",
    "THINK_CLOSE_TAG",
    "after_thinking",
    "answer_block",
    "json_tail_answer",
    "scan_boxed",
    "strip_presentation",
    "tail",
]
