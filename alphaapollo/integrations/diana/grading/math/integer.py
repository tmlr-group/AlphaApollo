"""Compatibility exports for AlphaDiana's formal integer-answer protocol.

Install ``alphaapollo[evaluation]`` for this legacy scoring path. Online
consensus and ordinary problem execution do not load this module.
"""

try:
    from alphadiana.scorer.integer import (
        IntegerAnswerGrader,
        check_integer_answer,
        normalize_integer_answer,
    )
except ModuleNotFoundError as exc:
    if exc.name == "alphadiana" or (exc.name or "").startswith("alphadiana."):
        raise ModuleNotFoundError(
            "Formal integer scoring moved to AlphaDiana; install alphaapollo[evaluation]."
        ) from exc
    raise

__all__ = ["IntegerAnswerGrader", "check_integer_answer", "normalize_integer_answer"]
