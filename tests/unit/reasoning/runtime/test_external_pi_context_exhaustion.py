"""Context exhaustion after compaction is reported as the method's own stop (AlphaDiana-dev#332)."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.agents.external.agents.pi import (
    PiContextExhausted,
    _request_options_failure,
)

_COMPACTION = {"enabled": True, "reserveTokens": 16384, "keepRecentTokens": 20000}
_EXHAUSTED = (
    "request preparation failed: Error: prompt exhausts context_limit; history was not "
    "truncated (prompt_tokens=131500, context_limit=131072)"
)


def test_exhaustion_with_enabled_compaction_carries_an_auditable_record() -> None:
    error = _request_options_failure(_EXHAUSTED, context_limit=131072, compaction=_COMPACTION)

    assert isinstance(error, PiContextExhausted)
    assert str(error) == "pi request options failed: " + _EXHAUSTED
    assert error.context_exhaustion == {
        "context_limit": 131072,
        "prompt_tokens": 131500,
        "compaction": _COMPACTION,
    }


@pytest.mark.parametrize(
    ("detail", "context_limit", "compaction"),
    [
        (_EXHAUSTED, 131072, None),
        (_EXHAUSTED, 131072, {**_COMPACTION, "enabled": False}),
        (_EXHAUSTED, 65536, _COMPACTION),
        (
            "request preparation failed: Error: prompt exhausts context_limit; "
            "history was not truncated",
            131072,
            _COMPACTION,
        ),
        (
            "request preparation failed: Error: context_limit tokenize failed: HTTP 502",
            131072,
            _COMPACTION,
        ),
    ],
)
def test_other_request_failures_stay_plain_runtime_errors(
    detail: str, context_limit: int, compaction: dict[str, object] | None
) -> None:
    error = _request_options_failure(detail, context_limit=context_limit, compaction=compaction)

    assert type(error) is RuntimeError
    assert str(error) == "pi request options failed: " + detail
