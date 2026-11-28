# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bounded, redacted diagnostics for a failed continued Pi round."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

#: Diagnostic fields an unsuccessful round can carry. A continued conversation
#: has no partial result, so the raised message is the only place they survive.
#: ``stderr`` is last: it receives whatever budget the short fields leave.
ROUND_FAILURE_FIELDS = (
    "provider_error",
    "assistant_stop_reason",
    "identity_error",
    "compaction_error",
    "extension_errors",
    "image_isolation_errors",
    "empty_response",
    "timeout_s",
    "returncode",
    "stderr",
)
ROUND_FAILURE_DETAIL_LIMIT = 2000
ROUND_FAILURE_FIELD_LIMIT = 400
_REDACTED = "[REDACTED]"
_AUTH_SCHEME = re.compile(r"(?i)\b(bearer|basic|token)\s+[A-Za-z0-9._~+/=-]{8,}")
_SECRET_NAME = (
    r"(?:[a-z0-9_]*_key|[a-z0-9_]*_?(?:api[_ -]?key|authorization|auth[_ -]?token|"
    r"access[_ -]?token|client[_ -]?secret|credential|password|private[_ -]?key|"
    r"refresh[_ -]?token|session[_ -]?key|secret|token))"
)
_QUOTED_VALUE = r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
_KEYED_SECRET = re.compile(
    r"(?i)\b(" + _SECRET_NAME + r")(['\"]?\s*[:=]\s*)(" + _QUOTED_VALUE + r"|[^\s'\",;&]+)"
)
_DIGEST_PARAMETER = r"[a-z0-9_-]+\s*=\s*(?:" + _QUOTED_VALUE + r"|[^\s,;]+)"
_AUTHORIZATION = re.compile(
    r"(?i)\b(authorization)(['\"]?[ \t]*[:=][ \t]*)("
    + _QUOTED_VALUE
    + r"|(?:bearer|basic|token)\s+[^\s'\"]+"
    + r"|digest\s+"
    + _DIGEST_PARAMETER
    + r"(?:\s*,\s*"
    + _DIGEST_PARAMETER
    + r")*"
    + r"|[^\r\n]+)"
)
_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:key|api_?key|token|access_token|sig|signature)=)[^&\s'\"]+"
)
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@'\"]+:[^/\s@'\"]+@")
_KEY_LITERAL = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}")
_HOME_PATH = re.compile(r"(?<![\w.~])(?:/home/[^/\s:\"']+|/Users/[^/\s:\"']+|/root)(?=[/\s:\"']|$)")
_SECRET_KEY = re.compile(r"(?i)^" + _SECRET_NAME + r"$")


def _redact_assignment(match: re.Match[str]) -> str:
    value = match[3]
    quote = value[0] if value[0] in "\"'" and value.endswith(value[0]) else ""
    return f"{match[1]}{match[2]}{quote}{_REDACTED}{quote}"


def redact_diagnostic(text: str) -> str:
    """Remove credential-shaped values and user home directories from free text."""

    text = _URL_USERINFO.sub(rf"\1{_REDACTED}@", text)
    text = _AUTHORIZATION.sub(_redact_assignment, text)
    text = _AUTH_SCHEME.sub(lambda match: f"{match[1]} {_REDACTED}", text)
    text = _KEYED_SECRET.sub(_redact_assignment, text)
    text = _QUERY_SECRET.sub(rf"\1{_REDACTED}", text)
    text = _KEY_LITERAL.sub(_REDACTED, text)
    return _HOME_PATH.sub("~", text)


def _redacted_value(value: Any) -> Any:
    """Redact strings inside structured fields before they are serialized."""

    if isinstance(value, str):
        return redact_diagnostic(value)
    if isinstance(value, Mapping):
        return {
            str(key): _REDACTED if _SECRET_KEY.match(str(key)) else _redacted_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redacted_value(item) for item in value]
    return value


def _field_text(value: Any) -> str:
    if isinstance(value, str):
        return redact_diagnostic(value.strip())
    # Serialized fallbacks (default=str) are free text again; redact them too.
    return redact_diagnostic(json.dumps(_redacted_value(value), default=str))


def _is_empty(value: Any) -> bool:
    # Identity, not equality: returncode 0 and timeout_s 0 are diagnostics.
    if value is None or value is False:
        return True
    return isinstance(value, (str, list, tuple, dict)) and not value


def round_failure_detail(metadata: Mapping[str, Any]) -> str:
    """Summarize why a continued Pi round failed, bounded for logs and records.

    Every field is capped on its own and the whole detail is capped at
    ``ROUND_FAILURE_DETAIL_LIMIT``, so a long stderr can never push out the
    provider error or exit status; stderr keeps its tail within the budget left.
    """

    parts: list[str] = []
    stderr: str | None = None
    for name in ROUND_FAILURE_FIELDS:
        value = metadata.get(name)
        if _is_empty(value):
            continue
        text = _field_text(value)
        if name == "stderr":
            stderr = text
            continue
        if len(text) > ROUND_FAILURE_FIELD_LIMIT:
            text = text[:ROUND_FAILURE_FIELD_LIMIT] + "..."
        parts.append(f"{name}={text}")
    detail = "; ".join(parts)
    if len(detail) > ROUND_FAILURE_DETAIL_LIMIT:
        # Fields are ordered by diagnostic value, so the earliest ones survive.
        detail = detail[: ROUND_FAILURE_DETAIL_LIMIT - 3] + "..."
    if stderr:
        prefix = "; stderr=" if detail else "stderr="
        budget = ROUND_FAILURE_DETAIL_LIMIT - len(detail) - len(prefix)
        if budget > 3:
            tail = stderr if len(stderr) <= budget else "..." + stderr[-(budget - 3) :]
            detail = f"{detail}{prefix}{tail}"
    return f": {detail}" if detail else ""
