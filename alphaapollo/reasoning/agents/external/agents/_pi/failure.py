# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bounded, redacted diagnostics for a failed continued Pi round."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from typing import Any

#: Diagnostic fields an unsuccessful round can carry. A continued conversation
#: has no partial result, so the raised message is the only place they survive.
#: Short scalar fields come first so the combined cap can never drop them;
#: ``stderr`` is last: it receives whatever budget the other fields leave.
ROUND_FAILURE_FIELDS = (
    "returncode",
    "timeout_s",
    "assistant_stop_reason",
    "empty_response",
    "provider_error",
    "identity_error",
    "compaction_error",
    "extension_errors",
    "image_isolation_errors",
    "stderr",
)
ROUND_FAILURE_DETAIL_LIMIT = 2000
ROUND_FAILURE_FIELD_LIMIT = 400
_REDACTED = "[REDACTED]"
#: Longer strings are withheld whole: cutting before redaction could discard
#: a credential key or opening quote and expose its unrecognizable remainder.
#: Every pattern is linear in its input (no unanchored repetition that can
#: restart at each position), so this only bounds pathological output.
_REDACTION_SCAN_LIMIT = 64 * 1024
#: Strings and items inside list/dict fields: only the head of their
#: serialization is reported, so smaller per-container and total bounds suffice.
_NESTED_SCAN_LIMIT = 4 * 1024
_NESTED_ITEM_LIMIT = 32
_NESTED_DEPTH_LIMIT = 16
_NESTED_NODE_LIMIT = 256
#: A credential value, not a word: 8+ characters with a digit or token punctuation.
_TOKEN_VALUE = r"(?-i:(?=[A-Za-z0-9._~+/=-]*(?:[0-9._~+/=]|[a-z][A-Z])))[A-Za-z0-9._~+/=-]{8,}"
#: "Bearer" is followed by a credential; "Basic"/"Token" also start ordinary
#: sentences, so their value must look like a token.
_AUTH_SCHEME = re.compile(
    r"(?i)\b(?:(bearer)\s+[A-Za-z0-9._~+/=-]{8,}|(basic|token)\s+" + _TOKEN_VALUE + ")"
)
#: A JWT starts where no base64url character precedes it: ``\b`` would also
#: match after every ``-`` and restart the scan inside one long run.
_BARE_TOKEN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{30,})"
    r"|(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"
)
#: Cookie header values run to the end of the line or the enclosing quote.
_COOKIE = re.compile(r"(?i)\b((?:set-)?cookie['\"]?\s*:\s*['\"]?)[^\r\n'\"]+")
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
_AUTH_VALUE = (
    _QUOTED_VALUE
    + r"|(?:bearer|basic|token)\s+[^\s'\"]+"
    + r"|digest\s+(?:"
    + _DIGEST_PARAMETER
    + r"(?:\s*,\s*"
    + _DIGEST_PARAMETER
    + r")*|[^\s'\"]+)"
)
_AUTHORIZATION = re.compile(
    r"(?i)\b((?:proxy-)?authorization)(?:(['\"]?\s*[:=]\s*)("
    + _AUTH_VALUE
    + r")|(['\"]?[ \t]*[:=][ \t]*)([^\r\n]+))"
)
_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:key|api_?key|token|access_token|sig|signature)=)[^&\s'\"]+"
)
#: URL userinfo (``user:password@`` or a bare ``token@``) before the host.
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]{0,31}://)[^/\s@'\"]+@")
_KEY_LITERAL = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}")
_HOME_PATH = re.compile(r"(?<![\w.~])(?:/home/[^/\s:\"']+|/Users/[^/\s:\"']+|/root)(?=[/\s:\"']|$)")
#: Mapping keys whose values are credentials (``auth`` is too common in prose).
_SECRET_KEY = re.compile(r"(?i)^(?:" + _SECRET_NAME + r"|auth)$")


def _redact_assignment(match: re.Match[str]) -> str:
    separator = match[2] if match[2] is not None else match[4]
    value = match[3] if match[3] is not None else match[5]
    quote = value[0] if value[0] in "\"'" and value.endswith(value[0]) else ""
    return f"{match[1]}{separator}{quote}{_REDACTED}{quote}"


def redact_diagnostic(text: str) -> str:
    """Remove credential-shaped values and user home directories from free text."""

    text = _URL_USERINFO.sub(rf"\1{_REDACTED}@", text)
    text = _COOKIE.sub(rf"\1{_REDACTED}", text)
    text = _AUTHORIZATION.sub(_redact_assignment, text)
    text = _AUTH_SCHEME.sub(lambda match: f"{match[1] or match[2]} {_REDACTED}", text)
    text = _BARE_TOKEN.sub(_REDACTED, text)
    text = _KEYED_SECRET.sub(_redact_assignment, text)
    text = _QUERY_SECRET.sub(rf"\1{_REDACTED}", text)
    text = _KEY_LITERAL.sub(_REDACTED, text)
    return _HOME_PATH.sub("~", text)


def _bounded_redaction(text: str, *, limit: int = _REDACTION_SCAN_LIMIT) -> str:
    """Scan complete values only; preserve other short diagnostic fields."""

    if len(text) > limit:
        return _REDACTED
    return redact_diagnostic(text)


def _cut(text: str, size: int, *, tail: bool = False) -> str:
    """Keep at most ``size`` characters from one end of ``text``.

    A run of non-space characters split by the cut may be the unrecognizable
    remainder of a credential whose prefix was cut off, so it is replaced by
    ``[REDACTED]`` rather than kept.
    """

    if len(text) <= size:
        return text
    size = max(size - len(_REDACTED), 0)
    if tail:
        kept = text[len(text) - size :]
        if kept and not kept[0].isspace() and not text[len(text) - size - 1].isspace():
            start = 0
            while start < len(kept) and not kept[start].isspace():
                start += 1
            kept = _REDACTED + kept[start:]
        return kept
    kept = text[:size]
    if kept and not kept[-1].isspace() and not text[size].isspace():
        end = len(kept)
        while end and not kept[end - 1].isspace():
            end -= 1
        kept = kept[:end] + _REDACTED
    return kept


def _as_text(value: Any) -> Any:
    """Turn bytes, exceptions and other objects into text before any escaping.

    Serializing them first would turn a newline into a literal ``\\n`` that
    hides the following credential from the word-boundary patterns.
    """

    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if value is None or isinstance(value, (str, int, float, bool, Mapping, list, tuple)):
        return value
    return str(value)


def _redacted_value(value: Any, depth: int = 0, _budget: list[int] | None = None) -> Any:
    """Redact strings inside structured fields before they are serialized."""

    if _budget is None:
        _budget = [_NESTED_NODE_LIMIT]
    if depth >= _NESTED_DEPTH_LIMIT or _budget[0] <= 0:
        return "..."
    _budget[0] -= 1
    value = _as_text(value)
    if isinstance(value, str):
        return _bounded_redaction(value, limit=_NESTED_SCAN_LIMIT)
    if isinstance(value, Mapping):
        redacted = {}
        for key, item in itertools.islice(value.items(), _NESTED_ITEM_LIMIT):
            if _budget[0] <= 0:
                redacted["..."] = "truncated"
                break
            name = str(_as_text(key))
            if len(name) > _NESTED_SCAN_LIMIT:
                redacted_key = _REDACTED
                is_secret_key = True
            else:
                redacted_key = redact_diagnostic(name)
                is_secret_key = bool(_SECRET_KEY.match(name))
            if is_secret_key:
                _budget[0] -= 1
                redacted[redacted_key] = _REDACTED
            else:
                redacted[redacted_key] = _redacted_value(item, depth + 1, _budget)
        if len(value) > _NESTED_ITEM_LIMIT:
            redacted["..."] = f"{len(value) - _NESTED_ITEM_LIMIT} more"
        return redacted
    if isinstance(value, (list, tuple)):
        redacted_items = []
        for item in value[:_NESTED_ITEM_LIMIT]:
            if _budget[0] <= 0:
                redacted_items.append("...")
                break
            redacted_items.append(_redacted_value(item, depth + 1, _budget))
        if len(value) > _NESTED_ITEM_LIMIT:
            redacted_items.append(f"... {len(value) - _NESTED_ITEM_LIMIT} more")
        return redacted_items
    return value


def _field_text(value: Any) -> str:
    value = _as_text(value)
    if isinstance(value, str):
        return _bounded_redaction(value.strip())
    # Serialized fallbacks (default=str) are free text again; redact them too.
    serialized = json.dumps(_redacted_value(value), default=str)
    return _bounded_redaction(serialized)


def _is_empty(value: Any) -> bool:
    # Identity, not equality: returncode 0 and timeout_s 0 are diagnostics.
    if value is None or value is False:
        return True
    return isinstance(value, (str, bytes, bytearray, list, tuple, dict)) and not value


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
            text = _cut(text, ROUND_FAILURE_FIELD_LIMIT) + "..."
        parts.append(f"{name}={text}")
    detail = "; ".join(parts)
    if len(detail) > ROUND_FAILURE_DETAIL_LIMIT:
        # Fields are ordered by diagnostic value, so the earliest ones survive.
        detail = _cut(detail, ROUND_FAILURE_DETAIL_LIMIT - 3) + "..."
    if stderr:
        prefix = "; stderr=" if detail else "stderr="
        budget = ROUND_FAILURE_DETAIL_LIMIT - len(detail) - len(prefix)
        if budget > 3:
            tail = stderr if len(stderr) <= budget else "..." + _cut(stderr, budget - 3, tail=True)
            detail = f"{detail}{prefix}{tail}"
    return f": {detail}" if detail else ""
