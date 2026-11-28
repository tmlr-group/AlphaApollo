"""Bounded, redacted failure diagnostics for sandboxed Apollo-Bio operations.

A failed sandbox call (Podman cannot start the container, or the fixed in-container
operation exits nonzero) keeps its stable error ``code`` and may add one diagnostic
under ``error.details.diagnostic``. Every diagnostic passes through
:func:`bounded_diagnostic`, which keeps only the last :data:`DIAGNOSTIC_MAX_CHARS`
characters and redacts host filesystem paths, credential-looking values, the host
name and IPv4 addresses. Container-internal paths below the fixed image roots stay
readable because they identify the failing frame without describing the host.

Executors forward a diagnostic only when it arrives as a :class:`BioSandboxFailure`;
the message of any other exception raised by an injected backend stays hidden.
"""

from __future__ import annotations

import json
import os
import re
import socket
from typing import Any

#: Upper bound, in characters, of one surfaced diagnostic (the tail is kept).
DIAGNOSTIC_MAX_CHARS = 4096
_SCAN_MAX_CHARS = 64 * 1024
_TRUNCATED = "[truncated] "
_CONTAINER_ROOTS = (
    "/workspace",
    "/opt",
    "/models",
    "/usr",
    "/bin",
    "/lib",
    "/lib64",
    "/dev",
    "/proc",
)
_POSIX_PATH = re.compile(r"(?<![\w.~-])~?/[^\s'\"`,;:()\[\]{}<>|=\\]*")
_WINDOWS_PATH = re.compile(r"(?<![\w])[A-Za-z]:\\[^\s'\"`,;()\[\]{}<>|]*")
_SECRET_NAME = r"[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)[A-Z0-9_]*"
_SECRET_ASSIGNMENT = re.compile(
    rf"""(\b{_SECRET_NAME}["']?\s*[:=]\s*)"""
    r"""(?:bearer\s+[^\s'"]+|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\]]+)""",
    re.IGNORECASE,
)
_BEARER = re.compile(r"(?i)\b(bearer)\s+[^\s'\"]+")
_AUTH_HEADER = re.compile(
    r"""(\b(?:authorization|auth|x-api-key|api-key)["']?[ \t]*[:=][ \t]*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\r\n]+)""",
    re.IGNORECASE,
)
_TOKEN_SHAPED = re.compile(r"\b(?:sk|hf|ghp|gho|ghs|github_pat|xox[abps])[-_][A-Za-z0-9_-]{16,}")
_URL_CREDENTIALS = re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
_MIN_SECRET_CHARS = 6


def _container_path(path: str) -> bool:
    if ".." in path.split("/"):
        return False
    return any(path == root or path.startswith(f"{root}/") for root in _CONTAINER_ROOTS)


def _redact_path(match: re.Match[str]) -> str:
    path = match.group(0)
    if path == "/" or _container_path(path):
        return path
    after_scheme = match.string[max(match.start() - 1, 0) : match.start()] == ":"
    if after_scheme and path.startswith("//") and not path.startswith("///"):
        return path  # a URL authority such as https://example.org/x, not a host file
    return "<host-path>"


def _secret_environment_values() -> list[str]:
    values = {
        value
        for key, value in os.environ.items()
        if any(marker in key.upper() for marker in _SECRET_ENV_MARKERS)
        and len(value) >= _MIN_SECRET_CHARS
    }
    return sorted(values, key=len, reverse=True)


def _redact_assignment(match: re.Match[str]) -> str:
    prefix = match.group(1)
    value = match.group(0)[len(prefix) :]
    quote = value[0] if value[0] in "\"'" and value.endswith(value[0]) else ""
    return f"{prefix}{quote}<redacted>{quote}"


def _redact(text: str) -> str:
    for value in _secret_environment_values():
        text = text.replace(value, "<redacted>")
    text = _URL_CREDENTIALS.sub("<redacted>@", text)
    # Authorization schemes can contain several fields; redact the whole header value.
    text = _AUTH_HEADER.sub(_redact_assignment, text)
    text = _SECRET_ASSIGNMENT.sub(_redact_assignment, text)
    text = _BEARER.sub(r"\1 <redacted>", text)
    text = _TOKEN_SHAPED.sub("<redacted>", text)
    text = _WINDOWS_PATH.sub("<host-path>", text)
    text = _POSIX_PATH.sub(_redact_path, text)
    text = _IPV4.sub("<ip>", text)
    hostname = socket.gethostname()
    if len(hostname) >= 3:
        text = re.sub(rf"(?<![\w.-]){re.escape(hostname)}(?![\w-])", "<host>", text)
    return text


def bounded_diagnostic(text: Any) -> str | None:
    """Return the redacted tail of ``text``, at most :data:`DIAGNOSTIC_MAX_CHARS` long.

    Bytes are decoded as UTF-8 with replacement. ``None`` and blank input yield ``None``.
    The function is idempotent, so re-bounding an already bounded diagnostic is safe.
    """

    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = _CONTROL.sub("", _ANSI_ESCAPE.sub("", str(text).replace("\r", "\n"))).strip()
    if len(text) > _SCAN_MAX_CHARS:
        # Drop the first, possibly partial, token so a cut host path cannot survive.
        parts = text[-_SCAN_MAX_CHARS:].split(maxsplit=1)
        text = parts[1] if len(parts) == 2 else ""
    text = _redact(text).strip()
    if not text:
        return None
    if len(text) > DIAGNOSTIC_MAX_CHARS:
        text = _TRUNCATED + text[-(DIAGNOSTIC_MAX_CHARS - len(_TRUNCATED)) :].lstrip()
    return text


def describe_exception(error: BaseException) -> str | None:
    """A bounded, redacted ``Type: message`` line for a sandbox-layer exception."""

    message = str(error)
    return bounded_diagnostic(
        f"{type(error).__name__}: {message}" if message else type(error).__name__
    )


class BioSandboxFailure(RuntimeError):
    """A sandboxed operation failed with a stable code and a bounded, redacted diagnostic.

    The constructor bounds and redacts ``diagnostic`` itself, so an instance never carries
    unfiltered backend text. Executors may therefore surface :attr:`details`.
    """

    def __init__(self, message: str, *, code: str, diagnostic: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostic = bounded_diagnostic(diagnostic)

    @property
    def details(self) -> dict[str, str]:
        details = {"sandbox_code": self.code}
        if self.diagnostic:
            details["diagnostic"] = self.diagnostic
        return details

    @classmethod
    def from_stderr(cls, message: str, stderr: str) -> BioSandboxFailure:
        """Rebuild the failure from a ``BioToolSandbox`` error response's stderr."""

        code, diagnostic = "backend_failure", None
        try:
            error = json.loads(stderr)["error"]
            code = str(error["code"])
            details = error.get("details")
            if isinstance(details, dict):
                diagnostic = details.get("diagnostic")
        except (KeyError, TypeError, ValueError):
            pass
        return cls(message, code=code, diagnostic=diagnostic)


__all__ = [
    "DIAGNOSTIC_MAX_CHARS",
    "BioSandboxFailure",
    "bounded_diagnostic",
    "describe_exception",
]
