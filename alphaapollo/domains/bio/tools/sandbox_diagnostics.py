"""Bounded, redacted failure diagnostics for sandboxed Apollo-Bio operations.

A failed sandbox call (Podman cannot start the container, or the fixed in-container
operation exits nonzero) keeps its stable error ``code`` and may add one diagnostic
under ``error.details.diagnostic``. Every diagnostic passes through
:func:`bounded_diagnostic`, which keeps only the last :data:`DIAGNOSTIC_MAX_CHARS`
characters (not bytes) and redacts host filesystem paths, credential-looking values
(upper- or lower-case assignments, JSON/Python mappings, headers, token shapes), the
host name, the local user name and IPv4/IPv6 addresses. In container output, paths
below the fixed image roots stay readable because they identify the failing frame
without describing the host. Host-side failures (for example Podman cannot start the
container) keep only standard system paths such as ``/usr/bin``; ``/opt``, ``/models``,
``/workspace`` and ``/usr/local`` there are host locations and are redacted.

Executors forward a diagnostic only when it arrives as a :class:`BioSandboxFailure`;
the message of any other exception raised by an injected backend stays hidden.
"""

from __future__ import annotations

import json
import os
import re
import socket
from collections.abc import Sequence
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
# Host-side text may name the failing system tool (``/usr/bin/nvidia-cdi-hook``) but
# not site-specific locations such as ``/opt``, ``/models`` or ``/usr/local``.
_HOST_SYSTEM_ROOTS = (
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/lib64",
    "/usr/libexec",
    "/bin",
    "/sbin",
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
)
_SECRET_KEY = (
    r"(?:[a-z0-9]+[_-])*"
    r"(?:api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|client[_-]?secret"
    r"|token|secret|password|passwd|pwd|credentials?|auth)"
    r"(?:[_-][a-z0-9]+)*"
)
# ``api_key=v``, ``password: v``, ``{"token": "v"}``, ``{'password': 'v w'}`` in any case.
_KEYED_SECRET = re.compile(
    rf"""(?ix)(?P<q>["']?)\b(?P<name>{_SECRET_KEY})\b(?P=q)(?P<sep>\s*[:=]\s*)
    (?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s"',;}}\]]+)"""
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
# Full or ``::``-compressed IPv6; three-group times such as ``12:34:56`` do not match.
_IPV6 = re.compile(
    r"(?<![\w:])(?=[0-9A-Fa-f:]*[0-9A-Fa-f])"
    r"(?:(?:[0-9A-Fa-f]{1,4}:){4,7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?::"
    r"(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?)"
    r"(?:%[\w.-]+)?(?![\w:])"
)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
_MIN_SECRET_CHARS = 6


def _kept_path(path: str, roots: Sequence[str]) -> bool:
    if ".." in path.split("/"):
        return False
    return any(path == root or path.startswith(f"{root}/") for root in roots)


def _path_redactor(roots: Sequence[str]):
    def redact(match: re.Match[str]) -> str:
        path = match.group(0)
        if path == "/" or _kept_path(path, roots):
            return path
        after_scheme = match.string[max(match.start() - 1, 0) : match.start()] == ":"
        if after_scheme and path.startswith("//") and not path.startswith("///"):
            return path  # a URL authority such as https://example.org/x, not a host file
        return "<host-path>"

    return redact


def _keyed_secret(match: re.Match[str]) -> str:
    if match.group("name").lower() == "auth":
        return match.group(0)  # The complete authorization value was already redacted.
    q = match.group("q")
    return f"{q}{match.group('name')}{q}{match.group('sep')}<redacted>"


def _local_user_names() -> list[str]:
    names = {os.environ.get("USER", ""), os.environ.get("LOGNAME", "")}
    try:
        import pwd

        names.add(pwd.getpwuid(os.getuid()).pw_name)
    except (ImportError, KeyError, OSError):
        pass
    # ``root`` names no person and appears in ordinary messages ("root filesystem").
    return sorted((n for n in names if len(n) >= 2 and n != "root"), key=len, reverse=True)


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


def _redact(text: str, roots: Sequence[str]) -> str:
    for value in _secret_environment_values():
        text = text.replace(value, "<redacted>")
    text = _URL_CREDENTIALS.sub("<redacted>@", text)
    text = _AUTH_HEADER.sub(_redact_assignment, text)
    text = _SECRET_ASSIGNMENT.sub(_redact_assignment, text)
    text = _BEARER.sub(r"\1 <redacted>", text)
    text = _KEYED_SECRET.sub(_keyed_secret, text)
    text = _TOKEN_SHAPED.sub("<redacted>", text)
    text = _WINDOWS_PATH.sub("<host-path>", text)
    text = _POSIX_PATH.sub(_path_redactor(roots), text)
    text = _IPV4.sub("<ip>", text)
    text = _IPV6.sub("<ip>", text)
    hostname = socket.gethostname()
    if len(hostname) >= 3:
        text = re.sub(rf"(?<![\w.-]){re.escape(hostname)}(?![\w-])", "<host>", text)
    for name in _local_user_names():
        text = re.sub(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", "<user>", text)
    return text


def bounded_diagnostic(text: Any, *, host_side: bool = False) -> str | None:
    """Return the redacted tail of ``text``, at most :data:`DIAGNOSTIC_MAX_CHARS` characters.

    Bytes are decoded as UTF-8 with replacement. ``None`` and blank input yield ``None``.
    ``host_side`` marks text produced on the host (not inside the fixed image), where
    only standard system paths stay readable. The function is idempotent, so
    re-bounding an already bounded diagnostic is safe.
    """

    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = _CONTROL.sub("", _ANSI_ESCAPE.sub("", str(text).replace("\r", "\n"))).strip()
    if len(text) > _SCAN_MAX_CHARS:
        # A partial line may have lost a path or credential label before this window.
        text = text[-_SCAN_MAX_CHARS:].partition("\n")[2]
    text = _redact(text, _HOST_SYSTEM_ROOTS if host_side else _CONTAINER_ROOTS).strip()
    if not text:
        return None
    if len(text) > DIAGNOSTIC_MAX_CHARS:
        text = _TRUNCATED + text[-(DIAGNOSTIC_MAX_CHARS - len(_TRUNCATED)) :].lstrip()
    return text


def describe_exception(error: BaseException) -> str | None:
    """A bounded, redacted ``Type: message`` line for a host-side sandbox exception."""

    message = str(error)
    return bounded_diagnostic(
        f"{type(error).__name__}: {message}" if message else type(error).__name__,
        host_side=True,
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
