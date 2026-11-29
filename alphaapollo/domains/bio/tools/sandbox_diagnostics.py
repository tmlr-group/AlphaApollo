"""Bounded, redacted failure diagnostics for sandboxed Apollo-Bio operations.

A failed sandbox call (Podman cannot start the container, or the fixed in-container
operation exits nonzero) keeps its stable error ``code`` and may add one diagnostic
under ``error.details.diagnostic``. Every diagnostic passes through
:func:`bounded_diagnostic`, which keeps only the last :data:`DIAGNOSTIC_MAX_CHARS`
characters (not bytes) and redacts host filesystem paths, credentials, the host name,
the local user name and IPv4/IPv6 addresses.

Credentials are found by secret-looking names followed by ``=``/``:`` (environment
variables, ``key: value``, JSON/Python mappings, HTTP headers such as
``Authorization``/``Cookie``, URL query parameters), secret-looking command-line flags,
URL user info, PEM private-key blocks and well-known token shapes. The scanners are
linear in the input length.

In container output, paths below the fixed image roots stay readable because they
identify the failing frame without describing the host. Host-side failures (for
example Podman cannot start the container) keep only standard system paths such as
``/usr/bin``; ``/opt``, ``/models``, ``/workspace`` and ``/usr/local`` there are host
locations and are redacted.

Executors forward a diagnostic only when it arrives as a :class:`BioSandboxFailure`;
the message of any other exception raised by an injected backend stays hidden.
"""

from __future__ import annotations

import json
import os
import re
import socket
from collections.abc import Sequence
from typing import Any, NamedTuple

#: Upper bound, in characters, of one surfaced diagnostic (the tail is kept).
DIAGNOSTIC_MAX_CHARS = 4096
_SCAN_MAX_CHARS = 64 * 1024
_TRUNCATED = "[truncated] "
_REDACTED = "<redacted>"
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

# Names are word runs joined by single ``.``/``_``/``-``: unambiguous, so a failed
# candidate backtracks at most once per segment and every scan stays linear.
_NAME = r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*"
# ``name=``, ``name: ``, ``"name": `` -- only the name and separator. The value is
# parsed by code at the match end, so a non-secret ``ValueError: token=x`` still
# lets the scan reach ``token=``.
_KEY_SEPARATOR = re.compile(rf"""(?P<q>["']?)(?<![\w.-])(?P<name>{_NAME})(?P=q)[ \t]*[:=][ \t]*""")
_FLAG_SEPARATOR = re.compile(rf"(?<![\w-])(?P<flag>--?{_NAME})(?:[ \t]+|=)")
_UPPER_NAME = re.compile(r"[0-9_]*[A-Z][A-Z0-9_]*")
_UPPER_MARKERS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
)
_WORD_SPLIT = re.compile(r"[._-]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SECRET_WORDS = frozenset(
    {
        "token",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "pwd",
        "credential",
        "credentials",
        "auth",
        "oauth",
        "basicauth",
        "authorization",
        "cookie",
        "apikey",
        "secretkey",
        "accesskey",
        "privatekey",
        "sessionkey",
    }
)
_SECRET_SUFFIXES = ("token", "secret", "password", "passwd", "apikey", "privatekey")
_KEY_QUALIFIERS = frozenset(
    {
        "api",
        "access",
        "secret",
        "private",
        "session",
        "client",
        "ssh",
        "encryption",
        "signing",
        "master",
        "license",
        "stripe",
        "anthropic",
        "openai",
        "aws",
        "gpg",
        "pgp",
        "hmac",
        "jwt",
        "deploy",
        "service",
        "account",
        "storage",
        "subscription",
        "auth",
    }
)
# A secret word next to one of these describes a setting, not a credential:
# ``--token-budget 100``, ``max_tokens``, ``useAuth``, ``hasPassword``.
_BENIGN_WORDS = frozenset(
    {
        "budget",
        "max",
        "min",
        "count",
        "limit",
        "len",
        "length",
        "size",
        "num",
        "number",
        "total",
        "use",
        "uses",
        "using",
        "has",
        "is",
        "enabled",
        "enable",
        "disable",
        "disabled",
        "required",
        "require",
        "timeout",
        "ttl",
        "expiry",
        "expires",
        "expiration",
        "usage",
        "cost",
        "rate",
        "per",
    }
)
# Final-noun descriptors (``--auth-method none``, ``auth_provider=okta``) are benign as
# the trailing noun, while still allowing compound secret names such as
# ``oauth_provider_token`` or ``auth_provider_secret``.
_BENIGN_SUFFIX_WORDS = frozenset(
    {
        "method",
        "methods",
        "type",
        "types",
        "kind",
        "mode",
        "policy",
        "scheme",
        "provider",
        "format",
    }
)
_NON_SECRET_VALUES = frozenset({"true", "false", "none", "null", "yes", "no", "on", "off"})
_HEADER_SCHEME = re.compile(r"(?i)(?:basic|bearer|token|digest)[ \t]+(?=[^\s])")
# Lines in a ``podman exec`` stream written by the host tools rather than the container.
# Covers Podman/logrus formats without a tool name: ``WARN[0000] ...``,
# ``ERRO[0001] ...`` and non-TTY ``time="..." level=warning msg="..."`` lines.
_HOST_TOOL_LINE = re.compile(
    r"(?i)^\s*(?:error|warning|warn)(?:\[\d+\])?\s*:"
    r"|^\s*(?:WARN|ERRO|FATA|INFO|DEBU|PANI|TRAC)\[\d+\]"
    r"|^\s*time=\S+\s+level=\w|\blevel=(?:warning|warn|error|fatal|info|debug|panic|trace)\s+msg="
    r"|oci runtime|\b(?:crun|runc|conmon|podman|newuidmap|newgidmap|slirp4netns|pasta)\b"
)
_BEARER_PREFIX = re.compile(r"(?i)\bbearer[ \t]+")
_TOKEN_SHAPED = re.compile(
    r"\b(?:(?:sk|hf|ghp|gho|ghs|ghu|ghr|github_pat|xox[abprs])[-_][A-Za-z0-9_-]{16,}"
    r"|glpat-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{35})"
    r"|(?<![A-Za-z0-9_.-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
)
_PEM_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PEM_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")
_URL_CREDENTIALS = re.compile(r"(?<=://)[^/\s:@]*:[^/\s@]+@")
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
_WHITESPACE = frozenset(" \t\n\r\f\v")
_VALUE_STOP = frozenset(" \t\n\r\f\v\"',;)}]&")
_CONCAT_STOP = frozenset(" \t\n\r\f\v,;)}]&")
_HEADER_STRUCTURED_FOLLOW = frozenset("\n,)}]")


class _Identity(NamedTuple):
    """Values of this host, computed once per diagnostic."""

    secrets: tuple[str, ...]
    hostname: str
    users: tuple[str, ...]


def _identity() -> _Identity:
    secrets = sorted(
        {
            value
            for key, value in os.environ.items()
            if any(marker in key.upper() for marker in _SECRET_ENV_MARKERS)
            and len(value) >= _MIN_SECRET_CHARS
        },
        key=len,
        reverse=True,
    )
    names = {os.environ.get("USER", ""), os.environ.get("LOGNAME", "")}
    try:
        import pwd

        names.add(pwd.getpwuid(os.getuid()).pw_name)
    except (ImportError, KeyError, OSError):
        pass
    # ``root`` names no person and appears in ordinary messages ("root filesystem").
    users = sorted((n for n in names if len(n) >= 2 and n != "root"), key=len, reverse=True)
    return _Identity(tuple(secrets), socket.gethostname(), tuple(users))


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


def _secret_name(name: str) -> bool:
    """Whether a key, header or flag name names a credential."""

    if _UPPER_NAME.fullmatch(name):
        # Environment-style names: a marker anywhere (``DB_PASSWORD_PROD``, ``OAUTH``).
        return any(marker in name for marker in _UPPER_MARKERS)
    words = [word.lower() for word in _WORD_SPLIT.split(name) if word]
    if (
        not words
        or words[0] == "no"
        or words[-1] in _BENIGN_SUFFIX_WORDS
        or _BENIGN_WORDS.intersection(words)
    ):
        return False
    for index, word in enumerate(words):
        if word in _SECRET_WORDS or word.endswith(_SECRET_SUFFIXES):
            return True
        if word == "key" and index > 0 and words[index - 1] in _KEY_QUALIFIERS:
            return True
    return False


def _quoted_end(
    text: str,
    start: int,
    multiline: bool,
    unterminated: set[str] | None = None,
) -> int:
    """End of a quoted value starting at ``start`` (just after its closing quote)."""

    quote = text[start]
    scan_multiline = multiline and (unterminated is None or quote not in unterminated)
    first_newline = -1
    index = start + 1
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\":
            if index + 1 < length and text[index + 1] != "\n":
                index += 2
                continue
            index += 1
            continue
        if char == "\n":
            if not scan_multiline:
                return index
            if first_newline == -1:
                first_newline = index
            index += 1
            continue
        if char == quote:
            # Across newlines, only accept a quote followed by a value delimiter so an
            # unterminated quote does not steal the opening quote of a later key/value.
            if first_newline == -1 or index + 1 == length or text[index + 1] in _CONCAT_STOP:
                return index + 1
        index += 1
    if scan_multiline and unterminated is not None:
        unterminated.add(quote)
    return length if first_newline == -1 else first_newline


def _quoted_or_concat_end(
    text: str,
    start: int,
    stops: frozenset[str],
    multiline: bool,
    unterminated: set[str] | None = None,
) -> int:
    end = _quoted_end(text, start, multiline, unterminated)
    while end < len(text) and text[end] not in stops:
        if text[end] in "\"'":
            end = _quoted_end(text, end, multiline, unterminated)
        else:
            end += 1
    return end


def _plain_end(text: str, start: int, stops: frozenset[str]) -> int:
    end = start
    while end < len(text) and text[end] not in stops:
        end += 1
    return end


def _placeholder_end(text: str, start: int, allowed_follow: frozenset[str]) -> int | None:
    if not text.startswith(_REDACTED, start):
        return None
    after = start + len(_REDACTED)
    if after == len(text) or text[after] in allowed_follow:
        return after
    return None


def _is_header_key(name: str) -> bool:
    lowered = name.lower()
    return lowered == "auth" or lowered.endswith(("cookie", "authorization"))


def _value_end(
    text: str,
    start: int,
    name: str,
    multiline: bool,
    *,
    to_line_end: bool = False,
    unterminated: set[str] | None = None,
) -> int:
    if start >= len(text) or text[start] in _WHITESPACE:
        return start
    header_like = to_line_end or _is_header_key(name)
    placeholder_end = _placeholder_end(
        text, start, _HEADER_STRUCTURED_FOLLOW if header_like else _VALUE_STOP
    )
    if placeholder_end is not None:
        return placeholder_end
    if to_line_end:
        line_end = text.find("\n", start)
        return len(text) if line_end == -1 else line_end
    if text[start] in "\"'":
        end = _quoted_or_concat_end(text, start, _CONCAT_STOP, multiline, unterminated)
        if header_like and end < len(text) and text[end] not in _HEADER_STRUCTURED_FOLLOW:
            line_end = text.find("\n", start)
            return len(text) if line_end == -1 else line_end
        return end
    if header_like:
        line_end = text.find("\n", start)
        return len(text) if line_end == -1 else line_end
    # Environment-style values run to whitespace, as shells read them.
    stops = _WHITESPACE if _UPPER_NAME.fullmatch(name) else _VALUE_STOP
    return _plain_end(text, start, stops)


def _is_placeholder(value: str) -> bool:
    return value.strip("\"'") == _REDACTED


def _redact_keyed(text: str, multiline: bool) -> str:
    out: list[str] = []
    position = 0
    unterminated: set[str] = set()
    while True:
        match = _KEY_SEPARATOR.search(text, position)
        if match is None:
            break
        name = match.group("name")
        start = match.end()
        if not _secret_name(name):
            out.append(text[position:start])
            position = start
            continue
        to_line_end = False
        scheme = _HEADER_SCHEME.match(text, start)
        if scheme is not None:
            start = scheme.end()
            if _is_header_key(name) or scheme.group(0).strip().lower() == "digest":
                to_line_end = True
        end = _value_end(
            text,
            start,
            name,
            multiline,
            to_line_end=to_line_end,
            unterminated=unterminated,
        )
        value = text[start:end]
        if not value or _is_placeholder(value) or value.lower() in _NON_SECRET_VALUES:
            out.append(text[position:end])
        else:
            out.append(text[position:start])
            out.append(_REDACTED)
        position = max(end, start)
    out.append(text[position:])
    return "".join(out)


def _redact_flags(text: str) -> str:
    out: list[str] = []
    position = 0
    while True:
        match = _FLAG_SEPARATOR.search(text, position)
        if match is None:
            break
        name = match.group("flag").lstrip("-")
        start = match.end()
        if not _secret_name(name) or start >= len(text):
            out.append(text[position:start])
            position = start
            continue
        to_line_end = False
        scheme = _HEADER_SCHEME.match(text, start)
        if scheme is not None:
            start = scheme.end()
            if scheme.group(0).strip().lower() == "digest":
                to_line_end = True
        elif text[start] == "-":
            out.append(text[position:start])
            position = start
            continue
        placeholder_end = _placeholder_end(
            text, start, _HEADER_STRUCTURED_FOLLOW if to_line_end else _VALUE_STOP
        )
        if placeholder_end is not None:
            end = placeholder_end
        elif to_line_end:
            line_end = text.find("\n", start)
            end = len(text) if line_end == -1 else line_end
        elif text[start] in "\"'":
            end = _quoted_or_concat_end(text, start, _CONCAT_STOP, multiline=False)
        else:
            end = _plain_end(text, start, _WHITESPACE | frozenset("\"'"))
        value = text[start:end]
        if not value or _is_placeholder(value) or value.lower() in _NON_SECRET_VALUES:
            out.append(text[position:end])
        else:
            out.append(text[position:start])
            out.append(_REDACTED)
        position = max(end, start)
    out.append(text[position:])
    return "".join(out)


def _redact_bearer(text: str) -> str:
    out: list[str] = []
    position = 0
    while True:
        match = _BEARER_PREFIX.search(text, position)
        if match is None:
            break
        start = match.end()
        if start >= len(text) or text[start] in _WHITESPACE:
            out.append(text[position:start])
            position = start
            continue
        placeholder_end = _placeholder_end(text, start, _VALUE_STOP)
        if placeholder_end is not None:
            end = placeholder_end
        elif text[start] in "\"'":
            end = _quoted_or_concat_end(text, start, _CONCAT_STOP, multiline=False)
        else:
            end = _plain_end(text, start, _VALUE_STOP)
        value = text[start:end]
        if not value or _is_placeholder(value) or value.lower() in _NON_SECRET_VALUES:
            out.append(text[position:end])
        else:
            out.append(text[position:start])
            out.append(_REDACTED)
        position = max(end, start)
    out.append(text[position:])
    return "".join(out)


def _redact_pem(text: str) -> str:
    out: list[str] = []
    position = 0
    while True:
        begin = _PEM_BEGIN.search(text, position)
        if begin is None:
            break
        end = _PEM_END.search(text, begin.end())
        out.append(text[position : begin.start()])
        out.append(_REDACTED)
        if end is None:  # an unterminated block hides everything after it
            return "".join(out)
        position = end.end()
    out.append(text[position:])
    return "".join(out)


def _placeholder(name: str, placeholder: str, text: str) -> str:
    # ``<`` / ``>`` guards keep an already inserted ``<user>`` from matching again.
    return re.sub(rf"(?<![\w.<-]){re.escape(name)}(?![\w>-])", placeholder, text)


def _redact_secrets(text: str, identity: _Identity) -> str:
    for value in identity.secrets:
        text = text.replace(value, _REDACTED)
    text = _redact_pem(text)
    text = _URL_CREDENTIALS.sub(f"{_REDACTED}@", text)
    text = _redact_keyed(text, multiline=True)
    text = _redact_flags(text)
    text = _redact_bearer(text)
    return _TOKEN_SHAPED.sub(_REDACTED, text)


def _redact_host_details(text: str, roots: Sequence[str], identity: _Identity) -> str:
    text = _WINDOWS_PATH.sub("<host-path>", text)
    text = _POSIX_PATH.sub(_path_redactor(roots), text)
    text = _IPV4.sub("<ip>", text)
    text = _IPV6.sub("<ip>", text)
    if len(identity.hostname) >= 3:
        text = _placeholder(identity.hostname, "<host>", text)
    for name in identity.users:
        text = _placeholder(name, "<user>", text)
    return text


def _redact_exec_stream(text: str, identity: _Identity) -> str:
    # ``podman exec`` interleaves the container's stderr with host tool messages:
    # credentials are found across the whole stream (a quoted value may span lines),
    # and each line then gets the path policy of its writer.
    text = _redact_secrets(text, identity)
    return "\n".join(
        _redact_host_details(
            line,
            _HOST_SYSTEM_ROOTS if _HOST_TOOL_LINE.search(line) else _CONTAINER_ROOTS,
            identity,
        )
        for line in text.split("\n")
    )


def bounded_diagnostic(
    text: Any, *, host_side: bool = False, exec_stream: bool = False
) -> str | None:
    """Return the redacted tail of ``text``, at most :data:`DIAGNOSTIC_MAX_CHARS` characters.

    Bytes are decoded as UTF-8 with replacement. ``None`` and blank input yield ``None``.
    ``host_side`` marks text produced on the host (not inside the fixed image), where
    only standard system paths stay readable. ``exec_stream`` marks a ``podman exec``
    stderr stream: lines written by host tools (Podman, the OCI runtime, ``newuidmap``)
    get the host-side policy and the container's own lines keep the image roots. The
    function is idempotent, so re-bounding an already bounded diagnostic is safe.
    """

    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = _CONTROL.sub("", _ANSI_ESCAPE.sub("", str(text).replace("\r", "\n"))).strip()
    # Our own truncation marker is not backend text; never redact inside it.
    was_truncated = text.startswith(_TRUNCATED)
    if was_truncated:
        text = text[len(_TRUNCATED) :]
    if len(text) > _SCAN_MAX_CHARS:
        # A partial line may have lost a path or credential label before this window.
        text = text[-_SCAN_MAX_CHARS:].partition("\n")[2]
    identity = _identity()
    if exec_stream and not host_side:
        text = _redact_exec_stream(text, identity).strip()
    else:
        roots = _HOST_SYSTEM_ROOTS if host_side else _CONTAINER_ROOTS
        text = _redact_host_details(_redact_secrets(text, identity), roots, identity).strip()
    if not text:
        return None
    if was_truncated or len(text) > DIAGNOSTIC_MAX_CHARS:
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
