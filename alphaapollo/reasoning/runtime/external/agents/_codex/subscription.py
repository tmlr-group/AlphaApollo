# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Host-only ChatGPT subscription authority for reviewed Codex Episodes.

The sandbox authenticates to its loopback relay with one opaque, task-local JWT
marker.  Real ChatGPT access tokens and account routing stay in this module and
are injected only on the final trusted-host hop.  The default auth-file source
is deliberately read-only: OAuth refresh and credential-store mutation remain
owned by Codex (or another host auth manager), never reimplemented here.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import os
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.reasoning.runtime.external.agents._codex.app_server import (
    CHATGPT_PLAN_TYPES,
    CodexSubscriptionAuth,
    CodexSubscriptionTokens,
)
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    ResponsesModelProxyError,
    ResponsesUpstreamRequest,
    ResponsesUpstreamResponse,
    ResponsesUpstreamTransport,
)
from alphaapollo.reasoning.runtime.external.bridge.responses_model_proxy import (
    _HTTP_CONNECT_TIMEOUT_S,
    _connect_http_connection,
    _HttpConnectionOwner,
    _install_bounded_connector,
)

__all__ = [
    "CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY",
    "AuthFileSubscriptionCredentialSource",
    "ChatGPTSubscriptionTransport",
    "HostCodexSubscription",
    "SubscriptionCredentialError",
    "SubscriptionCredentialSource",
    "SubscriptionCredentials",
    "probe_subscription_auth_file",
]

CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY = "chatgpt-codex-responses-v1"
_CHATGPT_HOST = "chatgpt.com"
_CHATGPT_PORT = 443
_CHATGPT_RESPONSES_PATH = "/backend-api/codex/responses"
_RESPONSES_LITE_HEADER = "x-openai-internal-codex-responses-lite"
_RESPONSES_LITE_VALUE = "true"
_MAX_AUTH_FILE_BYTES = 128 * 1024
_REFRESH_CALLBACK_TIMEOUT_S = 8.0
_AUTH_FILE_KEYS = frozenset(
    {
        "auth_mode",
        "OPENAI_API_KEY",
        "tokens",
        "last_refresh",
        "agent_identity",
        "personal_access_token",
        "bedrock_api_key",
        "bedrock_access_keys",
    }
)
_TOKEN_KEYS = frozenset({"id_token", "access_token", "refresh_token", "account_id"})
_OPENAI_AUTH_CLAIM = "https://api.openai.com/auth"
_HOST_CONTROLLED_HEADERS = frozenset(
    {
        "authorization",
        "chatgpt-account-id",
        "content-length",
        "x-openai-fedramp",
        "x-openai-internal-codex-responses-lite",
    }
)
_SANDBOX_RESPONSE_HEADERS = frozenset({"content-type"})


class SubscriptionCredentialError(RuntimeError):
    """The host subscription authority could not provide a safe credential."""


@dataclass(frozen=True, slots=True, repr=False)
class SubscriptionCredentials:
    """One real host credential snapshot; repr and equality never reveal it."""

    access_token: str = field(repr=False, compare=False)
    account_id: str = field(repr=False, compare=False)
    plan_type: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _line_safe_non_empty(self.access_token, "subscription access token")
        _jwt_payload(self.access_token, name="subscription access token")
        _line_safe_non_empty(self.account_id, "subscription account id")
        if self.plan_type is not None:
            _line_safe_non_empty(self.plan_type, "subscription plan type")


class SubscriptionCredentialSource(Protocol):
    """Trusted host source with explicit account-stable token rotation."""

    def current(self) -> SubscriptionCredentials: ...

    def refresh(self, *, expected_account_id: str) -> SubscriptionCredentials: ...

    def raise_if_failed(self) -> None: ...

    def close(self) -> None: ...


class AuthFileSubscriptionCredentialSource:
    """Read a locked Codex ChatGPT auth cache without ever modifying it.

    ``refresh_callback`` is an optional host-owned authority.  It may ask the
    official Codex credential manager to refresh and return a new snapshot.  If
    omitted, refresh re-reads the same secure file, which supports an external
    manager that atomically rotated it and fails closed otherwise.
    """

    def __init__(
        self,
        auth_file: Path | str,
        *,
        refresh_callback: Callable[[str], SubscriptionCredentials] | None = None,
    ) -> None:
        path = Path(auth_file)
        if not path.is_absolute() or path == Path(path.anchor):
            raise ValueError("subscription auth file must be a non-root absolute path")
        if refresh_callback is not None and not callable(refresh_callback):
            raise TypeError("subscription refresh_callback must be callable")
        self._path = path
        self._refresh_callback = refresh_callback
        self._lock = threading.RLock()
        self._closed = False
        self._failure: BaseException | None = None
        self._credentials = _read_codex_auth_file(path)

    def current(self) -> SubscriptionCredentials:
        with self._lock:
            self._raise_if_unavailable()
            return self._credentials

    def refresh(self, *, expected_account_id: str) -> SubscriptionCredentials:
        _line_safe_non_empty(expected_account_id, "expected subscription account id")
        with self._lock:
            self._raise_if_unavailable()
            previous = self._credentials
            try:
                refreshed = (
                    _bounded_refresh_callback(
                        self._refresh_callback,
                        expected_account_id=expected_account_id,
                    )
                    if self._refresh_callback is not None
                    else _read_codex_auth_file(self._path)
                )
            except BaseException:  # noqa: BLE001 - callback details may contain credentials
                failure = SubscriptionCredentialError("subscription credential refresh failed")
                self._failure = failure
                raise failure from None
            try:
                if not isinstance(refreshed, SubscriptionCredentials):
                    raise TypeError("subscription refresh authority returned an invalid snapshot")
                if not secrets.compare_digest(refreshed.account_id, expected_account_id):
                    raise SubscriptionCredentialError(
                        "subscription refresh changed the fixed host account"
                    )
                if secrets.compare_digest(refreshed.access_token, previous.access_token):
                    raise SubscriptionCredentialError(
                        "subscription refresh did not rotate the host access token"
                    )
            except BaseException as exc:  # noqa: BLE001 - validation failure is permanently fatal
                failure = (
                    exc
                    if isinstance(exc, SubscriptionCredentialError)
                    else SubscriptionCredentialError("subscription credential refresh failed")
                )
                self._failure = failure
                raise failure from None
            self._credentials = refreshed
            return refreshed

    def raise_if_failed(self) -> None:
        with self._lock:
            if self._failure is not None:
                raise SubscriptionCredentialError(
                    "subscription credential authority is failed"
                ) from self._failure

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def _raise_if_unavailable(self) -> None:
        if self._closed:
            raise SubscriptionCredentialError("subscription credential authority is closed")
        if self._failure is not None:
            raise SubscriptionCredentialError(
                "subscription credential authority is failed"
            ) from self._failure


class ChatGPTSubscriptionTransport(ResponsesUpstreamTransport):
    """Fixed ChatGPT Responses route with credentials read per request."""

    def __init__(self, source: SubscriptionCredentialSource) -> None:
        if not all(
            callable(getattr(source, method, None))
            for method in ("current", "refresh", "raise_if_failed", "close")
        ):
            raise TypeError("subscription transport requires a credential source")
        self._source = source
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._connections: set[_HttpConnectionOwner] = set()
        self._closed = False

    def send(
        self,
        request: ResponsesUpstreamRequest,
        cancel: threading.Event,
    ) -> ResponsesUpstreamResponse:
        if cancel.is_set():
            raise ResponsesModelProxyError("subscription request was cancelled before dispatch")
        credentials = self._source.current()
        connection = http.client.HTTPSConnection(
            _CHATGPT_HOST,
            _CHATGPT_PORT,
            timeout=request.timeout_s,
        )
        owner = _HttpConnectionOwner(connection)
        with self._lock:
            if self._closed:
                owner.close()
                raise ResponsesModelProxyError("subscription transport is closed")
            self._connections.add(owner)
        owner.watch_cancel(cancel)
        try:
            with owner.io():
                connect_deadline = time.monotonic() + min(
                    float(request.timeout_s),
                    _HTTP_CONNECT_TIMEOUT_S,
                )
                _install_bounded_connector(
                    connection,
                    owner,
                    cancel=cancel,
                    deadline=connect_deadline,
                )
                _connect_http_connection(
                    connection,
                    owner,
                    cancel=cancel,
                    deadline=connect_deadline,
                )
                raw_socket = owner.raw_socket
                if raw_socket is not None:
                    raw_socket.settimeout(request.timeout_s)
                outgoing = {
                    name: value
                    for name, value in request.headers
                    if name.lower() not in _HOST_CONTROLLED_HEADERS
                }
                outgoing["chatgpt-account-id"] = credentials.account_id
                outgoing[_RESPONSES_LITE_HEADER] = _RESPONSES_LITE_VALUE
                outgoing["authorization"] = f"Bearer {credentials.access_token}"
                outgoing["content-length"] = str(len(request.body))
                connection.request(
                    "POST",
                    _CHATGPT_RESPONSES_PATH,
                    body=request.body,
                    headers=outgoing,
                )
                response = connection.getresponse()
                headers = tuple(
                    (name.lower(), value)
                    for name, value in response.getheaders()
                    if name.lower() in _SANDBOX_RESPONSE_HEADERS
                )
        except BaseException:
            try:
                owner.close()
            finally:
                self._discard_connection(owner)
            raise

        def chunks() -> Iterator[bytes]:
            deadline = time.monotonic() + request.timeout_s
            while not cancel.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("subscription Responses stream exceeded its deadline")
                try:
                    with owner.io():
                        raw_socket = owner.raw_socket
                        if raw_socket is not None:
                            raw_socket.settimeout(max(0.001, remaining))
                        chunk = response.read1(48 * 1024)
                except (OSError, http.client.IncompleteRead) as exc:
                    if cancel.is_set():
                        raise ResponsesModelProxyError(
                            "subscription Responses stream was cancelled"
                        ) from exc
                    if owner.revoked:
                        raise ResponsesModelProxyError(
                            "subscription Responses stream was revoked"
                        ) from exc
                    raise
                if not chunk:
                    return
                yield chunk
            raise ResponsesModelProxyError("subscription Responses stream was cancelled")

        def close_response() -> None:
            try:
                owner.close()
            finally:
                self._discard_connection(owner)

        return ResponsesUpstreamResponse(
            status=response.status,
            reason=response.reason or "",
            headers=headers,
            body=chunks(),
            close_callback=close_response,
        )

    def close(self) -> None:
        with self._close_lock:
            with self._lock:
                self._closed = True
                connections = tuple(self._connections)
                self._connections.clear()
            error: BaseException | None = None
            for owner in connections:
                try:
                    owner.close()
                except BaseException as exc:  # noqa: BLE001 - retain first cleanup failure
                    error = error or exc
            if error is not None:
                raise error

    def _discard_connection(self, owner: _HttpConnectionOwner) -> None:
        with self._lock:
            self._connections.discard(owner)


class HostCodexSubscription(CodexSubscriptionAuth):
    """Bind one real host account to opaque App Server relay markers."""

    def __init__(self, source: SubscriptionCredentialSource) -> None:
        credentials = source.current()
        self._source = source
        self._real_account_id = credentials.account_id
        self._tokens = CodexSubscriptionTokens(
            access_token=_task_local_jwt(),
            account_id=f"episode-{secrets.token_urlsafe(24)}",
            plan_type=credentials.plan_type or "unknown",
        )
        self.transport = ChatGPTSubscriptionTransport(source)
        self._lock = threading.RLock()
        self._closed = False

    def login_tokens(self) -> CodexSubscriptionTokens:
        with self._lock:
            self._raise_if_closed()
            self._source.raise_if_failed()
            return self._tokens

    def refresh_tokens(
        self,
        *,
        reason: str,
        previous_account_id: str,
    ) -> CodexSubscriptionTokens:
        with self._lock:
            self._raise_if_closed()
            if reason != "unauthorized":
                raise SubscriptionCredentialError("subscription refresh reason is unsupported")
            if not secrets.compare_digest(previous_account_id, self._tokens.account_id):
                raise SubscriptionCredentialError(
                    "subscription refresh referred to another task-local account marker"
                )
            refreshed = self._source.refresh(expected_account_id=self._real_account_id)
            self._tokens = CodexSubscriptionTokens(
                access_token=_task_local_jwt(),
                account_id=self._tokens.account_id,
                plan_type=refreshed.plan_type or "unknown",
            )
            return self._tokens

    def raise_if_failed(self) -> None:
        self._source.raise_if_failed()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        error: BaseException | None = None
        for resource in (self.transport, self._source):
            try:
                resource.close()
            except BaseException as exc:  # noqa: BLE001 - cleanup is fail closed
                error = error or exc
        if error is not None:
            raise error

    def _raise_if_closed(self) -> None:
        if self._closed:
            raise SubscriptionCredentialError("subscription authority is closed")


def probe_subscription_auth_file(auth_file: Path | str) -> None:
    """Validate one host cache without returning credentials or its location."""

    source = AuthFileSubscriptionCredentialSource(auth_file)
    source.close()


def _read_codex_auth_file(path: Path) -> SubscriptionCredentials:
    try:
        before = path.lstat()
    except OSError:
        raise SubscriptionCredentialError("subscription auth cache is unavailable") from None
    if not _safe_auth_file_stat(before):
        raise SubscriptionCredentialError("subscription auth cache permissions are unsafe")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise SubscriptionCredentialError("subscription auth cache is unavailable") from None
    try:
        try:
            opened = os.fstat(descriptor)
            if not _safe_auth_file_stat(opened) or (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise SubscriptionCredentialError("subscription auth cache changed while opening")
            payload = os.read(descriptor, _MAX_AUTH_FILE_BYTES + 1)
            after = os.fstat(descriptor)
            if not _safe_auth_file_stat(after) or (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ) != (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns):
                raise SubscriptionCredentialError("subscription auth cache changed while reading")
        except OSError:
            raise SubscriptionCredentialError("subscription auth cache is unavailable") from None
    finally:
        os.close(descriptor)
    if len(payload) > _MAX_AUTH_FILE_BYTES:
        raise SubscriptionCredentialError("subscription auth cache exceeds its byte limit")
    try:
        record = json.loads(payload, object_pairs_hook=_reject_duplicate_object_keys)
    except (RecursionError, UnicodeDecodeError, ValueError):
        raise SubscriptionCredentialError("subscription auth cache is invalid") from None
    if not isinstance(record, Mapping) or set(record) - _AUTH_FILE_KEYS:
        raise SubscriptionCredentialError("subscription auth cache fields are unsupported")
    if record.get("auth_mode") != "chatgpt" or record.get("OPENAI_API_KEY") is not None:
        raise SubscriptionCredentialError("subscription auth cache is not a ChatGPT login")
    if any(
        record.get(field_name) is not None
        for field_name in (
            "agent_identity",
            "personal_access_token",
            "bedrock_api_key",
            "bedrock_access_keys",
        )
    ):
        raise SubscriptionCredentialError("subscription auth cache contains another auth mode")
    last_refresh = record.get("last_refresh")
    if last_refresh is not None:
        _line_safe_non_empty(last_refresh, "subscription last refresh timestamp")
    tokens = record.get("tokens")
    if not isinstance(tokens, Mapping) or set(tokens) != _TOKEN_KEYS:
        raise SubscriptionCredentialError("subscription token cache fields are unsupported")
    access_token = tokens.get("access_token")
    id_token = tokens.get("id_token")
    refresh_token = tokens.get("refresh_token")
    account_id = tokens.get("account_id")
    if not all(
        isinstance(value, str) and value
        for value in (access_token, id_token, refresh_token, account_id)
    ):
        raise SubscriptionCredentialError("subscription token cache is incomplete")
    _line_safe_non_empty(id_token, "subscription id token")
    _line_safe_non_empty(refresh_token, "subscription refresh token")
    claims = _jwt_payload(id_token, name="subscription id token")
    auth_claim = claims.get(_OPENAI_AUTH_CLAIM, {})
    if auth_claim is None:
        auth_claim = {}
    if not isinstance(auth_claim, Mapping):
        raise SubscriptionCredentialError("subscription id token auth claim is invalid")
    claimed_account = auth_claim.get("chatgpt_account_id")
    if claimed_account is not None and (
        not isinstance(claimed_account, str)
        or not secrets.compare_digest(claimed_account, account_id)
    ):
        raise SubscriptionCredentialError("subscription account identity is inconsistent")
    fedramp = auth_claim.get("chatgpt_account_is_fedramp")
    if fedramp not in (None, False):
        raise SubscriptionCredentialError("FedRAMP subscription accounts are unsupported")
    plan_type = auth_claim.get("chatgpt_plan_type")
    if plan_type is not None and (
        not isinstance(plan_type, str) or plan_type not in CHATGPT_PLAN_TYPES
    ):
        raise SubscriptionCredentialError("subscription plan identity is invalid")
    return SubscriptionCredentials(
        access_token=access_token,
        account_id=account_id,
        plan_type=plan_type,
    )


def _jwt_payload(token: str, *, name: str) -> Mapping[str, Any]:
    parts = token.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise SubscriptionCredentialError(f"{name} is not a JWT")
    encoded = parts[1]
    padding = "=" * (-len(encoded) % 4)
    try:
        raw = base64.b64decode(encoded + padding, altchars=b"-_", validate=True)
        payload = json.loads(raw, object_pairs_hook=_reject_duplicate_object_keys)
    except (binascii.Error, RecursionError, UnicodeDecodeError, ValueError):
        raise SubscriptionCredentialError(f"{name} payload is invalid") from None
    if not isinstance(payload, Mapping):
        raise SubscriptionCredentialError(f"{name} payload must be an object")
    return payload


def _safe_auth_file_stat(value: os.stat_result) -> bool:
    return bool(
        stat.S_ISREG(value.st_mode)
        and value.st_nlink == 1
        and value.st_uid == os.geteuid()
        and not value.st_mode & 0o077
    )


def _task_local_jwt() -> str:
    header = "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0"
    payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {"sub": f"episode-{secrets.token_urlsafe(24)}"},
                separators=(",", ":"),
            ).encode("utf-8")
        )
        .decode("ascii")
        .rstrip("=")
    )
    return f"{header}.{payload}.{secrets.token_urlsafe(32)}"


def _bounded_refresh_callback(
    callback: Callable[[str], SubscriptionCredentials],
    *,
    expected_account_id: str,
) -> SubscriptionCredentials:
    completed = threading.Event()
    outcome: list[SubscriptionCredentials | BaseException] = []

    def invoke() -> None:
        try:
            outcome.append(callback(expected_account_id))
        except BaseException as exc:  # noqa: BLE001 - transported only to the redaction boundary
            outcome.append(exc)
        finally:
            completed.set()

    threading.Thread(
        target=invoke,
        name="codex-subscription-refresh",
        daemon=True,
    ).start()
    if not completed.wait(_REFRESH_CALLBACK_TIMEOUT_S):
        raise SubscriptionCredentialError("subscription credential refresh timed out")
    result = outcome[0]
    if isinstance(result, BaseException):
        raise result
    return result


def _line_safe_non_empty(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(character in value for character in "\r\n\0")
    ):
        raise SubscriptionCredentialError(f"{name} must be non-empty and line-safe")
    return value


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result
