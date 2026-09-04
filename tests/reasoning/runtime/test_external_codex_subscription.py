# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import base64
import json
import os
import threading
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external.agents._codex import subscription as subscription_module
from alphaapollo.reasoning.runtime.external.agents._codex.subscription import (
    AuthFileSubscriptionCredentialSource,
    ChatGPTSubscriptionTransport,
    HostCodexSubscription,
    SubscriptionCredentialError,
    SubscriptionCredentials,
)
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    ResponsesUpstreamRequest,
)

REAL_ACCOUNT_ID = "workspace-real-7"
OTHER_ACCOUNT_ID = "workspace-other-8"
REAL_ACCESS_TOKEN = ""
ROTATED_ACCESS_TOKEN = ""
ID_TOKEN = ""


def _jwt(payload: Mapping[str, Any]) -> str:
    def encode(value: Mapping[str, Any]) -> str:
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    return f"{encode({'alg': 'none'})}.{encode(payload)}.signature"


REAL_ACCESS_TOKEN = _jwt({"sub": "host-user", "generation": 1})
ROTATED_ACCESS_TOKEN = _jwt({"sub": "host-user", "generation": 2})
ID_TOKEN = _jwt(
    {
        "https://api.openai.com/auth": {
            "chatgpt_account_id": REAL_ACCOUNT_ID,
            "chatgpt_plan_type": "pro",
        }
    }
)


def _auth_record(**token_overrides: Any) -> dict[str, Any]:
    tokens = {
        "id_token": ID_TOKEN,
        "access_token": REAL_ACCESS_TOKEN,
        "refresh_token": "host-refresh-secret",
        "account_id": REAL_ACCOUNT_ID,
        **token_overrides,
    }
    return {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": tokens,
        "last_refresh": "2026-09-02T00:00:00Z",
    }


def _write_auth_file(
    tmp_path: Path,
    *,
    record: Mapping[str, Any] | None = None,
    name: str = "auth.json",
) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(record or _auth_record()), encoding="utf-8")
    path.chmod(0o600)
    return path


def _credentials(
    *,
    access_token: str = REAL_ACCESS_TOKEN,
    account_id: str = REAL_ACCOUNT_ID,
    plan_type: str | None = "pro",
) -> SubscriptionCredentials:
    return SubscriptionCredentials(
        access_token=access_token,
        account_id=account_id,
        plan_type=plan_type,
    )


class _StaticCredentialSource:
    def __init__(self, credentials: SubscriptionCredentials) -> None:
        self.credentials = credentials
        self.current_calls = 0
        self.refresh_calls: list[str] = []
        self.closed = False
        self.failure: BaseException | None = None

    def current(self) -> SubscriptionCredentials:
        self.raise_if_failed()
        self.current_calls += 1
        return self.credentials

    def refresh(self, *, expected_account_id: str) -> SubscriptionCredentials:
        self.raise_if_failed()
        self.refresh_calls.append(expected_account_id)
        return self.credentials

    def raise_if_failed(self) -> None:
        if self.failure is not None:
            raise SubscriptionCredentialError("credential source is failed") from self.failure

    def close(self) -> None:
        self.closed = True


def test_auth_file_reads_exact_chatgpt_account_and_plan_claims(tmp_path: Path) -> None:
    source = AuthFileSubscriptionCredentialSource(_write_auth_file(tmp_path))

    credentials = source.current()

    assert credentials.access_token == REAL_ACCESS_TOKEN
    assert credentials.account_id == REAL_ACCOUNT_ID
    assert credentials.plan_type == "pro"
    assert "host-refresh-secret" not in repr(credentials)
    assert REAL_ACCESS_TOKEN not in repr(credentials)
    assert REAL_ACCOUNT_ID not in repr(credentials)
    assert REAL_ACCESS_TOKEN not in repr(source)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.update(extra=True),
        lambda record: record["tokens"].update(extra=True),
        lambda record: record["tokens"].pop("refresh_token"),
        lambda record: record["tokens"].update(refresh_token=7),
        lambda record: record.update(auth_mode="apikey"),
        lambda record: record.update(OPENAI_API_KEY="must-not-be-present"),
        lambda record: record.update(agent_identity={"token": "must-not-be-present"}),
    ],
)
def test_auth_file_schema_is_closed(
    tmp_path: Path,
    mutate: Any,
) -> None:
    record = _auth_record()
    mutate(record)
    path = _write_auth_file(tmp_path, record=record)

    with pytest.raises(SubscriptionCredentialError):
        AuthFileSubscriptionCredentialSource(path)


def test_auth_file_rejects_duplicate_json_fields(tmp_path: Path) -> None:
    path = tmp_path / "auth.json"
    path.write_text(
        '{"auth_mode":"chatgpt","auth_mode":"chatgpt","tokens":{}}',
        encoding="utf-8",
    )
    path.chmod(0o600)

    with pytest.raises(SubscriptionCredentialError, match="invalid"):
        AuthFileSubscriptionCredentialSource(path)


@pytest.mark.parametrize("unsafe_kind", ["permissions", "symlink", "directory", "fifo", "hardlink"])
def test_auth_file_rejects_unsafe_filesystem_objects(
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    safe = _write_auth_file(tmp_path, name="safe-auth.json")
    candidate = tmp_path / "unsafe-auth.json"
    if unsafe_kind == "permissions":
        candidate = safe
        candidate.chmod(0o640)
    elif unsafe_kind == "symlink":
        candidate.symlink_to(safe)
    elif unsafe_kind == "directory":
        candidate.mkdir(mode=0o700)
    elif unsafe_kind == "fifo":
        os.mkfifo(candidate, mode=0o600)
    else:
        os.link(safe, candidate)

    with pytest.raises(SubscriptionCredentialError, match="permissions are unsafe"):
        AuthFileSubscriptionCredentialSource(candidate)


def test_refresh_authority_rejects_a_writable_parent_at_preflight(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    auth_file = _write_auth_file(shared)
    shared.chmod(0o770)

    with pytest.raises(SubscriptionCredentialError, match="directory is unsafe"):
        AuthFileSubscriptionCredentialSource(
            auth_file,
            refresh_callback=lambda _request: subscription_module._CodexRefreshResponse(),
        )


@pytest.mark.parametrize(
    ("id_claim", "message"),
    [
        (
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": OTHER_ACCOUNT_ID,
                    "chatgpt_plan_type": "pro",
                }
            },
            "account identity is inconsistent",
        ),
        (
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": REAL_ACCOUNT_ID,
                    "chatgpt_plan_type": 7,
                }
            },
            "plan identity is invalid",
        ),
        (
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": REAL_ACCOUNT_ID,
                    "chatgpt_plan_type": "pro",
                    "chatgpt_account_is_fedramp": True,
                }
            },
            "FedRAMP subscription accounts are unsupported",
        ),
    ],
)
def test_auth_file_rejects_inconsistent_identity_claims(
    tmp_path: Path,
    id_claim: Mapping[str, Any],
    message: str,
) -> None:
    path = _write_auth_file(tmp_path, record=_auth_record(id_token=_jwt(id_claim)))

    with pytest.raises(SubscriptionCredentialError, match=message):
        AuthFileSubscriptionCredentialSource(path)


def test_auth_file_error_and_repr_do_not_disclose_token_or_path(tmp_path: Path) -> None:
    secret_token = "secret-access-token-that-is-not-a-jwt"
    secret_path_fragment = "private-user-auth-location"
    path = _write_auth_file(
        tmp_path,
        record=_auth_record(access_token=secret_token),
        name=f"{secret_path_fragment}.json",
    )

    with pytest.raises(SubscriptionCredentialError) as caught:
        AuthFileSubscriptionCredentialSource(path)

    rendered = " ".join(
        (
            repr(caught.value),
            str(caught.value),
            "".join(traceback.format_exception(caught.value)),
        )
    )
    assert secret_token not in rendered
    assert secret_path_fragment not in rendered


def test_subscription_transport_uses_only_fixed_route_and_host_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _Response:
        status = 200
        reason = "OK"

        def getheaders(self) -> list[tuple[str, str]]:
            return [
                ("content-type", "text/event-stream"),
                ("set-cookie", "host-session-secret"),
                ("chatgpt-account-id", REAL_ACCOUNT_ID),
                ("x-openai-internal-codex-responses-lite", "true"),
                ("x-openai-account-routing", "private-route"),
                ("x-request-id", "host-request-id"),
            ]

        def read1(self, _size: int) -> bytes:
            return b""

    class _Connection:
        sock = None

        def __init__(self, host: str, port: int, timeout: float) -> None:
            captured.update(host=host, port=port, timeout=timeout)

        def request(
            self,
            method: str,
            path: str,
            *,
            body: bytes,
            headers: Mapping[str, str],
        ) -> None:
            captured.update(
                method=method,
                path=path,
                body=body,
                headers=tuple(headers.items()),
            )

        def getresponse(self) -> _Response:
            return _Response()

        def close(self) -> None:
            captured["close_calls"] = captured.get("close_calls", 0) + 1

    monkeypatch.setattr(subscription_module.http.client, "HTTPSConnection", _Connection)
    monkeypatch.setattr(subscription_module, "_install_bounded_connector", lambda *a, **k: None)
    monkeypatch.setattr(subscription_module, "_connect_http_connection", lambda *a, **k: None)
    source = _StaticCredentialSource(_credentials())
    transport = ChatGPTSubscriptionTransport(source)
    body = b'{"model":"gpt-5.6-sol","stream":true}'
    response = transport.send(
        ResponsesUpstreamRequest(
            request_id="request-7",
            body=body,
            headers=(
                ("content-type", "application/json"),
                ("Authorization", "Bearer sandbox-secret"),
                ("ChatGPT-Account-Id", "sandbox-account"),
                ("X-OpenAI-Internal-Codex-Responses-Lite", "false"),
            ),
            timeout_s=3,
        ),
        threading.Event(),
    )
    assert response.headers == (("content-type", "text/event-stream"),)
    assert list(response.body) == []
    response.close()
    transport.close()

    assert captured["host"] == "chatgpt.com"
    assert captured["port"] == 443
    assert captured["method"] == "POST"
    assert captured["path"] == "/backend-api/codex/responses"
    assert captured["body"] == body
    values_by_name: dict[str, list[str]] = {}
    for name, value in captured["headers"]:
        values_by_name.setdefault(name.lower(), []).append(value)
    assert values_by_name["authorization"] == [f"Bearer {REAL_ACCESS_TOKEN}"]
    assert values_by_name["chatgpt-account-id"] == [REAL_ACCOUNT_ID]
    assert values_by_name["x-openai-internal-codex-responses-lite"] == ["true"]
    assert values_by_name["content-length"] == [str(len(body))]
    assert "sandbox-secret" not in repr(captured["headers"])
    assert "sandbox-account" not in repr(captured["headers"])
    assert source.current_calls == 1
    assert source.closed is False
    assert captured["close_calls"] == 1


def test_host_subscription_exposes_only_jwt_shaped_task_markers() -> None:
    source = _StaticCredentialSource(_credentials())
    subscription = HostCodexSubscription(source)

    tokens = subscription.login_tokens()

    assert len(tokens.access_token.split(".")) == 3
    assert tokens.access_token != REAL_ACCESS_TOKEN
    assert tokens.account_id.startswith("episode-")
    assert tokens.account_id != REAL_ACCOUNT_ID
    assert tokens.plan_type == "pro"
    rendered = repr(subscription)
    assert REAL_ACCESS_TOKEN not in rendered
    assert REAL_ACCOUNT_ID not in rendered
    subscription.close()
    assert source.closed is True


def test_host_subscription_normalizes_a_missing_plan_to_pinned_unknown() -> None:
    source = _StaticCredentialSource(_credentials(plan_type=None))
    subscription = HostCodexSubscription(source)

    assert subscription.login_tokens().plan_type == "unknown"

    subscription.close()


@pytest.mark.parametrize(
    ("reason", "account_id"),
    [
        ("expired", "current"),
        ("unauthorized", "other"),
    ],
)
def test_host_subscription_refresh_accepts_only_unauthorized_for_current_marker(
    reason: str,
    account_id: str,
) -> None:
    source = _StaticCredentialSource(_credentials())
    subscription = HostCodexSubscription(source)
    login = subscription.login_tokens()
    previous_account_id = login.account_id if account_id == "current" else "another-marker"

    with pytest.raises(SubscriptionCredentialError, match="refresh"):
        subscription.refresh_tokens(
            reason=reason,
            previous_account_id=previous_account_id,
        )

    assert source.refresh_calls == []


def test_host_subscription_refresh_rotates_task_token_and_uses_real_account() -> None:
    source = _StaticCredentialSource(
        _credentials(access_token=ROTATED_ACCESS_TOKEN, plan_type="business")
    )
    subscription = HostCodexSubscription(source)
    login = subscription.login_tokens()

    refreshed = subscription.refresh_tokens(
        reason="unauthorized",
        previous_account_id=login.account_id,
    )

    assert refreshed.access_token != login.access_token
    assert len(refreshed.access_token.split(".")) == 3
    assert refreshed.account_id == login.account_id
    assert refreshed.plan_type == "business"
    assert source.refresh_calls == [REAL_ACCOUNT_ID]


def test_auth_file_refresh_reloads_an_external_same_account_rotation(tmp_path: Path) -> None:
    auth_file = _write_auth_file(tmp_path)
    source = AuthFileSubscriptionCredentialSource(auth_file)
    rotated_file = _write_auth_file(
        tmp_path,
        record=_auth_record(access_token=ROTATED_ACCESS_TOKEN),
        name="rotated-auth.json",
    )
    rotated_file.replace(auth_file)

    refreshed = source.refresh(expected_account_id=REAL_ACCOUNT_ID)

    assert refreshed.access_token == ROTATED_ACCESS_TOKEN
    assert refreshed.account_id == REAL_ACCOUNT_ID
    assert source.current().access_token == ROTATED_ACCESS_TOKEN


def test_auth_file_refresh_uses_fixed_codex_exchange_and_persists_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    rotated_refresh_token = "rotated-host-refresh-secret"

    class _Response:
        status = 200

        def read(self, size: int) -> bytes:
            assert size == subscription_module._MAX_REFRESH_RESPONSE_BYTES + 1
            return json.dumps(
                {
                    "access_token": ROTATED_ACCESS_TOKEN,
                    "refresh_token": rotated_refresh_token,
                }
            ).encode()

    class _Connection:
        sock = None

        def __init__(self, host: str, port: int, timeout: float) -> None:
            captured.update(host=host, port=port, timeout=timeout)

        def request(
            self,
            method: str,
            path: str,
            *,
            body: bytes,
            headers: Mapping[str, str],
        ) -> None:
            captured.update(
                method=method,
                path=path,
                body=json.loads(body),
                headers=dict(headers),
            )

        def getresponse(self) -> _Response:
            return _Response()

        def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr(subscription_module.http.client, "HTTPSConnection", _Connection)
    monkeypatch.setattr(subscription_module, "_install_bounded_connector", lambda *a, **k: None)
    monkeypatch.setattr(subscription_module, "_connect_http_connection", lambda *a, **k: None)
    auth_file = _write_auth_file(tmp_path)
    original_inode = auth_file.stat().st_ino
    source = AuthFileSubscriptionCredentialSource(
        auth_file,
        refresh_callback=subscription_module._exchange_codex_refresh_token,
    )

    refreshed = source.refresh(expected_account_id=REAL_ACCOUNT_ID)

    persisted = json.loads(auth_file.read_bytes())
    assert refreshed.access_token == ROTATED_ACCESS_TOKEN
    assert refreshed.account_id == REAL_ACCOUNT_ID
    assert persisted["tokens"] == {
        "id_token": ID_TOKEN,
        "access_token": ROTATED_ACCESS_TOKEN,
        "refresh_token": rotated_refresh_token,
        "account_id": REAL_ACCOUNT_ID,
    }
    assert persisted["last_refresh"] != "2026-09-02T00:00:00Z"
    assert auth_file.stat().st_ino != original_inode
    assert auth_file.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob(".auth.json.*.tmp"))
    expected_body = {
        "client_id": subscription_module._CODEX_OAUTH_CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": "host-refresh-secret",
    }
    assert captured["host"] == subscription_module._OPENAI_AUTH_HOST
    assert captured["port"] == subscription_module._OPENAI_AUTH_PORT
    assert captured["timeout"] == subscription_module._AUTH_REFRESH_TIMEOUT_S
    assert captured["method"] == "POST"
    assert captured["path"] == subscription_module._OPENAI_AUTH_PATH
    assert captured["body"] == expected_body
    assert captured["headers"] == {
        "content-type": "application/json",
        "content-length": str(len(json.dumps(expected_body, separators=(",", ":")).encode())),
    }
    assert captured["closed"] is True


@pytest.mark.parametrize("failure_kind", ["account_drift", "unrotated", "callback"])
def test_auth_refresh_failure_is_sticky_and_does_not_leak(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    secret_detail = "host-refresh-callback-secret"
    calls = 0

    def refresh(
        request: subscription_module._CodexRefreshRequest,
    ) -> subscription_module._CodexRefreshResponse:
        nonlocal calls
        calls += 1
        assert request.refresh_token == "host-refresh-secret"
        if failure_kind == "account_drift":
            return subscription_module._CodexRefreshResponse(
                access_token=ROTATED_ACCESS_TOKEN,
                id_token=_jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_account_id": OTHER_ACCOUNT_ID,
                            "chatgpt_plan_type": "pro",
                        }
                    }
                ),
            )
        if failure_kind == "unrotated":
            return subscription_module._CodexRefreshResponse()
        raise RuntimeError(secret_detail)

    source = AuthFileSubscriptionCredentialSource(
        _write_auth_file(tmp_path),
        refresh_callback=refresh,
    )

    with pytest.raises(SubscriptionCredentialError) as caught:
        source.refresh(expected_account_id=REAL_ACCOUNT_ID)

    assert secret_detail not in "".join(traceback.format_exception(caught.value))
    for operation in (
        source.current,
        source.raise_if_failed,
        lambda: source.refresh(expected_account_id=REAL_ACCOUNT_ID),
    ):
        with pytest.raises(SubscriptionCredentialError, match="authority is failed"):
            operation()
    assert calls == 1


def test_auth_refresh_callback_timeout_is_sticky(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_callback = threading.Event()

    def refresh(
        _request: subscription_module._CodexRefreshRequest,
    ) -> subscription_module._CodexRefreshResponse:
        release_callback.wait(1)
        return subscription_module._CodexRefreshResponse(access_token=ROTATED_ACCESS_TOKEN)

    monkeypatch.setattr(subscription_module, "_REFRESH_CALLBACK_TIMEOUT_S", 0.01)
    source = AuthFileSubscriptionCredentialSource(
        _write_auth_file(tmp_path),
        refresh_callback=refresh,
    )

    try:
        with pytest.raises(SubscriptionCredentialError, match="refresh failed"):
            source.refresh(expected_account_id=REAL_ACCOUNT_ID)
        with pytest.raises(SubscriptionCredentialError, match="authority is failed"):
            source.current()
    finally:
        release_callback.set()
