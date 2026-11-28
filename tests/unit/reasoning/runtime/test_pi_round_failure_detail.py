"""A failed continued Pi round's message keeps its cause, bounded and redacted."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.agents.external.agents._pi.failure import (
    ROUND_FAILURE_DETAIL_LIMIT,
    round_failure_detail,
)


def test_long_stderr_never_pushes_out_the_provider_error_or_exit_status() -> None:
    detail = round_failure_detail(
        {
            "provider_error": "terminated: upstream closed the stream",
            "assistant_stop_reason": "error",
            "returncode": 1,
            "stderr": "noise line\n" * 2000 + "last stderr line",
        }
    )
    assert "provider_error=terminated: upstream closed the stream" in detail
    assert "assistant_stop_reason=error" in detail
    assert "returncode=1" in detail
    assert detail.endswith("last stderr line")
    assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")


def test_each_short_field_is_capped_on_its_own() -> None:
    detail = round_failure_detail({"provider_error": "p" * 5000, "returncode": 7})
    assert "returncode=7" in detail
    assert "p" * 401 not in detail


def test_credentials_and_home_directories_are_redacted() -> None:
    detail = round_failure_detail(
        {
            "provider_error": "401 for Authorization: Bearer abc.def-123",
            "stderr": (
                'request {"api_key": "sk-live-1234567890"} token=t0ps3cret '
                "password: hunter2 at /home/alice/.pi/agent/models.json and /root/.cache"
            ),
        }
    )
    for secret in ("abc.def-123", "sk-live-1234567890", "t0ps3cret", "hunter2", "alice", "/root"):
        assert secret not in detail
    assert "[REDACTED]" in detail
    assert "~/.pi/agent/models.json" in detail


def test_no_diagnostics_adds_nothing() -> None:
    assert round_failure_detail({"pi_run_id": "x", "stderr": ""}) == ""


def test_secrets_inside_structured_fields_are_redacted_before_serialization() -> None:
    detail = round_failure_detail(
        {
            "extension_errors": ['request failed {"api_key": "SECRETX1"}'],
            "provider_error": {
                "message": "denied",
                "api_key": "SECRETX2",
                "nested": ["token=SECRETX3"],
            },
        }
    )
    for secret in ("SECRETX1", "SECRETX2", "SECRETX3"):
        assert secret not in detail
    assert "denied" in detail


def test_zero_valued_diagnostics_are_kept() -> None:
    detail = round_failure_detail({"returncode": 0, "timeout_s": 0, "empty_response": False})
    assert "returncode=0" in detail
    assert "timeout_s=0" in detail
    assert "empty_response" not in detail


def test_combined_detail_stays_within_the_limit() -> None:
    metadata = {
        name: "v" * 5000 for name in ("provider_error", "identity_error", "compaction_error")
    }
    metadata.update(extension_errors=["e" * 5000], image_isolation_errors=["i" * 5000])
    metadata.update(stderr="s" * 5000, returncode=1)
    detail = round_failure_detail(metadata)
    assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")
    assert detail.startswith(": provider_error=vvv")


def test_other_common_credential_shapes_are_redacted() -> None:
    detail = round_failure_detail(
        {
            "stderr": (
                "Authorization: Basic dXNlcjpwYXNzd29yZA== "
                "Authorization: Token abcdef0123456789 "
                "GET https://api.example/v1?key=QUERYSECRET&x=1 "
                "https://user:URLPASS@host.example/path "
                "{'api_key': 'REPRSECRET'} secret=PLAINSECRET OPENAI_KEY=ENVSECRET"
            )
        }
    )
    for secret in (
        "dXNlcjpwYXNzd29yZA",
        "abcdef0123456789",
        "QUERYSECRET",
        "URLPASS",
        "REPRSECRET",
        "PLAINSECRET",
        "ENVSECRET",
    ):
        assert secret not in detail
    assert "x=1" in detail


@pytest.mark.parametrize(
    "text",
    [
        'Authorization: Digest username="fixture-user", response="private phrase with spaces"',
        '{"api_key": "private phrase with spaces"}',
        "password='private phrase with spaces'",
        '{"client_secret": "private phrase \\"with escaped quotes\\""}',
        "Authorization: CustomScheme private phrase with spaces",
    ],
)
def test_complete_credential_values_are_redacted(text):
    detail = round_failure_detail({"stderr": text + "\nRuntimeError: hook failed"})
    for private in ("fixture-user", "private", "phrase", "spaces", "escaped quotes"):
        assert private not in detail
    assert "[REDACTED]" in detail
    assert detail.endswith("RuntimeError: hook failed")


def test_quoted_authorization_preserves_other_fields_and_is_idempotent():
    from alphaapollo.reasoning.agents.external.agents._pi.failure import redact_diagnostic

    text = '{"Authorization": "Basic private phrase", "error": "hook failed"}'
    expected = '{"Authorization": "[REDACTED]", "error": "hook failed"}'
    assert redact_diagnostic(text) == expected
    assert redact_diagnostic(expected) == expected
