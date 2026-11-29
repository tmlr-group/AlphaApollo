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
        name: "vvv " * 1250 for name in ("provider_error", "identity_error", "compaction_error")
    }
    metadata.update(extension_errors=["eee " * 1250], image_isolation_errors=["iii " * 1250])
    metadata.update(stderr="sss " * 1250, returncode=1)
    detail = round_failure_detail(metadata)
    assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")
    # Scalars come first, so the combined cap can never drop the exit status.
    assert detail.startswith(": returncode=1; provider_error=vvv")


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


def test_auth_scheme_words_in_ordinary_messages_are_kept() -> None:
    detail = round_failure_detail(
        {"provider_error": "Token validation failed; Basic authentication required"}
    )
    assert detail == ": provider_error=Token validation failed; Basic authentication required"


def test_authorization_header_values_are_redacted_whatever_the_scheme() -> None:
    detail = round_failure_detail(
        {
            "stderr": (
                "Authorization: Basic dXNlcjpwYXNz "
                '{"Authorization": "Token abcdef0123456789"} '
                "Proxy-Authorization: Digest qop=auth,nonce=xyz "
                "Bearer abcdefghijklmnop"
            )
        }
    )
    for secret in ("dXNlcjpwYXNz", "abcdef0123456789", "qop=auth", "abcdefghijklmnop"):
        assert secret not in detail


def test_bare_tokens_and_cookies_are_redacted() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJl"
    detail = round_failure_detail(
        {
            "stderr": (
                f"ghp_{'a1' * 12} github_pat_{'B2' * 12} AKIAABCDEFGHIJKLMNOP "
                f"AIza{'c' * 35} xoxb-123456789012-abc {jwt}\n"
                "Cookie: session=SESSIONSECRET; theme=dark\nnext line kept"
            )
        }
    )
    for secret in (
        "ghp_a1",
        "github_pat_",
        "AKIAABCDEFGHIJKLMNOP",
        "AIzaccc",
        "xoxb-123",
        jwt,
        "SESSIONSECRET",
    ):
        assert secret not in detail
    assert "next line kept" in detail


def test_redaction_of_long_adversarial_input_is_bounded() -> None:
    import time

    started = time.monotonic()
    detail = round_failure_detail(
        {
            "provider_error": "a-" * 500_000,
            "stderr": "a-" * 500_000,
            "extension_errors": ["a-" * 500_000],
        }
    )
    assert time.monotonic() - started < 2
    assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")


def test_a_secret_cut_at_the_kept_slice_edge_stays_redacted() -> None:
    # The key sits just outside the reported tail; the margin keeps it in view.
    detail = round_failure_detail({"stderr": "x" * 5000 + " api_key=" + "S" * 100 + "y" * 1950})
    assert "S" not in detail.replace("stderr", "")


def _secret_slices(secret: str, width: int = 40) -> list[str]:
    return [secret[start : start + width] for start in range(0, len(secret) - width + 1, width)]


def test_long_credentials_straddling_the_stderr_cut_never_leak() -> None:
    """A credential longer than any margin, starting before the reported tail."""

    import random
    import string

    rng = random.Random(7)

    def b64url(size: int) -> str:
        return "".join(rng.choice(string.ascii_letters + string.digits + "-_") for _ in range(size))

    jwt = "eyJhbGciOiJSUzI1NiJ9." + b64url(900) + "." + b64url(300)
    opaque = b64url(1200)
    for secret, header in ((jwt, "Authorization: Bearer "), (opaque, "Authorization: Bearer ")):
        for trailing in range(0, 2600, 100):
            detail = round_failure_detail(
                {
                    "returncode": 1,
                    "provider_error": "upstream rejected the request",
                    "stderr": "HTTP 401 request headers: "
                    + header
                    + secret
                    + "\n"
                    + "y" * trailing,
                }
            )
            assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")
            for piece in _secret_slices(secret[3:]):
                assert piece not in detail, (trailing, piece)


def test_unrecognized_token_split_by_the_tail_cut_is_dropped() -> None:
    opaque = "Q" * 3000  # no prefix any pattern recognizes once its start is cut off
    detail = round_failure_detail({"stderr": opaque + " final line"})
    assert "QQQQ" not in detail
    assert detail.endswith("[REDACTED] final line")


def test_cookie_redaction_keeps_the_rest_of_a_json_record() -> None:
    detail = round_failure_detail(
        {"stderr": '{"headers": {"Cookie": "session=SECRETSESSION; theme=dark"}, "status": 529}'}
    )
    assert "SECRETSESSION" not in detail
    assert '"status": 529' in detail


def test_url_token_userinfo_without_password_is_redacted() -> None:
    detail = round_failure_detail(
        {"stderr": "clone https://ghp_shortTOKEN@github.com/x failed; https://u:pw@host/y"}
    )
    assert "ghp_shortTOKEN" not in detail
    assert ":pw@" not in detail
    assert "github.com/x failed" in detail


def test_secret_values_under_an_auth_mapping_key_are_redacted() -> None:
    detail = round_failure_detail({"provider_error": {"auth": ["user", "pa55word"], "code": 401}})
    assert "pa55word" not in detail
    assert '"code": 401' in detail


@pytest.mark.parametrize("field", ["stderr", "provider_error", "extension_errors"])
@pytest.mark.parametrize(
    "prefix",
    [
        'password="',
        'Authorization: "',
        'Proxy-Authorization: "',
        'Authorization: Digest username="',
    ],
)
def test_oversized_quoted_credentials_are_not_cut_before_redaction(field, prefix) -> None:
    # Whitespace and newlines inside a quoted value prevent a truncated suffix
    # from being recognized as a credential, even at a complete line boundary.
    secret = "SYNTHETIC_PRIVATE_WORD with spaces\n" * 2500
    value = prefix + secret + '"'
    assert len(value) > 64 * 1024
    metadata = {"returncode": 17, "timeout_s": 2.5, "assistant_stop_reason": "error"}
    metadata[field] = (
        [{"type": "RuntimeError", "message": value}] if field == "extension_errors" else value
    )
    detail = round_failure_detail(metadata)
    assert "SYNTHETIC_PRIVATE_WORD" not in detail
    assert "with spaces" not in detail
    assert "[REDACTED]" in detail
    assert "returncode=17" in detail
    assert "timeout_s=2.5" in detail
    assert "assistant_stop_reason=error" in detail
    if field == "extension_errors":
        assert '"type": "RuntimeError"' in detail
    assert len(detail) <= ROUND_FAILURE_DETAIL_LIMIT + len(": ")


def test_oversized_serialized_fallback_cannot_leak_a_partial_quoted_value() -> None:
    class Failure:
        def __str__(self) -> str:
            return 'password="' + "SYNTHETIC_PRIVATE_WORD " * 4000 + '"'

    detail = round_failure_detail({"provider_error": Failure(), "returncode": 23})
    assert "SYNTHETIC_PRIVATE_WORD" not in detail
    assert "[REDACTED]" in detail
    assert "returncode=23" in detail


def test_hyphenated_jwt_lookalikes_stay_linear_and_real_jwts_are_redacted() -> None:
    import time

    started = time.monotonic()
    round_failure_detail({"stderr": "eyJ-" * 16380, "provider_error": "eyJ-" * 16380})
    round_failure_detail({"extension_errors": ["eyJ-" * 16384] * 64})
    assert time.monotonic() - started < 1
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJl"
    assert jwt not in round_failure_detail({"stderr": f"token was {jwt} (expired)"})


def test_structured_fields_are_bounded_in_items_and_size() -> None:
    from alphaapollo.reasoning.agents.external.agents._pi import failure

    redacted = failure._redacted_value([f"error {index} " + "x" * 10_000 for index in range(500)])
    assert len(redacted) == failure._NESTED_ITEM_LIMIT + 1
    assert redacted[-1] == f"... {500 - failure._NESTED_ITEM_LIMIT} more"
    assert all(len(item) <= failure._NESTED_SCAN_LIMIT for item in redacted)
    detail = round_failure_detail({"extension_errors": [f"error {index}" for index in range(500)]})
    assert "error 0" in detail


def test_a_token_after_the_tail_scan_cut_never_leaks() -> None:
    """An oversized stderr is withheld whole so a token near 64 KiB never leaks."""

    import random
    import string

    from alphaapollo.reasoning.agents.external.agents._pi import failure

    rng = random.Random(3)

    def rnd(size: int) -> str:
        return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(size))

    window = failure._REDACTION_SCAN_LIMIT - len(failure._REDACTED)
    for shift in range(0, 60, 7):
        token = rnd(40)
        cookies = "".join(f"Cookie: sid={rnd(3000)}; csrftoken={rnd(200)}\n" for _ in range(19))
        suffix = token + "\n" + cookies
        suffix = suffix[:-1] + rnd(window - len(suffix) - shift) + "\n"
        stderr = "HTTP 401 request headers: Authorization: Bearer " + rnd(shift) + suffix
        detail = round_failure_detail({"returncode": 1, "stderr": stderr})
        assert token not in detail, shift


def test_long_single_line_stderr_keeps_its_tail_as_str_and_bytes() -> None:
    line = "x " * 10_000 + "Error: upstream 502 Bad Gateway"
    for stderr in (line, line.encode()):
        detail = round_failure_detail({"returncode": 1, "stderr": stderr})
        assert detail.endswith("Error: upstream 502 Bad Gateway")
    oversized = "x " * 40_000 + "Error: upstream 502 Bad Gateway"
    for stderr in (oversized, oversized.encode()):
        detail = round_failure_detail({"returncode": 1, "stderr": stderr})
        assert detail == ": returncode=1; stderr=[REDACTED]"


def test_a_context_and_value_on_separate_lines_of_a_long_stderr_are_redacted() -> None:
    token = "Zq8mKp2LxV7nRt4WbY9cHs3JdF6gQe1A"
    shapes = (
        "Authorization: Bearer\n{t}",
        "Bearer\n{t}",
        "Authorization:\n{t}",
        "password =\n{t}",
        "Bearer\r\n{t}",
        "Bearer\n\n{t}",
        "Proxy-Authorization:\nDigest {t}",
        'Proxy-Authorization:\nDigest username="alice", response="{t}"',
    )
    for shape in shapes:
        for prefix in ("x " * 10_000, '{"a":' + '"v",' * 5_000 + "}"):
            stderr = prefix + " " + shape.format(t=token) + "\nexit 1"
            detail = round_failure_detail({"returncode": 1, "stderr": stderr})
            assert token not in detail, shape
            assert "alice" not in detail, shape
            assert detail.endswith("exit 1")
        oversized = "x " * 36_000 + " " + shape.format(t=token) + "\nexit 1"
        detail = round_failure_detail({"returncode": 1, "stderr": oversized})
        assert token not in detail, shape
        assert "alice" not in detail, shape


def test_the_scan_window_start_never_leaks_a_value_whatever_the_cut_offset() -> None:
    """Sweep the 64 KiB boundary across each context and value."""

    import random
    import string

    from alphaapollo.reasoning.agents.external.agents._pi import failure

    rng = random.Random(5)

    def rnd(size: int) -> str:
        return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(size))

    keep = failure._REDACTION_SCAN_LIMIT - len(failure._REDACTED)
    shapes = (
        "Authorization: Bearer {t}",
        "Authorization: Bearer\n{t}",
        "Bearer\n\n{t}",
        "Proxy-Authorization:\nDigest {t}",
        "password =\n{t}",
        "OPENAI_API_KEY = {t}",
    )
    cookies = "".join(f"Cookie: sid={rnd(3000)}\n" for _ in range(21))
    for shape in shapes:
        token = rnd(40)
        core = shape.format(t=token)
        for start in range(len(core)):
            body = core[start:] + "\n" + cookies
            body = body[:-1] + rnd(keep - len(body)) + "\n"
            stderr = "HEAD " * 2000 + core[:start] + body
            detail = round_failure_detail({"returncode": 1, "stderr": stderr})
            for piece in (token[:14], token[13:27], token[-14:]):
                assert piece not in detail, (shape, start)


def test_hugging_face_tokens_dict_keys_and_deep_nesting() -> None:
    hf = "hf_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z"
    assert hf not in round_failure_detail({"stderr": f"HF_TOKEN={hf}; hub {hf}"})
    detail = round_failure_detail(
        {"provider_error": {f"Bearer\n{hf}": 1, '{"api_key": "SECRETKEY1"}': 2}}
    )
    assert hf not in detail and "SECRETKEY1" not in detail
    nested: dict = {}
    cursor = nested
    for _ in range(5000):
        cursor["a"] = {}
        cursor = cursor["a"]
    assert round_failure_detail({"provider_error": nested}).startswith(": provider_error=")


def test_secrets_after_a_newline_in_exceptions_and_bytes_are_redacted() -> None:
    for value in (
        RuntimeError("oops\nBearer abcdefghijkl123456"),
        b"oops\nBearer abcdefghijkl123456",
        [RuntimeError("x\nsk-abcdefghijk12345")],
    ):
        detail = round_failure_detail({"provider_error": value})
        assert "abcdefghijkl123456" not in detail
        assert "sk-abcdefghijk12345" not in detail


def test_cyclic_and_branching_nested_structures_stay_bounded() -> None:
    import time

    cyclic: list = []
    cyclic.extend([cyclic] * 4)

    dag: list = ["leaf"]
    for _ in range(16):
        dag = [dag] * 32

    huge_key = 'password="' + "SYNTHETIC_PRIVATE_KEY " * 1000 + '"'
    started = time.monotonic()
    for payload in (cyclic, dag, {huge_key: "SYNTHETIC_PRIVATE_VAL", "ok": 1}):
        detail = round_failure_detail({"provider_error": payload})
        assert detail.startswith(": provider_error=")
        assert "SYNTHETIC_PRIVATE_KEY" not in detail
        assert "SYNTHETIC_PRIVATE_VAL" not in detail
    assert time.monotonic() - started < 1
