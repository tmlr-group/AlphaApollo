"""Podman-free contract tests for the canonical Apollo-Bio sandbox."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alphacore.execution.tools.schemas import ToolCallRecord
from pydantic import BaseModel, ConfigDict

from alphaapollo.domains.bio.tools.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)
from alphaapollo.domains.bio.tools.sandbox_diagnostics import (
    DIAGNOSTIC_MAX_CHARS,
    bounded_diagnostic,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import BIO_TOOL_SANDBOX_PROFILE

_DIGEST = "a" * 64
_IMAGE = f"localhost/alphaapollo-bio-vc@sha256:{_DIGEST}"


class EchoResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    value: str


class FakeBackend:
    def __init__(self, *, result_call_id: str | None = None) -> None:
        self.files: dict[str, bytes] = {}
        self.released = False
        self.result_call_id = result_call_id

    @property
    def image_digest(self) -> str:
        return f"sha256:{_DIGEST}"

    def copy_in(self, host_src: str, container_path: str) -> None:
        self.files[container_path] = Path(host_src).read_bytes()

    def copy_out(self, container_path: str, host_dest: str) -> None:
        Path(host_dest).write_bytes(self.files[container_path])

    def exec_argv(self, argv) -> ToolCallRecord:
        if argv[:2] == ["mkdir", "-p"]:
            return ToolCallRecord(tool_id="test", exit_code=0)
        if argv[0] == "sha256sum":
            digest = hashlib.sha256(self.files[argv[1]]).hexdigest()
            return ToolCallRecord(tool_id="test", stdout=f"{digest}  {argv[1]}\n", exit_code=0)
        request = json.loads(self.files["/workspace/request.json"])
        payload = {
            "schema_version": 1,
            "tool_id": request["tool_id"],
            "call_id": self.result_call_id or request["call_id"],
            "status": "ok",
            "outputs": [],
            "data": {"value": request["arguments"]["value"]},
        }
        self.files["/workspace/result.json"] = json.dumps(payload).encode()
        return ToolCallRecord(tool_id="test", exit_code=0)

    def release(self) -> None:
        self.released = True


class FakeManager:
    def __init__(self, backend: FakeBackend) -> None:
        self.backend = backend
        self.profile = None

    def acquire(self, *, kind: str, profile):
        assert kind == "podman"
        self.profile = profile
        return self.backend


def _sandbox(
    tmp_path: Path, *, backend: FakeBackend | None = None, max_result_bytes: int = 1024 * 1024
) -> tuple[BioToolSandbox, ArtifactStore, FakeBackend, FakeManager]:
    store = ArtifactStore(tmp_path / "artifacts")
    backend = backend or FakeBackend()
    manager = FakeManager(backend)
    binding = BioSandboxToolBinding(
        tool_id="echo",
        image=_IMAGE,
        entrypoint=(
            "python",
            "/opt/alphaapollo-bio/container_entrypoint.py",
            "{request}",
            "{result}",
        ),
        inputs={"payload": StagedInput("payload", "inputs/payload.json", "application/json", 1024)},
        outputs={},
        profile=BIO_TOOL_SANDBOX_PROFILE,
        result_model=EchoResult,
        max_result_bytes=max_result_bytes,
    )
    return BioToolSandbox(binding, artifact_store=store, manager=manager), store, backend, manager


def test_execute_stages_a_digest_bearing_request_and_returns_receipt(tmp_path: Path) -> None:
    sandbox, store, backend, manager = _sandbox(tmp_path)
    ref = store.ref(store.put(b"{}", type_="application/json", created_by="test"))

    response = sandbox.execute(
        request=ToolRequest(call_id="call-1", tool_id="echo", arguments={"value": "ok"}),
        context=ExecutionContext(session_id="session-1"),
        input_artifacts={"payload": ref},
    )

    assert response.exit_code == 0, response.stderr
    body = json.loads(response.stdout)
    assert body["result"] == {"value": "ok"}
    assert body["sandbox_receipt"]["image_digest"] == f"sha256:{_DIGEST}"
    staged = json.loads(backend.files["/workspace/request.json"])
    assert staged["inputs"] == [
        {
            "logical_name": "payload",
            "relative_path": "inputs/payload.json",
            "sha256": ref.hash,
            "media_type": "application/json",
        }
    ]
    assert manager.profile.read_only_root is True
    assert backend.released is True
    assert response.artifacts[0].id == body["evidence_artifact_id"]


def test_execute_rejects_a_result_for_another_call(tmp_path: Path) -> None:
    sandbox, store, backend, _ = _sandbox(
        tmp_path, backend=FakeBackend(result_call_id="another-call")
    )
    ref = store.ref(store.put(b"{}", type_="application/json", created_by="test"))

    response = sandbox.execute(
        request=ToolRequest(call_id="call-1", tool_id="echo", arguments={"value": "ok"}),
        context=ExecutionContext(session_id="session-1"),
        input_artifacts={"payload": ref},
    )

    assert json.loads(response.stderr) == {"error": {"code": "invalid_tool_output"}}
    assert response.exit_code != 0
    assert backend.released is True


def test_binding_rejects_mutable_images_and_absolute_staging_paths() -> None:
    with pytest.raises(ValueError, match="digest"):
        BioSandboxToolBinding(
            tool_id="echo",
            image="localhost/alphaapollo-bio-vc:v1",
            entrypoint=("echo",),
            inputs={},
            outputs={},
            profile=BIO_TOOL_SANDBOX_PROFILE,
            result_model=EchoResult,
        )
    with pytest.raises(ValueError, match="relative"):
        BioSandboxToolBinding(
            tool_id="echo",
            image=_IMAGE,
            entrypoint=("echo",),
            inputs={
                "payload": StagedInput(
                    "payload", "/workspace/inputs/payload.json", "application/json", 1024
                )
            },
            outputs={},
            profile=BIO_TOOL_SANDBOX_PROFILE,
            result_model=EchoResult,
        )


def test_large_results_require_an_explicit_larger_binding_limit(tmp_path):
    value = "x" * (1024 * 1024 + 1)
    for cap, expected in [(1024 * 1024, False), (2 * 1024 * 1024, True)]:
        sandbox, store, backend, _ = _sandbox(tmp_path / str(cap), max_result_bytes=cap)
        ref = store.ref(store.put(b"{}", type_="application/json", created_by="test"))
        response = sandbox.execute(
            request=ToolRequest(call_id="large", tool_id="echo", arguments={"value": value}),
            context=ExecutionContext(session_id="large"),
            input_artifacts={"payload": ref},
        )
        assert (response.exit_code == 0) == expected
        assert backend.released
        if expected:
            assert json.loads(response.stdout)["result"]["value"] == value


def test_opt_in_podman_network_mode_preserves_historical_policy_identity(tmp_path):
    from dataclasses import asdict, field, make_dataclass

    # Exercise the appended Core field with both old and updated installed Core.
    profile_type = make_dataclass(
        "ExtendedProfile",
        [("podman_network_mode", str | None, field(default=None))],
        bases=(type(BIO_TOOL_SANDBOX_PROFILE),),
        frozen=True,
    )
    fields = asdict(BIO_TOOL_SANDBOX_PROFILE)
    fields.pop("podman_network_mode", None)
    sandbox, *_ = _sandbox(tmp_path)
    historical = "13ab197cb870fa2e8b3355946fe7c583662952f6bbae5ecc909063d8415fc852"
    assert sandbox._policy_digest(BIO_TOOL_SANDBOX_PROFILE) == historical
    assert sandbox._policy_digest(profile_type(**fields)) == historical
    fields["network"] = True
    default_network = profile_type(**fields)
    explicit_network = profile_type(
        **fields, podman_network_mode="slirp4netns:allow_host_loopback=true"
    )
    assert sandbox._policy_digest(default_network) != sandbox._policy_digest(explicit_network)


class _StartFailure(Exception):
    """Stands in for alphacore's PodmanBackendError raised by ``acquire``."""


class _FailingStartManager:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def acquire(self, *, kind: str, profile):
        raise self.error


class _NonzeroExitBackend(FakeBackend):
    def __init__(self, *, exit_code: int, stderr: str) -> None:
        super().__init__()
        self.exit_code = exit_code
        self.stderr = stderr

    def exec_argv(self, argv) -> ToolCallRecord:
        if argv[:2] == ["mkdir", "-p"] or argv[0] == "sha256sum":
            return super().exec_argv(argv)
        return ToolCallRecord(tool_id="test", stderr=self.stderr, exit_code=self.exit_code)


def _run_echo(sandbox: BioToolSandbox, store: ArtifactStore):
    ref = store.ref(store.put(b"{}", type_="application/json", created_by="test"))
    return sandbox.execute(
        request=ToolRequest(call_id="call-1", tool_id="echo", arguments={"value": "ok"}),
        context=ExecutionContext(session_id="session-1"),
        input_artifacts={"payload": ref},
    )


def test_a_podman_start_failure_surfaces_a_bounded_redacted_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BIO_TEST_API_TOKEN", "tok-value-that-must-not-leak")
    sandbox, store, _, _ = _sandbox(tmp_path)
    error = _StartFailure(
        "failed to start Podman container 'apollo-bio-1' from image "
        f"'{_IMAGE}': exit=126 stderr='Error: OCI runtime error: crun: "
        '{"msg":"error executing hook `/usr/bin/nvidia-cdi-hook` (exit code: 1)"} '
        "storage /srv/private-user/containers/storage token=tok-value-that-must-not-leak "
        f"{'x' * 2 * DIAGNOSTIC_MAX_CHARS} last line names the hook failure'"
    )
    sandbox._manager = _FailingStartManager(error)

    response = _run_echo(sandbox, store)

    assert response.exit_code == 1
    payload = json.loads(response.stderr)["error"]
    assert payload["code"] == "backend_failure"
    diagnostic = payload["details"]["diagnostic"]
    assert len(diagnostic) <= DIAGNOSTIC_MAX_CHARS
    assert diagnostic.startswith("[truncated] ")
    assert diagnostic.endswith("last line names the hook failure'")
    assert "/srv/private-user" not in response.stderr
    assert "tok-value-that-must-not-leak" not in response.stderr


def test_a_short_start_failure_keeps_the_exception_type_and_container_paths(
    tmp_path: Path,
) -> None:
    sandbox, store, _, _ = _sandbox(tmp_path)
    sandbox._manager = _FailingStartManager(
        _StartFailure(
            "exit=126 stderr='crun: error executing hook `/usr/bin/nvidia-cdi-hook` "
            "for /home/someone/.local/share/containers via /opt/site-podman/bin/podman "
            "and /usr/local/lib/custom.so; models in /models/team-a'"
        )
    )

    diagnostic = json.loads(_run_echo(sandbox, store).stderr)["error"]["details"]["diagnostic"]

    assert diagnostic.startswith("_StartFailure: exit=126")
    assert "/usr/bin/nvidia-cdi-hook" in diagnostic
    # Host-side text: /opt, /usr/local and /models are host locations here.
    for leaked in ("/home/someone", "/opt/site-podman", "/usr/local/lib", "/models/team-a"):
        assert leaked not in diagnostic, leaked
    assert "<host-path>" in diagnostic


def test_a_nonzero_container_exit_surfaces_the_stderr_tail(tmp_path: Path) -> None:
    noise = "noise line\n" * 1000
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "/opt/alphaapollo-bio/container_entrypoint.py", line 1, in <module>\n'
        f"{noise}"
        "RuntimeError: STATE backend failed (exit 1): StrictDataclassClassValidationError: "
        "hidden size is not a multiple of the number of attention heads\n"
    )
    backend = _NonzeroExitBackend(exit_code=1, stderr=stderr)
    sandbox, store, _, _ = _sandbox(tmp_path, backend=backend)

    response = _run_echo(sandbox, store)

    assert response.exit_code == 1
    assert backend.released is True
    error = json.loads(response.stderr)["error"]
    assert error["code"] == "backend_failure"
    diagnostic = error["details"]["diagnostic"]
    assert len(diagnostic) <= DIAGNOSTIC_MAX_CHARS
    assert diagnostic.endswith("not a multiple of the number of attention heads")


def test_a_timeout_keeps_its_code_and_an_empty_stderr_adds_no_details(tmp_path: Path) -> None:
    sandbox, store, _, _ = _sandbox(
        tmp_path, backend=_NonzeroExitBackend(exit_code=124, stderr="timed out after 5s")
    )
    timed_out = json.loads(_run_echo(sandbox, store).stderr)
    assert timed_out == {
        "error": {"code": "backend_timeout", "details": {"diagnostic": "timed out after 5s"}}
    }

    sandbox, store, _, _ = _sandbox(
        tmp_path / "silent", backend=_NonzeroExitBackend(exit_code=3, stderr="  \n")
    )
    assert json.loads(_run_echo(sandbox, store).stderr) == {"error": {"code": "backend_failure"}}


def test_bounded_diagnostic_redacts_host_identity_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BIO_TEST_SECRET", "s3cret-environment-value")
    text = (
        "open /data/users/alice/run/x.h5ad failed; C:\\Users\\alice\\x; ~/notes; "
        "/workspace/inputs/basal.h5ad /opt/arc-state/bin/python /models/state-model/x "
        "/opt/../etc/shadow OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwx "
        "Authorization: Bearer abc.def https://user:pw@example.org/x 10.1.2.3 "
        "s3cret-environment-value \x1b[31mred\x1b[0m"
    )

    once = bounded_diagnostic(text)

    for leaked in (
        "/data/users",
        "alice",
        "~/notes",
        "/etc/shadow",
        "sk-abcdefghijklmnopqrstuvwx",
        "abc.def",
        "user:pw",
        "10.1.2.3",
        "s3cret-environment-value",
        "\x1b",
    ):
        assert leaked not in once, leaked
    for kept in (
        "/workspace/inputs/basal.h5ad",
        "/opt/arc-state/bin/python",
        "/models/state-model/x",
        "OPENAI_API_KEY=<redacted>",
    ):
        assert kept in once, kept
    assert bounded_diagnostic(once) == once
    assert bounded_diagnostic(None) is None
    assert bounded_diagnostic(b"  ") is None


@pytest.mark.parametrize(
    "assignment",
    [
        "TOKEN=fixture-secret-value",
        "password=fixture-secret-value",
        "Api_Key: fixture-secret-value",
        '{"api_key": "fixture-secret-value with spaces"}',
        "{'credential': 'fixture-secret-value with spaces'}",
        '{"client_secret": "fixture-secret-value\\" with escaped quote"}',
        "AUTH=fixture-secret-value; status=failed",
        "Authorization: Bearer fixture-secret-value",
        "Authorization: Basic fixture-secret-value",
        "AUTHORIZATION=Basic fixture-secret-value",
        'Authorization: Digest username="fixture-secret-value", response="response-value"',
        '{"Authorization": "Basic fixture-secret-value", "error": "hook failed"}',
    ],
)
def test_diagnostic_redacts_bare_and_quoted_credential_fields(assignment):
    diagnostic = bounded_diagnostic(assignment)
    assert "fixture-secret-value" not in diagnostic
    assert "with spaces" not in diagnostic
    assert "with escaped quote" not in diagnostic
    assert "<redacted>" in diagnostic
    assert bounded_diagnostic(diagnostic) == diagnostic


def test_authorization_redaction_keeps_other_diagnostic_lines():
    text = (
        "RuntimeError: hook failed\n"
        "Authorization: CustomScheme fixture-secret-value another-secret\n"
        "container exited with code 1"
    )
    diagnostic = bounded_diagnostic(text)
    assert diagnostic == (
        "RuntimeError: hook failed\nAuthorization: <redacted>\ncontainer exited with code 1"
    )


@pytest.mark.parametrize("suffix", ["", "\nRuntimeError: hook failed"])
def test_diagnostic_drops_a_path_cut_inside_the_scan_window(suffix):
    text = "/srv/private/" + "private-component" * 5000 + suffix
    diagnostic = bounded_diagnostic(text)
    assert diagnostic == ("RuntimeError: hook failed" if suffix else None)


@pytest.mark.parametrize("prefix", ['Authorization: Digest username="', '{"api_key": "'])
def test_diagnostic_discards_a_cut_structured_credential_line(prefix):
    text = prefix + "x" * 70000 + '", response="fixture-secret-value"\nRuntimeError: hook failed'
    assert bounded_diagnostic(text) == "RuntimeError: hook failed"


def test_bounded_diagnostic_redacts_lowercase_and_structured_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER", "alicebio")
    text = (
        "api_key=lowercase-secret-1 password: colon-secret-2 "
        "{'password': 'py dict secret 3'} {\"token\": \"json-secret-4\"} "
        "client_secret=cs-secret-5 Access-Key: ak-secret-6 "
        "newuidmap 1234 0 1005 1 1 100000 65536: user alicebio not in /etc/subuid "
        "dial tcp [2001:db8::1]:443 fe80::1%eth0 2001:0db8:85a3:0000:0000:8a2e:0370:7334 "
        "kept: max_tokens: 8192 tokenizer 12:34:56 std::runtime_error KeyError: 'state'"
    )

    once = bounded_diagnostic(text)

    for leaked in (
        "lowercase-secret-1",
        "colon-secret-2",
        "py dict secret 3",
        "json-secret-4",
        "cs-secret-5",
        "ak-secret-6",
        "alicebio",
        "2001:db8::1",
        "fe80::1",
        "8a2e:0370:7334",
    ):
        assert leaked not in once, leaked
    for kept in (
        "api_key=<redacted>",
        "{'password': <redacted>}",
        '{"token": <redacted>}',
        "user <user>",
        "max_tokens: 8192",
        "tokenizer",
        "12:34:56",
        "std::runtime_error",
        "KeyError: 'state'",
    ):
        assert kept in once, kept
    assert bounded_diagnostic(once) == once


def test_bounded_diagnostic_covers_quoted_camel_case_and_flag_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = (
        'OPENAI_API_KEY="sk quoted value" accessToken=at-secret-1 '
        '{"secretAccessKey": "sak secret 2"} sessionToken: st-3 apiKey=ak4 '
        "--password hunter2 --api-key ab1 --token=tk-5 -secret s6 "
        "kept: maxTokens=8 --token-budget-only --verbose sortKey=name"
    )

    once = bounded_diagnostic(text)

    for leaked in (
        "sk quoted value",
        "quoted value",
        "at-secret-1",
        "sak secret 2",
        "st-3",
        "ak4",
        "hunter2",
        "ab1",
        "tk-5",
        "s6",
    ):
        assert leaked not in once, leaked
    for kept in (
        "OPENAI_API_KEY=<redacted>",
        "accessToken=<redacted>",
        '{"secretAccessKey": <redacted>}',
        "--password <redacted>",
        "--api-key <redacted>",
        "maxTokens=8",
        "--verbose",
        "sortKey=name",
    ):
        assert kept in once, kept
    assert bounded_diagnostic(once) == once


@pytest.mark.parametrize("name", ["user", "host"])
def test_placeholder_named_user_or_host_stays_idempotent(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("USER", name)
    monkeypatch.setenv("LOGNAME", name)
    once = bounded_diagnostic(f"newuidmap failed for user {name} on <host>")
    assert f" {name} on" not in once
    assert bounded_diagnostic(once) == once
    assert "<<" not in once


def test_exec_stream_applies_host_policy_only_to_host_tool_lines() -> None:
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "/opt/alphaapollo-bio/state_operation.py", line 214, in run_state\n'
        "RuntimeError: STATE backend failed\n"
        "Error: OCI runtime error: crun: cannot open /opt/site-podman/run/x.pid\n"
        'time=... level=warning msg="podman storage at /models/site/containers"\n'
    )

    diagnostic = bounded_diagnostic(stderr, exec_stream=True)

    assert '"/opt/alphaapollo-bio/state_operation.py"' in diagnostic
    assert "/opt/site-podman" not in diagnostic
    assert "/models/site" not in diagnostic
    assert bounded_diagnostic(diagnostic) == diagnostic


def test_a_nonzero_exec_redacts_host_tool_paths_but_keeps_container_frames(
    tmp_path: Path,
) -> None:
    stderr = (
        '  File "/opt/alphaapollo-bio/container_entrypoint.py", line 1, in <module>\n'
        "Error: crun: setns /opt/site/run/netns: permission denied\n"
    )
    sandbox, store, _, _ = _sandbox(
        tmp_path, backend=_NonzeroExitBackend(exit_code=1, stderr=stderr)
    )

    diagnostic = json.loads(_run_echo(sandbox, store).stderr)["error"]["details"]["diagnostic"]

    assert "/opt/alphaapollo-bio/container_entrypoint.py" in diagnostic
    assert "/opt/site/run" not in diagnostic


@pytest.mark.parametrize(
    "line",
    [
        'time="2026-11-28T00:00:00Z" level=warning msg="cannot read /opt/site/conf '
        '/usr/local/etc/containers/x"',
        "WARN[0000] /opt/site/storage.conf /usr/local/etc/containers/y",
        "ERRO[0001] reading /opt/site/x: /usr/local/z missing",
    ],
)
def test_exec_stream_treats_podman_log_formats_as_host_lines(line: str) -> None:
    stderr = '  File "/opt/alphaapollo-bio/state_operation.py", line 1\n' + line

    diagnostic = bounded_diagnostic(stderr, exec_stream=True)

    assert '"/opt/alphaapollo-bio/state_operation.py"' in diagnostic
    for leaked in ("/opt/site", "/usr/local"):
        assert leaked not in diagnostic, leaked


@pytest.mark.parametrize(
    "text",
    [
        "--" + "-".join(["token"] * (64 * 1024 // 6)),
        "-".join(["token"] * (64 * 1024 // 6)),
        "_".join(["token"] * (64 * 1024 // 6)),
        "--" + "a-" * (64 * 1024 // 2 - 1),
        "a" + "Token" * (64 * 1024 // 5),
        "A" * 65500 + "a=secret",
        "eyJ-" * 16375,
        "--password " * (64 * 1024 // 11),
        'password="' * (64 * 1024 // 10),
        'password="' + '\\"' * (64 * 1024 // 2 - 10),
        'password="unterminated\n' * 2800,
        "token:" * (64 * 1024 // 6),
        "1:" * (64 * 1024 // 2),
    ],
    ids=[
        "flag-token",
        "token-dash",
        "token-underscore",
        "flag-a",
        "camel",
        "upper-name-miss",
        "jwt-dashes",
        "flags",
        "quotes",
        "escaped-quotes",
        "unterminated-multiline-quotes",
        "colons",
        "ipv6ish",
    ],
)
@pytest.mark.parametrize("exec_stream", [False, True])
def test_adversarial_64kib_inputs_redact_in_linear_time(text: str, exec_stream: bool) -> None:
    import time

    started = time.perf_counter()
    bounded_diagnostic(text, exec_stream=exec_stream)
    assert time.perf_counter() - started < 1.0


def test_pascal_case_passphrase_and_switches_are_classified_by_name() -> None:
    text = (
        '{"SecretAccessKey": "wJalrSECRET", "SessionToken": "FQoGSECRET"} '
        "--passphrase pp-secret passphrase=pp-secret-2 --openai-api-key=sk-1 "
        "keep: --token-budget 100 --no-auth run.py --auth-method none useAuth: true "
        "hasPassword: false --max-tokens 512 --tokenizer bert"
    )

    once = bounded_diagnostic(text)

    for leaked in ("wJalrSECRET", "FQoGSECRET", "pp-secret", "sk-1"):
        assert leaked not in once, leaked
    for kept in (
        '{"SecretAccessKey": <redacted>, "SessionToken": <redacted>}',
        "--passphrase <redacted>",
        "--openai-api-key=<redacted>",
        "--token-budget 100",
        "--no-auth run.py",
        "--auth-method none",
        "useAuth: true",
        "hasPassword: false",
        "--max-tokens 512",
        "--tokenizer bert",
    ):
        assert kept in once, kept
    assert bounded_diagnostic("--token\nnext line") == "--token\nnext line"
    assert bounded_diagnostic(once) == once


@pytest.mark.parametrize("name", ["truncated", "redacted", "user", "host"])
def test_truncation_marker_and_placeholders_survive_any_user_name(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("USER", name)
    monkeypatch.setenv("LOGNAME", name)
    once = bounded_diagnostic("z" * (2 * DIAGNOSTIC_MAX_CHARS) + f" login {name} token=abc")
    assert once.startswith("[truncated] ")
    assert once.endswith(" login <user> token=<redacted>")
    assert bounded_diagnostic(once) == once
    assert bounded_diagnostic(bounded_diagnostic(once)) == once


_SECRET = "Zq9SeCrEt77"
_LEAK_CASES = [
    # A non-secret ``name: value`` does not hide a secret inside its value.
    f"ValueError: token={_SECRET}",
    f"KeyError: password={_SECRET}",
    f"ERROR:root:password={_SECRET}",
    f"WARNING:app.client:api_key={_SECRET}",
    f"INFO:x:token: {_SECRET}",
    f"level=error msg=token={_SECRET}",
    f"x=password={_SECRET}",
    f"env:API_KEY={_SECRET}",
    f"https://example.org/x?token={_SECRET}",
    f"https://example.org/x?access_token={_SECRET}&a=1",
    # Secret words in any position; environment names with a marker anywhere.
    f"DB_PASSWORD_PROD={_SECRET}",
    f"GITHUB_TOKEN_2={_SECRET}",
    f"SECRET_KEY_BASE={_SECRET}",
    f"AWS_ACCESS_KEY_ID={_SECRET}",
    f"SSH_KEY={_SECRET}",
    f"KEY={_SECRET}",
    f"OAUTH={_SECRET}",
    f"NO_AUTH_TOKEN={_SECRET}",
    f'{{"api_key_v2": "{_SECRET}"}}',
    f'{{"API_KEY": "{_SECRET}"}}',
    f'{{"token_value": "{_SECRET}"}}',
    f'{{"auth_header": "{_SECRET}"}}',
    f'{{"password_hash": "{_SECRET}"}}',
    f"oauth_provider_token={_SECRET}",
    f"auth_provider_secret={_SECRET}",
    f"--db-password-prod {_SECRET}",
    f"--token-v2 {_SECRET}",
    # Environment values run to whitespace; quoted values to the closing quote.
    f"DB_PASSWORD=a,{_SECRET}",
    f"OPENAI_API_KEY=a;{_SECRET}",
    f'API_KEY=ab"{_SECRET}',
    f'PASSWORD="{_SECRET}',
    f'PASSWORD="abc"{_SECRET}',
    f'password="abc"{_SECRET}',
    f'--password "abc"{_SECRET}',
    f'--password="abc"{_SECRET}',
    f'{{"password": "line1\nline2 {_SECRET}"}}',
    f'PASSWORD="unterminated-1\n{{"api_key": "{_SECRET}"}}',
    f'PASSWORD="unterminated-1\nRuntimeError: token="{_SECRET}"',
    'password="' + ("a" * 2000) + "\n" + ("b" * 3000) + f'{_SECRET}"',
    # Headers, schemes, cookies, URLs, shapes and PEM blocks.
    f"Proxy-Authorization: {_SECRET}",
    f"X-Upstream-Authorization: {_SECRET}",
    f"Authorization: Basic {_SECRET}",
    f"Authorization: token {_SECRET}",
    f'Authorization: Digest username="user", response="{_SECRET}"',
    f"Authorization: {_SECRET} extra-context",
    f'Authorization: "Basic abc" {_SECRET}',
    f'Proxy-Authorization: "Basic abc" {_SECRET}',
    f"AUTH: Bearer {_SECRET}",
    f"auth: Bearer {_SECRET}",
    f"AUTH=Bearer {_SECRET}",
    f"AUTH: Basic {_SECRET}",
    f'AUTH: Digest username="u", response="{_SECRET}"',
    f"api_key: Bearer {_SECRET}",
    f"X-Auth-Token: Bearer {_SECRET}",
    f"X-API-Key: Token {_SECRET}",
    f"token=Bearer {_SECRET}",
    f"--authorization Bearer {_SECRET}",
    f'Failed with Bearer "{_SECRET}" in header',
    f"Failed with Bearer '{_SECRET}' in header",
    f'{{"Authorization": "Basic {_SECRET}", "error": "hook failed"}}',
    f'{{"Cookie": "session={_SECRET}", "error": "hook failed"}}',
    f'--password "prefix \\"{_SECRET}\\" suffix"',
    f"Cookie: session={_SECRET}",
    f'Cookie: "abc"; session={_SECRET}',
    f"Set-Cookie: sessionid={_SECRET}; Path=/",
    f'Set-Cookie: "abc"; session={_SECRET}',
    f"redis://:{_SECRET}@cache:6379",
    "AKIAZQ9SECRET0000077",
    "AIza" + ("Zq9SeCrEt77" * 4)[:35],
    "glpat-Zq9SeCrEt77Zq9SeCrEt77",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.Zq9SeCrEt77Zq9SeCrEt77",
    f"-----BEGIN RSA PRIVATE KEY-----\n{_SECRET}\n-----END RSA PRIVATE KEY-----",
]


@pytest.mark.parametrize("text", _LEAK_CASES)
@pytest.mark.parametrize("exec_stream", [False, True])
def test_credentials_are_redacted_wherever_they_appear(text: str, exec_stream: bool) -> None:
    once = bounded_diagnostic(text, exec_stream=exec_stream)
    assert "Zq9SeCrEt77" not in once and "ZQ9SECRET" not in once, once
    assert bounded_diagnostic(once, exec_stream=exec_stream) == once


def test_header_schemes_and_call_syntax_survive_redaction() -> None:
    assert (
        bounded_diagnostic(f"Authorization: Basic {_SECRET}") == "Authorization: Basic <redacted>"
    )
    assert (
        bounded_diagnostic("Authorization: Basic <redacted>, next_field=1")
        == "Authorization: Basic <redacted>, next_field=1"
    )
    assert (
        bounded_diagnostic(f'{{"Authorization": "Basic {_SECRET}", "error": "hook failed"}}')
        == '{"Authorization": <redacted>, "error": "hook failed"}'
    )
    assert (
        bounded_diagnostic(f'{{"Cookie": "session={_SECRET}", "error": "hook failed"}}')
        == '{"Cookie": <redacted>, "error": "hook failed"}'
    )
    assert bounded_diagnostic(f'{{"API_KEY": "{_SECRET}"}}') == '{"API_KEY": <redacted>}'
    assert bounded_diagnostic("auth_provider=okta") == "auth_provider=okta"
    assert bounded_diagnostic(f"Config(api_key='{_SECRET}')") == "Config(api_key=<redacted>)"
    assert bounded_diagnostic(f"kwargs(token={_SECRET}, x=1)") == "kwargs(token=<redacted>, x=1)"
    assert bounded_diagnostic(f"ValueError: token={_SECRET}") == "ValueError: token=<redacted>"
