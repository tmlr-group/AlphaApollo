"""Deterministic Lean4 verification behind the common ``Verifier`` contract.

The default runner adapter binds only a candidate proof term into a trusted
problem template and executes the resulting source in Common's no-network Lean
sandbox.  Tests and deployments may instead inject either a runner or a complete
runner; no GPU, model backend, or agent Runtime is involved.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.reasoning._immutable import _freeze_json_mapping
from alphaapollo.reasoning.verification.base import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.reasoning.verification.deterministic import (
    DeterministicVerificationError,
    DeterministicVerifier,
    PersistedDeterministicChecker,
)
from alphaapollo.reasoning.verification.witness import RecomputeResult

_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
_FORBIDDEN_PROOF_RE = re.compile(
    r"\b(?:admit|axiom|native_decide|ofReduceBool|ofReduceNat|opaque|sorry|sorryAx|unsafe)\b|"
    r"\bset_option\s+warningAsError\b",
    re.IGNORECASE,
)
_LEAN_DECLARATION_RE = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\r\n]*\][ \t]*)*"
    r"(?:(?:private|protected|noncomputable|public)\s+)*"
    r"(?P<kind>theorem|lemma|example|def|abbrev|opaque|axiom|instance|"
    r"structure|class|inductive|coinductive|syntax|macro|elab)\b"
)
_LEAN_PROOF_DECLARATIONS = frozenset({"theorem", "lemma", "example"})
_LEAN_TEMPLATE_META_RE = re.compile(
    r"`|^[ \t]*(?:@\[[^\r\n]*\][ \t]*)*"
    r"(?:(?:private|protected|scoped|local)\s+)*"
    r"(?:syntax|macro(?:_rules)?|elab(?:_rules)?)\b",
    re.MULTILINE,
)
_LEAN_END_COMMAND_RE = re.compile(r"end(?:[ \t]+[A-Za-z_][A-Za-z0-9_'.]*)?")
_MAX_DIAGNOSTICS = 16_384
_DEFAULT_LEAN_IMAGE = "alphaapollo-lean:v4.24.0"
_DEFAULT_LEAN_TIMEOUT_S = 300.0
_RUNNER_SETUP_EXIT_CODES = frozenset({125, 126, 127})


class Lean4InputError(ValueError):
    """Base class for invalid deterministic Lean4 verification input."""


class Lean4TemplateError(Lean4InputError):
    """The trusted problem text is not a valid one-hole Lean4 template."""


class Lean4ProofError(Lean4InputError):
    """The untrusted candidate is not an admissible Lean4 proof term."""


@dataclass(frozen=True, slots=True)
class Lean4Source:
    """Completed, theorem-bound Lean source plus audit hashes."""

    source: str
    template_sha256: str
    proof_sha256: str


@dataclass(frozen=True, slots=True)
class Lean4RunResult:
    """Small Lean invocation projection with immutable JSON audit details."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int):
            raise TypeError("exit_code must be an int")
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise TypeError("stdout and stderr must be strings")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")
        object.__setattr__(
            self,
            "details",
            _freeze_json_mapping(self.details, where="details"),
        )


class Lean4SourceBuilder(Protocol):
    def build(self, request: VerificationRequest) -> Lean4Source: ...


class Lean4Runner(Protocol):
    def run(self, source: str) -> Lean4RunResult: ...


@dataclass(frozen=True, slots=True)
class TemplateLean4SourceBuilder:
    """Bind one candidate proof to one trusted theorem template placeholder."""

    placeholder: str = "{{proof}}"

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise ValueError("Lean4 proof placeholder must be a non-empty string")

    def build(self, request: VerificationRequest) -> Lean4Source:
        template = request.problem
        _assert_theorem_proof_placeholder(template, self.placeholder)
        proof = extract_lean4_proof(request.candidate)
        assert_safe_lean4_proof(proof)
        completed = template.replace(self.placeholder, proof)
        source = _enable_warning_as_error(completed)
        return Lean4Source(
            source=source,
            template_sha256=_sha256(template),
            proof_sha256=_sha256(proof),
        )


class SandboxLean4Runner:
    """Run Lean in Common's pinned, isolated, no-network sandbox."""

    def __init__(
        self,
        *,
        image: str = _DEFAULT_LEAN_IMAGE,
        command: tuple[str, ...] = ("lake", "env", "lean"),
        workdir: str = "/workspace",
        timeout_s: float = _DEFAULT_LEAN_TIMEOUT_S,
        sandbox_manager: object | None = None,
    ) -> None:
        if not isinstance(image, str) or not image.strip():
            raise ValueError("Lean4 image must be a non-empty string")
        if not command or any(not isinstance(item, str) or not item.strip() for item in command):
            raise ValueError("Lean4 command must contain non-empty strings")
        if not isinstance(workdir, str) or not workdir.strip():
            raise ValueError("Lean4 workdir must be a non-empty string")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Lean4 timeout_s must be a finite positive number")
        # Common's concrete manager currently imports Unix-only ``resource``.
        # Keep that optional execution dependency out of the portable verification
        # contract and agent-verifier import path.  A real sandbox is created only
        # when a caller explicitly constructs this runner.
        if sandbox_manager is None:
            manager = _default_sandbox_manager()
        else:
            manager = sandbox_manager
        if not hasattr(manager, "acquire") or not callable(manager.acquire):
            raise TypeError("sandbox_manager must provide acquire()")
        self.image = image
        self.command = tuple(command)
        self.workdir = workdir
        self.timeout_s = float(timeout_s)
        self._sandbox_manager = manager

    def run(self, source: str) -> Lean4RunResult:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Lean4 source must be a non-empty string")
        backend = self._sandbox_manager.acquire(
            "lean",
            network=False,
            image=self.image,
            workdir=self.workdir,
        )
        if not hasattr(backend, "release") or not callable(backend.release):
            raise TypeError("Lean4 sandbox backend must provide release()")

        raw_result: object | None = None
        cleanup_error: Exception | None = None
        try:
            if not hasattr(backend, "exec") or not callable(backend.exec):
                raise TypeError("Lean4 sandbox backend must provide exec()")
            raw_result = backend.exec(build_lean4_command(source, self.command, self.timeout_s))
        finally:
            try:
                backend.release()
            except Exception as exc:  # noqa: BLE001 - convert cleanup failure to a result
                cleanup_error = exc
        result = _coerce_run_result(raw_result)
        if cleanup_error is None:
            return result
        diagnostic = _bounded(
            f"{result.stderr}\nLean4 sandbox cleanup failed"
            if result.stderr
            else "Lean4 sandbox cleanup failed"
        )
        return Lean4RunResult(
            exit_code=result.exit_code or -1,
            stdout=result.stdout,
            stderr=diagnostic,
            details={**dict(result.details), "cleanup_error": type(cleanup_error).__name__},
        )


def _default_sandbox_manager() -> object:
    """Construct Common's sandbox manager across the pending #195 rename.

    The repository-owned canonical module is preferred as soon as it exists.  The
    legacy import is retained only while #192 can still be tested against its current
    base; an import failure inside either selected module remains fail-loud.
    """

    canonical_module = (
        Path(__file__).resolve().parents[2] / "common" / "execution" / "backends" / "docker.py"
    )
    if canonical_module.is_file():
        from alphaapollo.common.execution.backends.docker import SandboxManager
    else:
        from alphaapollo.common.execution.sandbox.manager import SandboxManager

    return SandboxManager()


class Lean4Verifier(Verifier):
    """Kernel checker using the common deterministic certification gate.

    Without ``store`` the verifier still returns deterministic pass/fail results,
    but cannot certify.  A durable injected store upgrades successful checks only
    after their candidate-bound witness has been written and read back.
    """

    verifier_id = "reasoning.lean4"
    verifier_version = "1"

    def __init__(
        self,
        runner: Lean4Runner,
        *,
        store: object | None = None,
        source_builder: Lean4SourceBuilder | None = None,
        checker_id: str = "reasoning.lean4.kernel",
        checker_version: str = "1",
    ) -> None:
        if not hasattr(runner, "run") or not callable(runner.run):
            raise TypeError("runner must provide run(source)")
        if not isinstance(checker_id, str) or not checker_id.strip():
            raise ValueError("checker_id must be a non-empty string")
        self._runner = runner
        self._source_builder = source_builder or TemplateLean4SourceBuilder()
        self.checker_id = checker_id
        self.checker: PersistedDeterministicChecker | None = None
        check_fn: object = self._recompute
        if store is not None:
            self.checker = PersistedDeterministicChecker(
                self._recompute,
                store=store,
                checker_id=checker_id,
                checker_version=checker_version,
            )
            check_fn = self.checker
        self._delegate = DeterministicVerifier(check_fn, verifier_id=self.verifier_id)

    def verify_batch(
        self,
        requests: Sequence[VerificationRequest],
    ) -> list[VerificationResult]:
        return self._delegate.verify_batch(requests)

    def _recompute(self, request: VerificationRequest) -> RecomputeResult:
        try:
            built = self._source_builder.build(request)
        except Lean4ProofError as exc:
            return RecomputeResult(
                passed=False,
                feedback=_bounded(exc),
                recompute_log=(
                    "producer=verification_input_policy/lean4_proof_validation",
                    f"candidate_sha256={_sha256(request.candidate)}",
                    "result=rejected",
                ),
                trust_level=2,
                false_positive_risk=0.0,
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "proof_validation",
                },
            )
        except Exception as exc:
            raise DeterministicVerificationError(
                "Lean4 source construction failed",
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "source_builder",
                    "error_type": type(exc).__name__,
                },
            ) from exc

        try:
            record = _coerce_run_result(self._runner.run(built.source))
        except Exception as exc:
            raise DeterministicVerificationError(
                "Lean4 execution failed",
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "runner",
                    "failure_class": _exception_failure_class(exc),
                    "error_type": type(exc).__name__,
                    "template_sha256": built.template_sha256,
                    "proof_sha256": built.proof_sha256,
                    "source_sha256": _sha256(built.source),
                },
            ) from exc

        infrastructure_failure = _infrastructure_failure(record)
        if infrastructure_failure is not None:
            raise DeterministicVerificationError(
                f"Lean4 {infrastructure_failure} prevented verification",
                details={
                    **dict(record.details),
                    "checker_id": self.checker_id,
                    "failure_stage": "runner",
                    "failure_class": infrastructure_failure,
                    "exit_code": record.exit_code,
                    "template_sha256": built.template_sha256,
                    "proof_sha256": built.proof_sha256,
                    "source_sha256": _sha256(built.source),
                },
            )

        passed = record.exit_code == 0
        diagnostic = _bounded(record.stderr or record.stdout)
        feedback = (
            "Lean4 accepted the theorem-bound proof"
            if passed
            else diagnostic or f"Lean4 exited with code {record.exit_code}"
        )
        source_sha256 = _sha256(built.source)
        log = [
            "producer=execution_sandbox/lean4_kernel",
            f"source_sha256={source_sha256}",
            f"template_sha256={built.template_sha256}",
            f"proof_sha256={built.proof_sha256}",
            f"exit_code={record.exit_code}",
        ]
        if record.stdout:
            log.append(f"stdout={_bounded(record.stdout)}")
        if record.stderr:
            log.append(f"stderr={_bounded(record.stderr)}")
        return RecomputeResult(
            passed=passed,
            feedback=feedback,
            recompute_log=tuple(log),
            trust_level=2,
            false_positive_risk=0.0,
            details={
                **dict(record.details),
                "checker_id": self.checker_id,
                "checker": "lean4",
                "producer": {"kind": "execution_sandbox", "kernel": "lean4"},
                "exit_code": record.exit_code,
                "source_sha256": source_sha256,
                "template_sha256": built.template_sha256,
                "proof_sha256": built.proof_sha256,
            },
        )


def extract_lean4_proof(text: str) -> str:
    """Return a raw proof term or the only Lean/Lean4 fenced block."""

    if not isinstance(text, str) or not text.strip():
        raise Lean4ProofError("Lean4 candidate proof must be non-empty")
    matches = list(_FENCE_RE.finditer(text))
    if matches:
        if len(matches) != 1:
            raise Lean4ProofError("Lean4 candidate must contain at most one code fence")
        language = matches[0].group(1).lower()
        if language not in {"lean", "lean4"}:
            raise Lean4ProofError("Lean4 candidate fence must be labelled lean or lean4")
        proof = matches[0].group(2).strip()
    else:
        if "```" in text:
            raise Lean4ProofError("Lean4 candidate contains a malformed code fence")
        proof = text.strip()
    if not proof:
        raise Lean4ProofError("Lean4 candidate proof must be non-empty")
    return proof


def assert_safe_lean4_proof(proof: str) -> None:
    """Reject proof escapes that can make Lean accept an unproved theorem."""

    active_source = _strip_lean_comments_and_strings(proof)
    if not active_source.strip():
        raise Lean4ProofError("Lean4 proof must contain active Lean code")
    match = _FORBIDDEN_PROOF_RE.search(active_source)
    if match is not None:
        raise Lean4ProofError(f"Lean4 proof uses forbidden construct {match.group(0)!r}")


def _assert_theorem_proof_placeholder(template: str, placeholder: str) -> None:
    """Require the hole to be the complete active body of a proof declaration.

    This is deliberately a conservative template contract.  Without a Lean parser,
    accepting a hole in an arbitrary source location could certify an unrelated
    theorem when the hole is inside a comment, a string, or a different declaration.
    Prelude declarations are allowed, but the proof hole must immediately follow the
    final theorem/lemma/example assignment and only whitespace or comments may follow.
    """

    if template.count(placeholder) != 1:
        raise Lean4TemplateError(
            f"Lean4 problem must contain exactly one {placeholder!r} proof placeholder"
        )

    active_template = _strip_lean_comments_and_strings(template)
    if active_template.count(placeholder) != 1:
        raise Lean4TemplateError(
            "Lean4 proof placeholder must occur in active code, not a comment or string"
        )
    if _LEAN_TEMPLATE_META_RE.search(active_template) is not None:
        raise Lean4TemplateError(
            "Lean4 proof templates cannot contain quotations or metaprogramming declarations"
        )

    placeholder_start = active_template.index(placeholder)
    placeholder_end = placeholder_start + len(placeholder)
    prefix = active_template[:placeholder_start]
    suffix = active_template[placeholder_end:]
    assignment = re.search(r":=\s*$", prefix)
    if assignment is None or not _has_only_lean_end_commands(suffix):
        raise Lean4TemplateError(
            "Lean4 proof placeholder must be the complete body of a theorem, lemma, or example; "
            "only closing end commands may follow"
        )

    declarations = list(_LEAN_DECLARATION_RE.finditer(prefix[: assignment.start()]))
    if not declarations or declarations[-1].group("kind") not in _LEAN_PROOF_DECLARATIONS:
        raise Lean4TemplateError(
            "Lean4 proof placeholder must bind a theorem, lemma, or example declaration"
        )

    declaration_start = declarations[-1].start()
    if ":=" in prefix[declaration_start : assignment.start()]:
        raise Lean4TemplateError(
            "Lean4 proof placeholder must immediately bind its proof declaration"
        )


def _has_only_lean_end_commands(suffix: str) -> bool:
    if not suffix.strip():
        return True
    if not suffix.startswith(("\n", "\r")):
        return False
    commands = [line.strip() for line in suffix.splitlines() if line.strip()]
    return bool(commands) and all(_LEAN_END_COMMAND_RE.fullmatch(line) for line in commands)


def build_lean4_command(
    source: str,
    command: tuple[str, ...] = ("lake", "env", "lean"),
    timeout_s: float = _DEFAULT_LEAN_TIMEOUT_S,
) -> str:
    """Build a shell-safe command from base64-encoded untrusted source."""

    digest = _sha256(source)
    filename = f"AlphaApollo_{digest[:16]}.lean"
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    write_source = f"printf %s {shlex.quote(encoded)} | base64 -d > {shlex.quote(filename)}"
    compile_source = shlex.join((*command, filename))
    timeout = max(1, math.ceil(timeout_s))
    return f"set -eu; {write_source}; timeout --signal=KILL {timeout}s {compile_source}"


def _coerce_run_result(value: object) -> Lean4RunResult:
    if isinstance(value, Lean4RunResult):
        return value
    if isinstance(value, bool):
        return Lean4RunResult(exit_code=0 if value else 1)
    if isinstance(value, Mapping):
        if "exit_code" not in value:
            raise ValueError("Lean4 runner mapping must contain exit_code")
        details = value.get("details", value.get("sandbox", {}))
        if not isinstance(details, Mapping):
            details = {"runner_details": str(details)}
        return Lean4RunResult(
            exit_code=value["exit_code"],
            stdout=value.get("stdout", ""),
            stderr=value.get("stderr", ""),
            details=details,
        )
    if value is None or not hasattr(value, "exit_code"):
        raise TypeError("Lean4 runner must return an object with exit_code")
    sandbox = getattr(value, "sandbox", {}) or {}
    details = sandbox if isinstance(sandbox, Mapping) else {"sandbox": str(sandbox)}
    return Lean4RunResult(
        exit_code=value.exit_code,
        stdout=getattr(value, "stdout", "") or "",
        stderr=getattr(value, "stderr", "") or "",
        details=details,
    )


def _infrastructure_failure(record: Lean4RunResult) -> str | None:
    """Classify runner failures that say nothing about candidate correctness."""

    details = dict(record.details)
    status = str(details.get("status", "")).strip().lower()
    error_code = str(details.get("error_code", "")).strip().lower()
    if (
        record.exit_code == 124
        or details.get("timed_out") is True
        or details.get("timeout") is True
        or status in {"timeout", "timed_out"}
        or error_code == "execution_timeout"
    ):
        return "timeout"
    if (
        record.exit_code == 130
        or details.get("cancelled") is True
        or details.get("canceled") is True
        or status in {"cancelled", "canceled"}
        or error_code == "execution_cancelled"
    ):
        return "cancellation"
    if "cleanup_error" in details:
        return "cleanup"
    if record.exit_code < 0 or "transport_error" in details or "backend_error" in details:
        return "transport"
    if record.exit_code in _RUNNER_SETUP_EXIT_CODES or record.exit_code >= 128:
        return "execution"
    return None


def _exception_failure_class(exc: Exception) -> str:
    error_name = type(exc).__name__.lower()
    if isinstance(exc, TimeoutError) or "timeout" in error_name:
        return "timeout"
    if "cancel" in error_name:
        return "cancellation"
    if isinstance(exc, (ConnectionError, OSError)):
        return "transport"
    return "execution"


def _strip_lean_comments_and_strings(source: str) -> str:
    """Blank comments and strings while preserving token boundaries."""

    out: list[str] = []
    index = 0
    block_depth = 0
    in_string = False
    while index < len(source):
        pair = source[index : index + 2]
        char = source[index]
        if block_depth:
            if pair == "/-":
                block_depth += 1
                index += 2
            elif pair == "-/":
                block_depth -= 1
                index += 2
            else:
                out.append("\n" if char == "\n" else " ")
                index += 1
            continue
        if in_string:
            if char == "\\" and index + 1 < len(source):
                out.extend((" ", " "))
                index += 2
            elif char == '"':
                in_string = False
                out.append(" ")
                index += 1
            else:
                out.append("\n" if char == "\n" else " ")
                index += 1
            continue
        if pair == "--":
            end = source.find("\n", index + 2)
            if end == -1:
                out.extend(" " for _ in source[index:])
                break
            out.extend(" " for _ in source[index:end])
            index = end
        elif pair == "/-":
            block_depth = 1
            out.extend((" ", " "))
            index += 2
        elif char == '"':
            in_string = True
            out.append(" ")
            index += 1
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _enable_warning_as_error(source: str) -> str:
    original_lines = source.splitlines(keepends=True)
    active_lines = _strip_lean_comments_and_strings(source).splitlines(keepends=True)
    insert_at = 0
    for index, active_line in enumerate(active_lines):
        stripped = active_line.strip()
        if not stripped or re.match(r"(?:public\s+)?import\b", stripped):
            insert_at = index + 1
            continue
        break
    prefix = "".join(original_lines[:insert_at])
    suffix = "".join(original_lines[insert_at:])
    if prefix and not prefix.endswith(("\n", "\r")):
        prefix += "\n"
    return (
        f"{prefix}set_option linter.unusedVariables false\n"
        f"set_option warningAsError true\n{suffix.rstrip()}\n"
    )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _bounded(value: object) -> str:
    return str(value or "").replace("\x00", " ").strip()[:_MAX_DIAGNOSTICS]


__all__ = [
    "Lean4InputError",
    "Lean4ProofError",
    "Lean4RunResult",
    "Lean4Runner",
    "Lean4Source",
    "Lean4SourceBuilder",
    "Lean4TemplateError",
    "Lean4Verifier",
    "SandboxLean4Runner",
    "TemplateLean4SourceBuilder",
    "assert_safe_lean4_proof",
    "build_lean4_command",
    "extract_lean4_proof",
]
