"""Deterministic Lean4 verification behind the common ``Verifier`` contract.

The default runner adapter binds only a candidate proof term into a trusted
problem template and executes the resulting source in Common's no-network Lean
sandbox.  Tests and deployments may instead inject either a runner or a complete
deterministic checker; no GPU, model backend, or agent Runtime is involved.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import math
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphaapollo.reasoning.verification.base import (
    VerificationContractError,
    VerificationRequest,
    VerificationResult,
    Verifier,
    _validate_result_batch,
)

_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
_FORBIDDEN_PROOF_RE = re.compile(
    r"\b(?:admit|axiom|opaque|sorry|sorryAx|unsafe)\b|"
    r"\bset_option\s+warningAsError\b",
    re.IGNORECASE,
)
_MAX_DIAGNOSTICS = 16_384
_DEFAULT_LEAN_IMAGE = "alphaapollo-lean:v4.24.0"
_DEFAULT_LEAN_TIMEOUT_S = 300.0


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
    """Small, execution-package-independent projection of a Lean invocation."""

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
        object.__setattr__(self, "details", copy.deepcopy(dict(self.details)))


@dataclass(frozen=True, slots=True)
class Lean4CheckResult:
    """Result of an injected deterministic checker.

    ``passed=None`` means the checker could not reach a judgment.  Unlike an
    exception, this is an expected, explicitly reported inconclusive outcome.
    """

    passed: bool | None
    feedback: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.passed is not None and not isinstance(self.passed, bool):
            raise TypeError("passed must be a bool or None")
        if not isinstance(self.feedback, str):
            raise TypeError("feedback must be a string")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")
        object.__setattr__(self, "details", copy.deepcopy(dict(self.details)))


class Lean4SourceBuilder(Protocol):
    def build(self, request: VerificationRequest) -> Lean4Source: ...


class Lean4Runner(Protocol):
    def run(self, source: str) -> object: ...


class Lean4Checker(Protocol):
    def check(self, request: VerificationRequest) -> object: ...


@dataclass(frozen=True, slots=True)
class TemplateLean4SourceBuilder:
    """Bind one candidate proof to one trusted theorem template placeholder."""

    placeholder: str = "{{proof}}"

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise ValueError("Lean4 proof placeholder must be a non-empty string")

    def build(self, request: VerificationRequest) -> Lean4Source:
        template = request.problem
        if template.count(self.placeholder) != 1:
            raise Lean4TemplateError(
                f"Lean4 problem must contain exactly one {self.placeholder!r} proof placeholder"
            )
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
            from alphaapollo.common.execution.sandbox.manager import SandboxManager

            manager = SandboxManager()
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


class Lean4Verifier(Verifier):
    """Ordered deterministic verifier backed by an injected checker or runner."""

    verifier_id = "reasoning.lean4"
    verifier_version = "1"

    def __init__(
        self,
        runner: Lean4Runner | None = None,
        *,
        checker: Lean4Checker | Callable[[VerificationRequest], object] | None = None,
        source_builder: Lean4SourceBuilder | None = None,
        checker_id: str = "reasoning.lean4.kernel",
    ) -> None:
        if (runner is None) == (checker is None):
            raise ValueError("provide exactly one of runner or checker")
        if runner is not None and (not hasattr(runner, "run") or not callable(runner.run)):
            raise TypeError("runner must provide run(source)")
        if checker is not None and not (
            callable(checker) or (hasattr(checker, "check") and callable(checker.check))
        ):
            raise TypeError("checker must be callable or provide check(request)")
        if not isinstance(checker_id, str) or not checker_id.strip():
            raise ValueError("checker_id must be a non-empty string")
        self._runner = runner
        self._checker = checker
        self._source_builder = source_builder or TemplateLean4SourceBuilder()
        self.checker_id = checker_id

    def verify_batch(
        self,
        requests: Sequence[VerificationRequest],
    ) -> list[VerificationResult]:
        requests = _coerce_requests(requests)
        results = [self._verify_one(request) for request in requests]
        return _validate_result_batch(requests, results, verifier=type(self).__name__)

    def _verify_one(self, request: VerificationRequest) -> VerificationResult:
        if self._checker is not None:
            return self._verify_with_checker(request)
        return self._verify_with_runner(request)

    def _verify_with_checker(self, request: VerificationRequest) -> VerificationResult:
        try:
            checker = self._checker
            assert checker is not None
            raw = checker(request) if callable(checker) else checker.check(request)
            check = _coerce_check_result(raw, request=request)
        except VerificationContractError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate one external checker failure
            return _inconclusive(
                request,
                feedback="Lean4 checker failed",
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "checker",
                    "error_type": type(exc).__name__,
                },
            )

        verdict = "inconclusive" if check.passed is None else "pass" if check.passed else "fail"
        return VerificationResult(
            request_id=request.request_id,
            verdict=verdict,
            feedback=_bounded(check.feedback),
            details={
                **dict(check.details),
                "checker_id": self.checker_id,
                "deterministic": True,
                "certified": check.passed is True,
                "false_positive_risk": 0.0 if check.passed is True else 1.0,
            },
        )

    def _verify_with_runner(self, request: VerificationRequest) -> VerificationResult:
        try:
            built = self._source_builder.build(request)
        except Lean4ProofError as exc:
            return VerificationResult(
                request_id=request.request_id,
                verdict="fail",
                feedback=_bounded(exc),
                details={
                    "checker_id": self.checker_id,
                    "deterministic": True,
                    "failure_stage": "proof_validation",
                    "certified": False,
                    "false_positive_risk": 1.0,
                },
            )
        except Exception as exc:  # template/builder failures cannot certify either way
            return _inconclusive(
                request,
                feedback="Lean4 source construction failed",
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "source_builder",
                    "error_type": type(exc).__name__,
                },
            )

        try:
            runner = self._runner
            assert runner is not None
            record = _coerce_run_result(runner.run(built.source))
        except Exception as exc:  # noqa: BLE001 - preserve the rest of the ordered batch
            return _inconclusive(
                request,
                feedback="Lean4 execution failed",
                details={
                    "checker_id": self.checker_id,
                    "failure_stage": "runner",
                    "error_type": type(exc).__name__,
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
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if passed else "fail",
            feedback=feedback,
            details={
                **dict(record.details),
                "checker_id": self.checker_id,
                "deterministic": True,
                "certified": passed,
                "false_positive_risk": 0.0 if passed else 1.0,
                "exit_code": record.exit_code,
                "source_sha256": _sha256(built.source),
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
    match = _FORBIDDEN_PROOF_RE.search(active_source)
    if match is not None:
        raise Lean4ProofError(f"Lean4 proof uses forbidden construct {match.group(0)!r}")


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


def _coerce_requests(
    requests: Sequence[VerificationRequest],
) -> tuple[VerificationRequest, ...]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of VerificationRequest objects")
    materialized = tuple(requests)
    for index, request in enumerate(materialized):
        if not isinstance(request, VerificationRequest):
            raise TypeError(f"requests[{index}] must be a VerificationRequest")
    return materialized


def _coerce_check_result(
    value: object,
    *,
    request: VerificationRequest,
) -> Lean4CheckResult:
    if isinstance(value, Lean4CheckResult):
        return value
    if isinstance(value, VerificationResult):
        if value.request_id != request.request_id:
            raise VerificationContractError(
                "Lean4 checker returned a VerificationResult for a different request"
            )
        passed = True if value.verdict == "pass" else False if value.verdict == "fail" else None
        return Lean4CheckResult(
            passed=passed,
            feedback=value.feedback,
            details=value.details,
        )
    if isinstance(value, bool):
        return Lean4CheckResult(passed=value)
    if isinstance(value, Mapping):
        if "passed" in value:
            passed = value["passed"]
        elif "verdict" in value:
            verdict = value["verdict"]
            if not isinstance(verdict, str):
                raise TypeError("checker verdict must be a string")
            normalized = verdict.strip().lower()
            if normalized not in {"pass", "fail", "inconclusive"}:
                raise ValueError("checker verdict must be pass, fail, or inconclusive")
            passed = True if normalized == "pass" else False if normalized == "fail" else None
        else:
            raise ValueError("checker mapping must contain passed or verdict")
        details = value.get("details", {})
        if not isinstance(details, Mapping):
            raise TypeError("checker details must be a mapping")
        return Lean4CheckResult(
            passed=passed,
            feedback=value.get("feedback", ""),
            details=details,
        )
    raise TypeError("checker must return Lean4CheckResult, VerificationResult, bool, or mapping")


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


def _inconclusive(
    request: VerificationRequest,
    *,
    feedback: str,
    details: Mapping[str, Any],
) -> VerificationResult:
    return VerificationResult(
        request_id=request.request_id,
        verdict="inconclusive",
        feedback=_bounded(feedback),
        details={
            **dict(details),
            "deterministic": True,
            "certified": False,
            "false_positive_risk": 1.0,
        },
    )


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
    "Lean4CheckResult",
    "Lean4Checker",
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
