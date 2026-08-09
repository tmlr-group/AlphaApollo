"""Lean4-backed deterministic verification with durable proof-check witnesses.

The formal problem statement is trusted input supplied by the dataset adapter.  It
must contain exactly one configurable proof placeholder.  Only the model-produced
proof term is substituted, so a candidate cannot replace the theorem it is meant
to prove.  The completed source is checked in the existing no-network Lean sandbox.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import shlex
from dataclasses import dataclass
from typing import Protocol

from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.profiles import LEAN_DEFAULT
from alphaapollo.reasoning.verifier.adapters import PersistedDeterministicChecker
from alphaapollo.reasoning.verifier.core import DeterministicVerifier
from alphaapollo.reasoning.verifier.witness import RecomputeResult, WitnessStore
from alphaapollo.schema import CandidateSubmission, ToolCallRecord, VerificationReport

_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
_FORBIDDEN_PROOF_RE = re.compile(
    r"\b(?:admit|axiom|opaque|sorry|sorryAx|unsafe)\b|"
    r"\bset_option\s+warningAsError\b",
    re.IGNORECASE,
)
_MAX_DIAGNOSTICS = 16_384


@dataclass(frozen=True, slots=True)
class Lean4Source:
    """Completed, theorem-bound Lean source plus audit hashes."""

    source: str
    template_sha256: str
    proof_sha256: str


class Lean4SourceBuilder(Protocol):
    def build(self, submission: CandidateSubmission) -> Lean4Source: ...


class Lean4Runner(Protocol):
    def run(self, source: str) -> ToolCallRecord: ...


class Lean4SandboxManager(Protocol):
    def acquire(
        self,
        kind: str,
        *,
        network: bool | None = None,
        **kwargs: object,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class TemplateLean4SourceBuilder:
    """Bind a model proof to a trusted theorem template in ``ProblemView``.

    The template is the formal problem statement and must contain exactly one
    ``placeholder``.  Candidate text may be a raw proof term or one Lean/Lean4
    Markdown fence.  Explanatory text outside a single fence is ignored.
    """

    placeholder: str = "{{proof}}"

    def __post_init__(self) -> None:
        if not self.placeholder:
            raise ValueError("Lean4 proof placeholder must be non-empty")

    def build(self, submission: CandidateSubmission) -> Lean4Source:
        template = submission.problem_view.statement
        if template.count(self.placeholder) != 1:
            raise ValueError(
                "Lean4 problem statement must contain exactly one "
                f"{self.placeholder!r} proof placeholder"
            )
        proof = extract_lean4_proof(submission.answer_text)
        assert_safe_lean4_proof(proof)
        completed = template.replace(self.placeholder, proof)
        # ``sorry`` normally emits only a warning.  Promote warnings to errors and
        # reject candidate attempts to override this option before invoking Lean.
        source = _enable_warning_as_error(completed)
        return Lean4Source(
            source=source,
            template_sha256=_sha256(template),
            proof_sha256=_sha256(proof),
        )


class SandboxLean4Runner:
    """Compile Lean source in the repository's isolated, no-network sandbox."""

    def __init__(
        self,
        *,
        image: str = LEAN_DEFAULT.image or "alphaapollo-lean:v4.24.0",
        command: tuple[str, ...] = ("lake", "env", "lean"),
        workdir: str = "/workspace",
        timeout_s: float = float(LEAN_DEFAULT.timeout_seconds),
        sandbox_manager: Lean4SandboxManager | None = None,
    ) -> None:
        if not image.strip():
            raise ValueError("Lean4 image must be non-empty")
        if not command or any(not isinstance(item, str) or not item.strip() for item in command):
            raise ValueError("Lean4 command must contain non-empty strings")
        if not workdir.strip():
            raise ValueError("Lean4 workdir must be non-empty")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("Lean4 timeout_s must be a finite positive number")
        self.image = image
        self.command = tuple(command)
        self.workdir = workdir
        self.timeout_s = float(timeout_s)
        self._sandbox_manager = sandbox_manager or SandboxManager()

    def run(self, source: str) -> ToolCallRecord:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Lean4 source must be non-empty")
        backend = self._sandbox_manager.acquire(
            "lean",
            network=False,
            image=self.image,
            workdir=self.workdir,
        )
        if not hasattr(backend, "exec") or not hasattr(backend, "release"):
            raise TypeError("Lean4 sandbox backend must provide exec() and release()")
        cleanup_error: Exception | None = None
        try:
            record = backend.exec(build_lean4_command(source, self.command, self.timeout_s))
            if not isinstance(record, ToolCallRecord):
                raise TypeError("Lean4 sandbox must return ToolCallRecord")
        finally:
            try:
                backend.release()
            except Exception as exc:  # noqa: BLE001 - preserve the compile result
                cleanup_error = exc
        if cleanup_error is not None:
            stderr = _bounded(
                f"{record.stderr}\nLean4 sandbox cleanup failed"
                if record.stderr
                else "Lean4 sandbox cleanup failed"
            )
            return record.model_copy(update={"exit_code": record.exit_code or -1, "stderr": stderr})
        return record


class Lean4Verifier:
    """Certifying verifier: trusted theorem template + kernel-checked proof."""

    verifier_id = "reasoning.lean4"
    verifier_version = "1"

    def __init__(
        self,
        runner: Lean4Runner,
        *,
        store: WitnessStore,
        source_builder: Lean4SourceBuilder | None = None,
        checker_id: str = "reasoning.lean4.kernel",
        checker_version: str = "1",
    ) -> None:
        self._runner = runner
        self._source_builder = source_builder or TemplateLean4SourceBuilder()
        self.checker = PersistedDeterministicChecker(
            self._recompute,
            store=store,
            checker_id=checker_id,
            checker_version=checker_version,
        )
        self._delegate = DeterministicVerifier(self.checker, verifier_id=self.verifier_id)

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        return self._delegate.verify(submission)

    def _recompute(self, submission: CandidateSubmission) -> RecomputeResult:
        built = self._source_builder.build(submission)
        record = self._runner.run(built.source)
        passed = record.exit_code == 0
        diagnostics = _bounded(record.stderr or record.stdout)
        feedback = (
            "Lean4 accepted the theorem-bound proof"
            if passed
            else diagnostics or f"Lean4 exited with code {record.exit_code}"
        )
        log = [
            "producer=execution_sandbox/lean4_kernel",
            f"source_sha256={_sha256(built.source)}",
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
            recompute_log=tuple(log),
            feedback=feedback,
            trust_level=2,
            false_positive_risk=0.0,
            details={
                "checker": "lean4",
                "producer": {
                    "kind": "execution_sandbox",
                    "kernel": "lean4",
                },
                "exit_code": record.exit_code,
                "source_sha256": _sha256(built.source),
                "template_sha256": built.template_sha256,
                "proof_sha256": built.proof_sha256,
                "sandbox": dict(record.sandbox or {}),
            },
        )


def extract_lean4_proof(text: str) -> str:
    """Return a raw proof term or the only Lean/Lean4 fenced block."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Lean4 candidate proof must be non-empty")
    matches = list(_FENCE_RE.finditer(text))
    if matches:
        if len(matches) != 1:
            raise ValueError("Lean4 candidate must contain at most one code fence")
        language = matches[0].group(1).lower()
        if language not in {"lean", "lean4"}:
            raise ValueError("Lean4 candidate fence must be labelled lean or lean4")
        proof = matches[0].group(2).strip()
    else:
        if "```" in text:
            raise ValueError("Lean4 candidate contains a malformed code fence")
        proof = text.strip()
    if not proof:
        raise ValueError("Lean4 candidate proof must be non-empty")
    return proof


def assert_safe_lean4_proof(proof: str) -> None:
    """Reject proof escapes that can make Lean accept an unproved theorem."""

    active_source = _strip_lean_comments_and_strings(proof)
    match = _FORBIDDEN_PROOF_RE.search(active_source)
    if match is not None:
        raise ValueError(f"Lean4 proof uses forbidden construct {match.group(0)!r}")


def build_lean4_command(
    source: str,
    command: tuple[str, ...] = ("lake", "env", "lean"),
    timeout_s: float = float(LEAN_DEFAULT.timeout_seconds),
) -> str:
    """Build a shell-safe in-container command from base64-encoded source."""

    digest = _sha256(source)
    filename = f"AlphaApollo_{digest[:16]}.lean"
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    write_source = f"printf %s {shlex.quote(encoded)} | base64 -d > {shlex.quote(filename)}"
    compile_source = shlex.join((*command, filename))
    timeout = max(1, math.ceil(timeout_s))
    return f"set -eu; {write_source}; timeout --signal=KILL {timeout}s {compile_source}"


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
    """Insert strict options after leading imports, which Lean requires to come first.

    Redundant theorem hypotheses are common in formal benchmarks and do not weaken
    kernel checking, so disable only that style linter before promoting every other
    warning (notably ``declaration uses 'sorry'``) to an error.
    """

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
    "Lean4Runner",
    "Lean4SandboxManager",
    "Lean4Source",
    "Lean4SourceBuilder",
    "Lean4Verifier",
    "SandboxLean4Runner",
    "TemplateLean4SourceBuilder",
    "assert_safe_lean4_proof",
    "build_lean4_command",
    "extract_lean4_proof",
]
