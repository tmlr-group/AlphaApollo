"""Durable, replayable evidence for deterministic verifier recomputation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from alphaapollo.schema import ArtifactRef, CandidateSubmission, ProvenanceRef

WITNESS_MEDIA_TYPE = "application/vnd.alphaapollo.verifier-witness+json"
WITNESS_KIND = "deterministic_recompute"
WITNESS_SCHEMA_VERSION = "1"
_CREATED_BY_PREFIX = "reasoning.verifier.deterministic:"


class WitnessStore(Protocol):
    """The subset of ``TrajectoryStore`` required by witness persistence."""

    def put_blob(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> ArtifactRef: ...

    def get_blob(self, ref: ArtifactRef) -> bytes: ...


@dataclass(frozen=True)
class RecomputeResult:
    """A checker result before it is bound to a persisted witness.

    ``recompute_log`` must describe the independently repeated calculation or
    proof check.  Conservative defaults keep an accidental bare result from
    certifying.
    """

    passed: bool
    recompute_log: tuple[str, ...] = ()
    feedback: str = ""
    trust_level: int = 0
    false_positive_risk: float = 1.0
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise TypeError("passed must be a bool")
        if not isinstance(self.feedback, str):
            raise TypeError("feedback must be a string")
        if not isinstance(self.trust_level, int) or isinstance(self.trust_level, bool):
            raise TypeError("trust_level must be an int")
        if not 0 <= self.trust_level <= 4:
            raise ValueError("trust_level must be in [0, 4]")
        if isinstance(self.false_positive_risk, bool) or not isinstance(
            self.false_positive_risk, (int, float)
        ):
            raise TypeError("false_positive_risk must be numeric")
        if not 0.0 <= self.false_positive_risk <= 1.0:
            raise ValueError("false_positive_risk must be in [0, 1]")
        if any(not isinstance(line, str) or not line.strip() for line in self.recompute_log):
            raise ValueError("recompute_log entries must be non-empty strings")
        _canonical_json(dict(self.details))


class WitnessRecorder:
    """Persist deterministic recompute logs in the loop's shared artifact store."""

    def __init__(
        self,
        store: WitnessStore,
        *,
        checker_id: str,
        checker_version: str = "1",
    ) -> None:
        if not checker_id.strip() or not checker_version.strip():
            raise ValueError("checker_id and checker_version must be non-empty")
        self._store = store
        self.checker_id = checker_id
        self.checker_version = checker_version

    @property
    def created_by(self) -> str:
        return f"{_CREATED_BY_PREFIX}{self.checker_id}"

    def record(
        self,
        submission: CandidateSubmission,
        result: RecomputeResult,
    ) -> ArtifactRef:
        if (
            result.trust_level >= 2
            and result.false_positive_risk == 0.0
            and not result.recompute_log
        ):
            raise ValueError("a certifying deterministic result requires a recompute log")

        document = {
            "schema_version": WITNESS_SCHEMA_VERSION,
            "kind": WITNESS_KIND,
            "producer_kind": "deterministic_checker",
            "checker": {
                "id": self.checker_id,
                "version": self.checker_version,
            },
            "candidate": {
                "candidate_id": submission.candidate_id,
                "submission_sha256": submission_fingerprint(submission),
            },
            "result": {
                "passed": result.passed,
                "trust_level": result.trust_level,
                "false_positive_risk": result.false_positive_risk,
                "feedback": result.feedback,
            },
            "recompute_log": list(result.recompute_log),
            "details": dict(result.details),
        }
        return self._store.put_blob(
            _canonical_json(document),
            type_=WITNESS_MEDIA_TYPE,
            created_by=self.created_by,
            provenance=ProvenanceRef(id=self.checker_id, version=self.checker_version),
        )

    def read(
        self,
        ref: ArtifactRef,
        *,
        submission: CandidateSubmission | None = None,
    ) -> dict[str, object]:
        """Resolve and validate a witness produced by this recorder."""

        if ref.type != WITNESS_MEDIA_TYPE:
            raise ValueError("artifact is not a deterministic verifier witness")
        if ref.created_by != self.created_by:
            raise ValueError("witness producer does not match this deterministic checker")
        if ref.provenance != ProvenanceRef(id=self.checker_id, version=self.checker_version):
            raise ValueError("witness provenance does not match this deterministic checker")
        content = self._store.get_blob(ref)
        digest = hashlib.sha256(content).hexdigest()
        if ref.id != digest or ref.hash != digest:
            raise ValueError("witness content does not match its sha256 reference")
        try:
            document = json.loads(content)
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("witness is not valid UTF-8 JSON") from exc
        if not isinstance(document, dict):
            raise ValueError("witness document must be a JSON object")
        if content != _canonical_json(document):
            raise ValueError("witness document is not canonical JSON")
        if (
            document.get("schema_version") != WITNESS_SCHEMA_VERSION
            or document.get("kind") != WITNESS_KIND
            or document.get("producer_kind") != "deterministic_checker"
            or document.get("checker") != {"id": self.checker_id, "version": self.checker_version}
        ):
            raise ValueError("witness document metadata does not match the recorder")
        if submission is not None:
            expected = {
                "candidate_id": submission.candidate_id,
                "submission_sha256": submission_fingerprint(submission),
            }
            if document.get("candidate") != expected:
                raise ValueError("witness is not bound to this candidate submission")
        return document


def submission_fingerprint(submission: CandidateSubmission) -> str:
    """Hash the complete candidate snapshot using canonical JSON."""

    payload = submission.model_dump(mode="json")
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _canonical_json(value: object) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("witness content must be canonical JSON") from exc
    return encoded.encode("utf-8")


__all__ = [
    "RecomputeResult",
    "WITNESS_KIND",
    "WITNESS_MEDIA_TYPE",
    "WITNESS_SCHEMA_VERSION",
    "WitnessRecorder",
    "WitnessStore",
    "submission_fingerprint",
]
