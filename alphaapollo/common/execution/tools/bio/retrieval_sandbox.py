"""Composition helpers routing Bio retrieval through the canonical sandbox."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.sandbox.base import BIO_TOOL_SANDBOX_PROFILE
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio.retrieval import BioRetrieveResult
from alphaapollo.common.execution.tools.bio.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)

RETRIEVAL_TOOL_ID = "bio_retrieve"
SNAPSHOT_MEDIA_TYPE = "application/vnd.alphaapollo.bio.evidence-snapshot+jsonl"
# Retrieval ships in its own slim image, not the STATE-derived one.
_RETRIEVAL_INTERPRETER = "/usr/local/bin/python"
_ENTRYPOINT = "/opt/alphaapollo-bio/container_entrypoint.py"
_MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class BioRetrievalSandbox:
    """One fixed retrieval operation over one content-addressed snapshot.

    The provider, snapshot, and query are bound here because a model that could name
    them could also reach a corpus the task never granted.
    """

    sandbox: BioToolSandbox
    snapshot_artifact: ArtifactRef
    provider: str
    snapshot_revision: str
    query_digest: str

    def __post_init__(self) -> None:
        if self.sandbox.tool_id != RETRIEVAL_TOOL_ID:
            raise ValueError("retrieval sandbox has the wrong tool binding")
        if self.snapshot_artifact.type != SNAPSHOT_MEDIA_TYPE:
            raise ValueError("evidence snapshot has the wrong media type")
        for name, value in (
            ("provider", self.provider),
            ("snapshot_revision", self.snapshot_revision),
            ("query_digest", self.query_digest),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"retrieval {name} binding must be a non-empty string")

    def execute(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        model_arguments: Mapping[str, Any],
    ) -> ToolResponse:
        arguments: dict[str, Any] = dict(model_arguments)
        arguments.update(
            provider=self.provider,
            snapshot_revision=self.snapshot_revision,
            # The staged digest is the snapshot's identity, so evidence names the exact
            # corpus it was drawn from rather than a mutable revision label.
            snapshot_digest=self.snapshot_artifact.hash,
            query_digest=self.query_digest,
        )
        internal_request = ToolRequest(
            call_id=request.call_id,
            tool_id=RETRIEVAL_TOOL_ID,
            source=request.source,
            arguments=arguments,
        )
        return self.sandbox.execute(
            request=internal_request,
            context=context,
            input_artifacts={"evidence_snapshot": self.snapshot_artifact},
        )


def create_retrieval_sandbox(
    *,
    image: str,
    artifact_store: ArtifactStore,
    snapshot_payload: bytes,
    provider: str,
    snapshot_revision: str,
    query_digest: str,
    expected_digest: str,
    expected_record_count: int | None = None,
    manager: SandboxManager | None = None,
    captured: bool = False,
) -> BioRetrievalSandbox:
    """Stage one prepared snapshot and bind the fixed retrieval operation to it.

    `expected_digest` is what the preparation step recorded. Without it a snapshot that
    was truncated at a line boundary would still parse, and the missing records would
    reach the model as `no_match` rather than as the failure they are.
    """

    if not isinstance(snapshot_payload, bytes) or not snapshot_payload:
        raise ValueError("snapshot_payload must be non-empty bytes")
    digest = f"sha256:{hashlib.sha256(snapshot_payload).hexdigest()}"
    if not isinstance(expected_digest, str) or not expected_digest.strip():
        raise ValueError("expected_digest must be a non-empty string")
    if digest != expected_digest:
        raise ValueError("evidence snapshot does not match the digest preparation recorded")
    if expected_record_count is not None:
        found = sum(1 for line in snapshot_payload.splitlines() if line.strip())
        if found != expected_record_count:
            raise ValueError("evidence snapshot does not hold the recorded number of records")

    snapshot_artifact = artifact_store.ref(
        artifact_store.put(
            snapshot_payload,
            type_=SNAPSHOT_MEDIA_TYPE,
            created_by="apollo-bio:retrieval-composition",
        )
    )
    binding = BioSandboxToolBinding(
        tool_id=RETRIEVAL_TOOL_ID,
        image=image,
        entrypoint=(_RETRIEVAL_INTERPRETER, _ENTRYPOINT, "{request}", "{result}"),
        inputs={
            "evidence_snapshot": StagedInput(
                "evidence_snapshot",
                "inputs/evidence-snapshot.jsonl",
                SNAPSHOT_MEDIA_TYPE,
                _MAX_SNAPSHOT_BYTES,
            )
        },
        outputs={},
        profile=BIO_TOOL_SANDBOX_PROFILE,
        result_model=BioRetrieveResult,
        captured=captured,
    )
    return BioRetrievalSandbox(
        sandbox=BioToolSandbox(binding, artifact_store=artifact_store, manager=manager),
        snapshot_artifact=snapshot_artifact,
        provider=provider,
        snapshot_revision=snapshot_revision,
        query_digest=query_digest,
    )


__all__ = [
    "RETRIEVAL_TOOL_ID",
    "SNAPSHOT_MEDIA_TYPE",
    "BioRetrievalSandbox",
    "create_retrieval_sandbox",
]
