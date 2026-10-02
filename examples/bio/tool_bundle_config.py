"""Strict grants for the opt-in #507 engineering smoke, not scored experiments.

This resolver is the only owner of the smoke's effective tools. Runtime composition
must pass its tuple unchanged to the AgentTask, Environment bridge, and executor.
File acquisition and model execution are not configuration side effects.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .tool_config import ANALYSIS_TOOLS

FIRST_RELEASE_TOOL_IDS = (
    "response_matrix_inspect",
    "feature_lookup",
    "anndata_qc",
    "differential_expression",
    "pathway_enrich",
    "bio_retrieve",
)
_DIGEST = r"^sha256:[a-f0-9]{64}$"
_IMAGE = r"^.+@sha256:[a-f0-9]{64}$"


class _StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class CapturedArtifactConfig(_StrictConfig):
    """Trusted local bytes; only their content identity enters public provenance."""

    path: str = Field(min_length=1)
    digest: str = Field(pattern=_DIGEST)


class FoundationBundleConfig(_StrictConfig):
    image: str = Field(pattern=_IMAGE)
    response_manifest: CapturedArtifactConfig
    response_matrix: CapturedArtifactConfig
    pathway_profile: CapturedArtifactConfig | None = None
    candidate_column: str = Field(min_length=1)
    cell_context_column: str = Field(min_length=1)
    control_label: str = Field(min_length=1)


class RetrievalBundleConfig(_StrictConfig):
    image: str = Field(pattern=_IMAGE)
    snapshot: CapturedArtifactConfig
    provider: str = Field(min_length=1)
    snapshot_revision: str = Field(min_length=1)
    query_digest: str = Field(pattern=_DIGEST)
    record_count: int = Field(gt=0)


class ToolBundleConfig(_StrictConfig):
    schema_version: Literal[1] = 1
    input_origin: Literal["captured", "constructed"] = "captured"
    task_id: str = Field(min_length=1)
    candidate_ids: tuple[str, ...] = Field(min_length=1)
    requested_tool_ids: tuple[str, ...] = Field(min_length=1)
    foundation: FoundationBundleConfig | None = None
    retrieval: RetrievalBundleConfig | None = None
    max_tool_calls: int = Field(default=12, gt=0, le=100)
    max_steps: int = Field(default=16, gt=0, le=100)
    tool_timeout_s: float = Field(default=120.0, gt=0, le=600)
    max_observation_stream_bytes: int = Field(default=2 * 1024 * 1024, gt=0, le=2 * 1024 * 1024)

    @model_validator(mode="after")
    def validate_grants(self):
        for name, values in (
            ("candidate_ids", self.candidate_ids),
            ("requested_tool_ids", self.requested_tool_ids),
        ):
            if any(not value.strip() for value in values) or len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique nonblank IDs")
        tools = set(self.requested_tool_ids)
        if not tools.issubset(FIRST_RELEASE_TOOL_IDS):
            raise ValueError("tool bundle only supports the six phase-A tools")
        if bool(tools & ANALYSIS_TOOLS) != (self.foundation is not None):
            raise ValueError("foundation binding must match the requested foundation tools")
        if ("bio_retrieve" in tools) != (self.retrieval is not None):
            raise ValueError("retrieval binding must match the bio_retrieve grant")
        if "pathway_enrich" in tools:
            if "differential_expression" not in tools:
                raise ValueError("pathway_enrich requires differential_expression in this run")
            if self.foundation is None or self.foundation.pathway_profile is None:
                raise ValueError("pathway_enrich requires a bound pathway profile")
        if tools & (ANALYSIS_TOOLS - {"response_matrix_inspect"}):
            if self.foundation is None or self.foundation.pathway_profile is None:
                raise ValueError("the existing analysis suite requires a bound pathway profile")
        return self


class ResolvedToolBundle(_StrictConfig):
    """Immutable config consumed by the smoke; no second grant override is accepted."""

    config: ToolBundleConfig
    effective_tool_ids: tuple[str, ...]

    @model_validator(mode="after")
    def enforce_resolved_grants(self):
        expected = tuple(
            tool for tool in FIRST_RELEASE_TOOL_IDS if tool in self.config.requested_tool_ids
        )
        if self.effective_tool_ids != expected:
            raise ValueError("effective tools must match the canonical resolution")
        return self

    def public_projection(self) -> dict:
        public = self.config.model_dump(mode="json")
        public.pop("requested_tool_ids")
        public["effective_tool_ids"] = list(self.effective_tool_ids)
        for group, fields in (
            ("foundation", ("response_manifest", "response_matrix", "pathway_profile")),
            ("retrieval", ("snapshot",)),
        ):
            if public[group] is not None:
                for field in fields:
                    if public[group][field] is not None:
                        public[group][field].pop("path")
        return public

    @property
    def config_digest(self) -> str:
        content = json.dumps(self.public_projection(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(content.encode()).hexdigest()


def resolve_tool_bundle(config: ToolBundleConfig) -> ResolvedToolBundle:
    return ResolvedToolBundle(
        config=config,
        effective_tool_ids=tuple(
            tool for tool in FIRST_RELEASE_TOOL_IDS if tool in config.requested_tool_ids
        ),
    )


def load_tool_bundle(path: Path) -> ResolvedToolBundle:
    """Parse YAML as JSON data so arrays work while unknown keys/types still fail."""

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = ToolBundleConfig.model_validate_json(json.dumps(raw, allow_nan=False))
    return resolve_tool_bundle(config)
