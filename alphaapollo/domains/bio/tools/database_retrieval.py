"""Configured database availability checks and task-bound, cited Agent retrieval."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from alphaapollo.domains.bio.tools.database_sources import ENDPOINTS, RATE_CEILINGS, query_database
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalHttpClient, RetrievalUnavailable
from alphaapollo.tool_execution.tools.registry import normalize_integer_argument

DatabaseName = Literal[
    "pubmed", "opentargets", "string", "uniprot", "reactome", "go", "hpa", "kegg"
]
_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class DatabaseSourceConfig(BaseModel):
    model_config = _STRICT
    enabled: bool = True
    requests_per_second: float = Field(default=1.0, gt=0)
    api_key_env: str | None = None
    usage: Literal["academic", "licensed"] | None = None
    license_accepted: bool = False
    license_reference: str | None = Field(default=None, min_length=1)


class DatabaseRetrievalConfig(BaseModel):
    model_config = _STRICT
    cache_dir: str = Field(min_length=1)
    mode: Literal["live", "replay"] = "live"
    species: int = Field(default=9606, gt=0)
    probe_candidate: str = Field(default="TP53", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    timeout_s: float = Field(default=10.0, gt=0, le=60)
    max_attempts: int = Field(default=3, ge=1, le=5)
    cache_ttl_s: float = Field(default=86400.0, gt=0)
    max_retry_delay_s: float = Field(default=30.0, gt=0, le=60)
    sources: dict[DatabaseName, DatabaseSourceConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sources(self):
        for name, settings in self.sources.items():
            ceiling = 10 if name == "pubmed" and settings.api_key_env else RATE_CEILINGS[name]
            if settings.requests_per_second > ceiling:
                raise ValueError(f"{name} requests_per_second exceeds {ceiling}")
            if settings.api_key_env is not None and (
                name != "pubmed" or not settings.api_key_env.isidentifier()
            ):
                raise ValueError("api_key_env must name a PubMed environment variable")
            if name != "kegg" and (
                settings.usage is not None
                or settings.license_accepted
                or settings.license_reference is not None
            ):
                raise ValueError("usage and license fields are only supported for kegg")
        return self

    def source_unavailable_reason(self, name: str) -> str | None:
        source = self.sources[name]
        if not source.enabled:
            return "disabled_by_config"
        if name == "kegg" and (
            not source.license_accepted
            or source.usage is None
            or (source.usage == "licensed" and not (source.license_reference or "").strip())
        ):
            return "license_denied"
        if source.api_key_env and not os.environ.get(source.api_key_env):
            return "missing_credential"
        return None

    def client(self) -> RetrievalHttpClient:
        return RetrievalHttpClient(
            Path(self.cache_dir),
            timeout_s=self.timeout_s,
            max_attempts=self.max_attempts,
            cache_ttl_s=self.cache_ttl_s,
            max_retry_delay_s=self.max_retry_delay_s,
            mode=self.mode,
        )


class DatabaseRetrieveInput(BaseModel):
    model_config = _STRICT
    candidate_ids: list[str] = Field(
        min_length=1,
        max_length=20,
        description=(
            "Task-visible candidate gene IDs whose public evidence you want to investigate; at "
            "most 20 per query."
        ),
    )
    sources: list[DatabaseName] = Field(
        default_factory=list,
        description=(
            "Database names activated for this run. Omit or use [] for all active sources; "
            "inactive sources are rejected."
        ),
    )
    max_records_per_candidate: Annotated[int, BeforeValidator(normalize_integer_argument)] = Field(
        default=5,
        ge=1,
        le=20,
        description=(
            "Maximum evidence records per candidate per source, not across the whole query. "
            "Omission uses 5; frozen replay experiments can require exactly their prepared record"
            " limit."
        ),
    )


def preflight_databases(config: DatabaseRetrievalConfig, report_path: Path) -> dict:
    """Probe real query/parsing paths before STATE or the external model is started."""
    client = config.client()
    statuses = {}
    for name, source in config.sources.items():
        status = {"endpoint": ENDPOINTS[name], "active": False}
        reason = config.source_unavailable_reason(name)
        if name == "kegg":
            status["license"] = source.model_dump(
                include={"usage", "license_accepted", "license_reference"}
            )
        if reason:
            status["reason"] = reason
        else:
            try:
                rows, receipts = query_database(
                    client,
                    name,
                    config.probe_candidate,
                    species=config.species,
                    limit=1,
                    rate=source.requests_per_second,
                    api_key_env=source.api_key_env,
                    refresh=config.mode == "live",
                )
                if not rows:
                    raise RetrievalUnavailable("probe_returned_no_match")
                status.update(active=True, requests=receipts)
            except RetrievalUnavailable as error:
                status["reason"] = str(error)
                if error.details:
                    status["error_details"] = error.details
        statuses[name] = status
    report = {
        "schema_version": 1,
        "checked_at": time.time(),
        "mode": config.mode,
        "sources": statuses,
        "active_sources": [name for name, status in statuses.items() if status["active"]],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


class DatabaseRetriever:
    def __init__(self, config: DatabaseRetrievalConfig, active_sources: list[str]) -> None:
        if (
            not active_sources
            or len(active_sources) != len(set(active_sources))
            or any(
                name not in config.sources or config.source_unavailable_reason(name) is not None
                for name in active_sources
            )
        ):
            raise ValueError("active databases must be unique configured enabled sources")
        self.config = config
        self.active_sources = tuple(active_sources)
        self.client = config.client()

    def retrieve(self, request: DatabaseRetrieveInput) -> dict:
        if len(request.candidate_ids) != len(set(request.candidate_ids)) or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", gene)
            for gene in request.candidate_ids
        ):
            raise ValueError("candidate_ids must be unique gene identifiers")
        sources = request.sources or self.active_sources
        if len(sources) != len(set(sources)) or not set(sources).issubset(self.active_sources):
            raise ValueError("requested database is not active in this run")
        results = []
        for source in sources:
            settings = self.config.sources[source]
            for candidate in request.candidate_ids:
                result = {"source": source, "candidate_id": candidate}
                try:
                    reason = self.config.source_unavailable_reason(source)
                    if reason:
                        raise RetrievalUnavailable(reason)
                    rows, receipts = query_database(
                        self.client,
                        source,
                        candidate,
                        species=self.config.species,
                        limit=request.max_records_per_candidate,
                        rate=settings.requests_per_second,
                        api_key_env=settings.api_key_env,
                    )
                    result.update(
                        status="matched" if rows else "no_match", records=rows, requests=receipts
                    )
                except RetrievalUnavailable as error:
                    result.update(status="unavailable", error=str(error), records=[])
                    if error.details:
                        result["error_details"] = error.details
                results.append(result)
        if not results or all(row["status"] == "unavailable" for row in results):
            raise RetrievalUnavailable(
                "all_requested_databases_unavailable", details={"results": results}
            )
        return {
            "active_sources": list(self.active_sources),
            "mode": self.config.mode,
            "results": results,
        }
