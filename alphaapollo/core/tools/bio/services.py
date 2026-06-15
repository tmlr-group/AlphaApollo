"""Public fixture-first biology evidence service functions."""
from __future__ import annotations

from pathlib import Path

from .chembl import normalize_chembl_fixture
from .fixtures import load_bio_fixture, resolve_bio_fixture
from .models import BiologyEvidenceResult
from .ncbi import normalize_geo_fixture, normalize_pmc_idconv_fixture, normalize_pubmed_fixture
from .opentargets import normalize_opentargets_fixture
from .uniprot import normalize_uniprot_fixture

__all__ = [
    "lookup_expression_dataset",
    "lookup_drug_evidence",
    "lookup_protein",
    "lookup_target_disease_evidence",
    "search_literature",
]


def _fixture_name(fixture: str | Path) -> str:
    return resolve_bio_fixture(fixture).name


def search_literature(
    query: str,
    *,
    source: str = "pubmed",
    provider: str = "fixture",
    fixture: str | Path | None = None,
    limit: int = 5,
) -> BiologyEvidenceResult:
    """Search literature evidence through deterministic offline fixtures by default."""

    if provider != "fixture":
        return BiologyEvidenceResult(
            query=query,
            provider=provider,
            status="skipped",
            warnings=("live_provider_disabled",),
            errors=(),
        )

    source_key = source.lower()
    fixture_ref = fixture or "pubmed_egfr_resistance.json"
    payload = load_bio_fixture(fixture_ref)
    fixture_name = _fixture_name(fixture_ref)
    if source_key == "pubmed":
        return normalize_pubmed_fixture(payload, query=query, fixture_ref=fixture_name, limit=limit)
    if source_key == "pmc":
        return normalize_pmc_idconv_fixture(payload, query=query, fixture_ref=fixture_name, limit=limit)
    return BiologyEvidenceResult(
        query=query,
        provider=provider,
        status="error",
        warnings=("unsupported_literature_source",),
        errors=(f"unsupported literature source: {source}",),
    )


def lookup_protein(
    identifier: str,
    *,
    source: str = "uniprot",
    provider: str = "fixture",
    fixture: str | Path | None = None,
) -> BiologyEvidenceResult:
    """Lookup protein annotation evidence through deterministic UniProt fixtures."""

    if source.lower() != "uniprot":
        return BiologyEvidenceResult(
            query=identifier,
            provider=provider,
            status="error",
            warnings=("unsupported_protein_source",),
            errors=(f"unsupported protein source: {source}",),
        )
    if provider != "fixture":
        return BiologyEvidenceResult(
            query=identifier,
            provider=provider,
            status="skipped",
            warnings=("live_provider_disabled",),
            errors=(),
        )

    fixture_ref = fixture or "uniprot_tp53.json"
    payload = load_bio_fixture(fixture_ref)
    return normalize_uniprot_fixture(payload, query=identifier, fixture_ref=_fixture_name(fixture_ref))


def lookup_target_disease_evidence(
    target: str,
    disease: str | None = None,
    *,
    source: str = "open_targets",
    provider: str = "fixture",
    fixture: str | Path | None = None,
) -> BiologyEvidenceResult:
    """Lookup target/disease association evidence through Open Targets fixtures."""

    if source.lower() != "open_targets":
        return BiologyEvidenceResult(
            query=target if disease is None else f"{target}|{disease}",
            provider=provider,
            status="error",
            warnings=("unsupported_target_source",),
            errors=(f"unsupported target source: {source}",),
        )
    if provider != "fixture":
        return BiologyEvidenceResult(
            query=target if disease is None else f"{target}|{disease}",
            provider=provider,
            status="skipped",
            warnings=("live_provider_disabled",),
            errors=(),
        )

    fixture_ref = fixture or "opentargets_egfr_lung_cancer.json"
    payload = load_bio_fixture(fixture_ref)
    return normalize_opentargets_fixture(
        payload,
        target=target,
        disease=disease,
        fixture_ref=_fixture_name(fixture_ref),
    )


def lookup_drug_evidence(
    name_or_id: str,
    target: str | None = None,
    *,
    source: str = "chembl",
    provider: str = "fixture",
    fixture: str | Path | None = None,
) -> BiologyEvidenceResult:
    """Lookup drug, mechanism, target, and activity evidence through ChEMBL fixtures."""

    query = name_or_id if target is None else f"{name_or_id}|{target}"
    if source.lower() != "chembl":
        return BiologyEvidenceResult(
            query=query,
            provider=provider,
            status="error",
            warnings=("unsupported_drug_source",),
            errors=(f"unsupported drug source: {source}",),
        )
    if provider != "fixture":
        return BiologyEvidenceResult(
            query=query,
            provider=provider,
            status="skipped",
            warnings=("live_provider_disabled",),
            errors=(),
        )

    fixture_ref = fixture or "chembl_gefitinib.json"
    payload = load_bio_fixture(fixture_ref)
    return normalize_chembl_fixture(
        payload,
        query=name_or_id,
        target=target,
        fixture_ref=_fixture_name(fixture_ref),
    )


def lookup_expression_dataset(
    query_or_accession: str,
    *,
    source: str = "geo",
    provider: str = "fixture",
    fixture: str | Path | None = None,
    limit: int = 5,
) -> BiologyEvidenceResult:
    """Lookup expression dataset metadata through deterministic GEO fixtures."""

    if source.lower() != "geo":
        return BiologyEvidenceResult(
            query=query_or_accession,
            provider=provider,
            status="error",
            warnings=("unsupported_expression_source",),
            errors=(f"unsupported expression source: {source}",),
        )
    if provider != "fixture":
        return BiologyEvidenceResult(
            query=query_or_accession,
            provider=provider,
            status="skipped",
            warnings=("live_provider_disabled",),
            errors=(),
        )

    fixture_ref = fixture or "geo_gse_fixture.json"
    payload = load_bio_fixture(fixture_ref)
    return normalize_geo_fixture(
        payload,
        query=query_or_accession,
        fixture_ref=_fixture_name(fixture_ref),
        limit=limit,
    )
