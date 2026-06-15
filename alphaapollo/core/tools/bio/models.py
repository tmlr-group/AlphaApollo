"""Provider-neutral biology evidence contracts for Phase 5 tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

JsonMapping = Mapping[str, Any]

__all__ = [
    "BiologyEvidenceResult",
    "DrugEvidenceRecord",
    "ExpressionDatasetRecord",
    "LiteratureEvidenceRecord",
    "ProteinEvidenceRecord",
    "TargetDiseaseEvidenceRecord",
]


def _is_pandas_dataframe(value: Any) -> bool:
    return value.__class__.__module__.startswith("pandas") and value.__class__.__name__ == "DataFrame"


def _is_pandas_series(value: Any) -> bool:
    return value.__class__.__module__.startswith("pandas") and value.__class__.__name__ == "Series"


def _is_numpy_array(value: Any) -> bool:
    return value.__class__.__module__.startswith("numpy") and hasattr(value, "tolist")


def _is_numpy_scalar(value: Any) -> bool:
    return value.__class__.__module__.startswith("numpy") and hasattr(value, "item")


def _primitive(value: Any) -> Any:
    """Convert scalar-like objects into JSON-friendly primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if _is_numpy_scalar(value):
        return value.item()
    return value


def _frame_to_records(frame: Any) -> dict[str, Any]:
    normalized = frame.copy()
    normalized.index = normalized.index.map(str)
    normalized.columns = normalized.columns.map(str)
    return {
        "index": [str(index) for index in normalized.index],
        "columns": [str(column) for column in normalized.columns],
        "records": [
            {str(column): _to_jsonable(value) for column, value in row.items()}
            for row in normalized.to_dict(orient="records")
        ],
    }


def _series_to_mapping(series: Any) -> dict[str, Any]:
    normalized = series.copy()
    normalized.index = normalized.index.map(str)
    return {str(index): _to_jsonable(value) for index, value in normalized.items()}


def _mapping_to_dict(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    return {str(key): _to_jsonable(value) for key, value in mapping.items()}


def _to_jsonable(value: Any) -> Any:
    """Convert biology evidence payloads into JSON-safe Python containers."""

    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if _is_pandas_dataframe(value):
        return _frame_to_records(value)
    if _is_pandas_series(value):
        return _series_to_mapping(value)
    if _is_numpy_array(value):
        return _to_jsonable(value.tolist())
    if isinstance(value, Mapping):
        return _mapping_to_dict(value)
    if isinstance(value, (tuple, list)):
        return [_to_jsonable(item) for item in value]
    return _primitive(value)


@dataclass(frozen=True)
class LiteratureEvidenceRecord:
    """Normalized PubMed/PMC-style literature evidence."""

    source: str
    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    title: str = ""
    journal: str = ""
    year: int | None = None
    authors: tuple[str, ...] = ()
    abstract: str = ""
    mesh_terms: tuple[str, ...] = ()
    links: Mapping[str, str] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    raw_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "pmid": self.pmid,
            "pmcid": self.pmcid,
            "doi": self.doi,
            "title": self.title,
            "journal": self.journal,
            "year": self.year,
            "authors": list(self.authors),
            "abstract": self.abstract,
            "mesh_terms": list(self.mesh_terms),
            "links": _mapping_to_dict(self.links),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
            "raw_ref": self.raw_ref,
        }


@dataclass(frozen=True)
class ExpressionDatasetRecord:
    """Normalized GEO-style expression dataset metadata."""

    accession: str
    record_type: str = "series"
    title: str = ""
    organism: str = ""
    platforms: tuple[str, ...] = ()
    samples: tuple[str, ...] = ()
    series: tuple[str, ...] = ()
    pubmed_ids: tuple[str, ...] = ()
    download_refs: Mapping[str, str] = field(default_factory=dict)
    summary: str = ""
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "accession": self.accession,
            "record_type": self.record_type,
            "title": self.title,
            "organism": self.organism,
            "platforms": list(self.platforms),
            "samples": list(self.samples),
            "series": list(self.series),
            "pubmed_ids": list(self.pubmed_ids),
            "download_refs": _mapping_to_dict(self.download_refs),
            "summary": self.summary,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ProteinEvidenceRecord:
    """Normalized UniProt-style protein evidence."""

    source: str
    accession: str
    reviewed: bool | None = None
    protein_name: str = ""
    gene_names: tuple[str, ...] = ()
    organism: str = ""
    function: str = ""
    xrefs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    citations: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "accession": self.accession,
            "reviewed": self.reviewed,
            "protein_name": self.protein_name,
            "gene_names": list(self.gene_names),
            "organism": self.organism,
            "function": self.function,
            "xrefs": _mapping_to_dict(self.xrefs),
            "citations": list(self.citations),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class TargetDiseaseEvidenceRecord:
    """Normalized Open Targets-style target/disease association evidence."""

    source: str
    target_id: str
    target_symbol: str = ""
    disease_id: str = ""
    disease_name: str = ""
    association_score: float | None = None
    data_type_scores: Mapping[str, float] = field(default_factory=dict)
    data_sources: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target_id": self.target_id,
            "target_symbol": self.target_symbol,
            "disease_id": self.disease_id,
            "disease_name": self.disease_name,
            "association_score": self.association_score,
            "data_type_scores": _mapping_to_dict(self.data_type_scores),
            "data_sources": list(self.data_sources),
            "evidence_refs": list(self.evidence_refs),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DrugEvidenceRecord:
    """Normalized ChEMBL-style drug and activity evidence."""

    source: str
    chembl_id: str
    pref_name: str = ""
    synonyms: tuple[str, ...] = ()
    max_phase: int | None = None
    targets: tuple[str, ...] = ()
    mechanisms: tuple[str, ...] = ()
    activities: tuple[Mapping[str, Any], ...] = ()
    indications: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "chembl_id": self.chembl_id,
            "pref_name": self.pref_name,
            "synonyms": list(self.synonyms),
            "max_phase": self.max_phase,
            "targets": list(self.targets),
            "mechanisms": list(self.mechanisms),
            "activities": [_mapping_to_dict(activity) for activity in self.activities],
            "indications": list(self.indications),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class BiologyEvidenceResult:
    """Common provider-neutral envelope for biology evidence records."""

    query: str
    records: tuple[Any, ...] = ()
    provider: str = "fixture"
    status: str = "ok"
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "records": [_to_jsonable(record) for record in self.records],
            "provider": self.provider,
            "status": self.status,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }
