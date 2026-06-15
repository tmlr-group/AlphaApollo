"""Side-effect-free public exports for expanded biology evidence tools."""
from __future__ import annotations

from .chembl import normalize_chembl_fixture
from .agentic import (
    default_expanded_specialist_registry,
    expanded_biology_specialist_registry,
    run_bio_drug_specialist,
    run_bio_expression_specialist,
    run_bio_literature_specialist,
    run_bio_protein_specialist,
    run_bio_target_specialist,
)
from .models import (
    BiologyEvidenceResult,
    DrugEvidenceRecord,
    ExpressionDatasetRecord,
    LiteratureEvidenceRecord,
    ProteinEvidenceRecord,
    TargetDiseaseEvidenceRecord,
)
from .fixtures import BIO_FIXTURE_ROOT, load_bio_fixture, resolve_bio_fixture
from .ncbi import normalize_geo_fixture, normalize_pmc_idconv_fixture, normalize_pubmed_fixture
from .opentargets import normalize_opentargets_fixture
from .services import (
    lookup_expression_dataset,
    lookup_drug_evidence,
    lookup_protein,
    lookup_target_disease_evidence,
    search_literature,
)
from .transport import BioTransport, StdlibBioTransport
from .uniprot import normalize_uniprot_fixture

__all__ = [
    "BIO_FIXTURE_ROOT",
    "BioTransport",
    "BiologyEvidenceResult",
    "DrugEvidenceRecord",
    "ExpressionDatasetRecord",
    "LiteratureEvidenceRecord",
    "ProteinEvidenceRecord",
    "StdlibBioTransport",
    "TargetDiseaseEvidenceRecord",
    "default_expanded_specialist_registry",
    "expanded_biology_specialist_registry",
    "load_bio_fixture",
    "lookup_expression_dataset",
    "lookup_drug_evidence",
    "lookup_protein",
    "lookup_target_disease_evidence",
    "normalize_chembl_fixture",
    "normalize_geo_fixture",
    "normalize_opentargets_fixture",
    "normalize_pmc_idconv_fixture",
    "normalize_pubmed_fixture",
    "normalize_uniprot_fixture",
    "resolve_bio_fixture",
    "run_bio_drug_specialist",
    "run_bio_expression_specialist",
    "run_bio_literature_specialist",
    "run_bio_protein_specialist",
    "run_bio_target_specialist",
    "search_literature",
]
