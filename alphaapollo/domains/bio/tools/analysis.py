"""Stable facade for deterministic Apollo-Bio analysis contracts and algorithms.

Implementations live in the sibling private package :mod:`alphaapollo.domains.bio.tools._analysis`;
this module is the supported public import surface.
"""

if __package__:
    from ._analysis.differential_expression import DifferentialExpressionAnalyzer
    from ._analysis.matrix import ResponseMatrix
    from ._analysis.pathway import PathwayEnricher, PathwayEnrichmentProfile
    from ._analysis.qc import FeatureCatalog, QualityControl
    from ._analysis.schemas import (
        AnndataQcInput,
        AnndataQcResult,
        CandidateDisposition,
        DifferentialExpressionInput,
        DifferentialExpressionResult,
        FeatureLookupInput,
        FeatureLookupResult,
        PathwayEnrichInput,
        PathwayEnrichResult,
        ToolUnavailableError,
    )
else:
    from _analysis.differential_expression import DifferentialExpressionAnalyzer
    from _analysis.matrix import ResponseMatrix
    from _analysis.pathway import PathwayEnricher, PathwayEnrichmentProfile
    from _analysis.qc import FeatureCatalog, QualityControl
    from _analysis.schemas import (
        AnndataQcInput,
        AnndataQcResult,
        CandidateDisposition,
        DifferentialExpressionInput,
        DifferentialExpressionResult,
        FeatureLookupInput,
        FeatureLookupResult,
        PathwayEnrichInput,
        PathwayEnrichResult,
        ToolUnavailableError,
    )

__all__ = [
    "AnndataQcInput",
    "AnndataQcResult",
    "CandidateDisposition",
    "DifferentialExpressionAnalyzer",
    "DifferentialExpressionInput",
    "DifferentialExpressionResult",
    "FeatureCatalog",
    "FeatureLookupInput",
    "FeatureLookupResult",
    "PathwayEnricher",
    "PathwayEnrichInput",
    "PathwayEnrichmentProfile",
    "PathwayEnrichResult",
    "QualityControl",
    "ResponseMatrix",
    "ToolUnavailableError",
]
