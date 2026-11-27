"""Math candidate memory backed by pinned SkyDiscover search policies.

Implementations live in ``alphaapollo.workflows.memory._math``; this module is
the supported import surface for callers and tests.
"""

from __future__ import annotations

from alphaapollo.reasoning.search.population import (
    SKYDISCOVER_COMMIT as SKYDISCOVER_COMMIT,
)
from alphaapollo.reasoning.search.population import (
    SKYDISCOVER_MAX_SOLUTION_LENGTH as SKYDISCOVER_MAX_SOLUTION_LENGTH,
)
from alphaapollo.reasoning.search.population import (
    _load_ada_paradigm_generator as _load_ada_paradigm_generator,
)
from alphaapollo.reasoning.search.population import (
    _load_skydiscover_database as _load_skydiscover_database,
)
from alphaapollo.reasoning.search.population import (
    _validated_skydiscover_database_config as _validated_skydiscover_database_config,
)
from alphaapollo.workflows.memory._math.adapter import (
    MathMemoryAdapter as MathMemoryAdapter,
)
from alphaapollo.workflows.memory._math.evidence import (
    _candidate_changes_summary as _candidate_changes_summary,
)
from alphaapollo.workflows.memory._math.evidence import (
    _candidate_evidence as _candidate_evidence,
)
from alphaapollo.workflows.memory._math.evidence import (
    _canonical_candidate_result as _canonical_candidate_result,
)
from alphaapollo.workflows.memory._math.evidence import (
    _observation_text as _observation_text,
)
from alphaapollo.workflows.memory._math.evidence import (
    _raw_model_response as _raw_model_response,
)
from alphaapollo.workflows.memory._math.evidence import (
    _scalar_metadata as _scalar_metadata,
)
from alphaapollo.workflows.memory._math.evidence import (
    _solution_text as _solution_text,
)
from alphaapollo.workflows.memory._math.session import (
    MathMemorySession as MathMemorySession,
)
from alphaapollo.workflows.memory._math.settings import (
    _CIRCLE_PACKING_SYSTEM_PROMPT as _CIRCLE_PACKING_SYSTEM_PROMPT,
)
from alphaapollo.workflows.memory._math.settings import (
    _load_skydiscover_prompt_builder as _load_skydiscover_prompt_builder,
)
from alphaapollo.workflows.memory._math.settings import (
    _MathMemorySettings as _MathMemorySettings,
)
from alphaapollo.workflows.memory._math.settings import (
    _SearchState as _SearchState,
)
from alphaapollo.workflows.memory._math.settings import (
    _validated_math_memory_settings as _validated_math_memory_settings,
)
from alphaapollo.workflows.memory._math.settings import (
    _validated_options as _validated_options,
)
from alphaapollo.workflows.memory._math.settings import (
    math_search_name as math_search_name,
)
from alphaapollo.workflows.memory._math.settings import (
    validate_math_memory_composition as validate_math_memory_composition,
)
from alphaapollo.workflows.memory._math.verify import (
    _restore_best_of_n_state as _restore_best_of_n_state,
)
from alphaapollo.workflows.memory._math.verify import (
    _validate_recovered_program as _validate_recovered_program,
)

__all__ = [
    "MathMemoryAdapter",
    "MathMemorySession",
    "SKYDISCOVER_COMMIT",
    "SKYDISCOVER_MAX_SOLUTION_LENGTH",
    "math_search_name",
    "validate_math_memory_composition",
]
