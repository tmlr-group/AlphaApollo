# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict, versioned configuration records for Workflow execution.

Implementations live in ``alphaapollo.workflows._config``; this module is the
supported import surface for callers and tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphadiana.scorer.bio import BioGradingConfig

from alphaapollo.records._json import ConfigError as ConfigError
from alphaapollo.workflows._config.identity import (
    _jsonable as _jsonable,
)
from alphaapollo.workflows._config.identity import (
    coerce_config as coerce_config,
)
from alphaapollo.workflows._config.identity import (
    config_digest as config_digest,
)
from alphaapollo.workflows._config.identity import (
    execution_label as execution_label,
)
from alphaapollo.workflows._config.identity import (
    run_config_for_cell as run_config_for_cell,
)
from alphaapollo.workflows._config.loading import (
    _apply_override as _apply_override,
)
from alphaapollo.workflows._config.loading import (
    compose_config_mapping as compose_config_mapping,
)
from alphaapollo.workflows._config.loading import (
    read_config_mapping as read_config_mapping,
)
from alphaapollo.workflows._config.parsing import (
    _parse_dataset as _parse_dataset,
)
from alphaapollo.workflows._config.parsing import (
    _parse_memory as _parse_memory,
)
from alphaapollo.workflows._config.parsing import (
    _parse_output as _parse_output,
)
from alphaapollo.workflows._config.parsing import (
    _parse_resource as _parse_resource,
)
from alphaapollo.workflows._config.parsing import (
    _parse_resources as _parse_resources,
)
from alphaapollo.workflows._config.parsing import (
    _reject_in_loop_grading as _reject_in_loop_grading,
)
from alphaapollo.workflows._config.parsing import (
    load_run_config as load_run_config,
)
from alphaapollo.workflows._config.parsing import (
    load_workflow_config as load_workflow_config,
)
from alphaapollo.workflows._config.parsing import (
    parse_run_config as parse_run_config,
)
from alphaapollo.workflows._config.parsing import (
    parse_workflow_config as parse_workflow_config,
)
from alphaapollo.workflows._config.primitives import (
    _MAX_SEMANTIC_ROUTE_STATES as _MAX_SEMANTIC_ROUTE_STATES,
)
from alphaapollo.workflows._config.primitives import (
    CONFIG_VERSION as CONFIG_VERSION,
)
from alphaapollo.workflows._config.primitives import (
    _closed_options as _closed_options,
)
from alphaapollo.workflows._config.primitives import (
    _mapping as _mapping,
)
from alphaapollo.workflows._config.primitives import (
    _non_empty_string as _non_empty_string,
)
from alphaapollo.workflows._config.primitives import (
    _non_empty_string_value as _non_empty_string_value,
)
from alphaapollo.workflows._config.primitives import (
    _positive_finite_number as _positive_finite_number,
)
from alphaapollo.workflows._config.primitives import (
    _positive_int as _positive_int,
)
from alphaapollo.workflows._config.primitives import (
    _raw_int as _raw_int,
)
from alphaapollo.workflows._config.primitives import (
    _raw_string as _raw_string,
)
from alphaapollo.workflows._config.primitives import (
    _raw_string_tuple as _raw_string_tuple,
)
from alphaapollo.workflows._config.primitives import (
    _reject_unknown as _reject_unknown,
)
from alphaapollo.workflows._config.primitives import (
    _require_keys as _require_keys,
)
from alphaapollo.workflows._config.primitives import (
    _require_non_empty_string as _require_non_empty_string,
)
from alphaapollo.workflows._config.primitives import (
    _require_positive_int as _require_positive_int,
)
from alphaapollo.workflows._config.primitives import (
    _resolve_path as _resolve_path,
)
from alphaapollo.workflows._config.primitives import (
    _sequence as _sequence,
)
from alphaapollo.workflows._config.primitives import (
    _string_tuple as _string_tuple,
)
from alphaapollo.workflows._config.primitives import (
    _validate_semantic_route_reachability as _validate_semantic_route_reachability,
)
from alphaapollo.workflows._config.run_schema import (
    DatasetConfig as DatasetConfig,
)
from alphaapollo.workflows._config.run_schema import (
    ExecutionConfig as ExecutionConfig,
)
from alphaapollo.workflows._config.run_schema import (
    MemoryConfig as MemoryConfig,
)
from alphaapollo.workflows._config.run_schema import (
    OutputConfig as OutputConfig,
)
from alphaapollo.workflows._config.run_schema import (
    ResourceConfig as ResourceConfig,
)
from alphaapollo.workflows._config.run_schema import (
    RunConfig as RunConfig,
)
from alphaapollo.workflows._config.run_schema import (
    ScoringConfig as ScoringConfig,
)
from alphaapollo.workflows._config.run_schema import (
    _nested_resource as _nested_resource,
)
from alphaapollo.workflows._config.run_schema import (
    _resource_mapping as _resource_mapping,
)
from alphaapollo.workflows._config.schema import (
    EnsembleConfig as EnsembleConfig,
)
from alphaapollo.workflows._config.schema import (
    ParallelWorkflowConfig as ParallelWorkflowConfig,
)
from alphaapollo.workflows._config.schema import (
    RoleConfig as RoleConfig,
)
from alphaapollo.workflows._config.schema import (
    StepConfig as StepConfig,
)
from alphaapollo.workflows._config.schema import (
    TransitionConfig as TransitionConfig,
)
from alphaapollo.workflows._config.schema import (
    WorkflowConfig as WorkflowConfig,
)

__all__ = [
    "CONFIG_VERSION",
    "BioGradingConfig",
    "ConfigError",
    "DatasetConfig",
    "EnsembleConfig",
    "ExecutionConfig",
    "MemoryConfig",
    "OutputConfig",
    "ParallelWorkflowConfig",
    "ResourceConfig",
    "RoleConfig",
    "RunConfig",
    "ScoringConfig",
    "StepConfig",
    "TransitionConfig",
    "WorkflowConfig",
    "compose_config_mapping",
    "config_digest",
    "execution_label",
    "load_run_config",
    "load_workflow_config",
    "parse_run_config",
    "parse_workflow_config",
    "read_config_mapping",
]


def __getattr__(name: str) -> Any:
    if name == "BioGradingConfig":
        from alphadiana.scorer.bio import BioGradingConfig

        return BioGradingConfig
    raise AttributeError(name)
