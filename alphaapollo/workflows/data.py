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

"""Prepared inputs, private-gold alignment, and trajectory metrics projection.

Implementations live in ``alphaapollo.workflows._data``; this module is the
supported import surface for callers and tests. Durable writes are owned by
:mod:`alphaapollo.records.workflow.storage` and re-exported here without an
override path.
"""

from __future__ import annotations

from alphaapollo.records.trajectory.metrics import (
    TrajectoryEvidenceError as TrajectoryEvidenceError,
)
from alphaapollo.records.workflow.checkpoints import (
    IncrementalWorkflowRecorder as IncrementalWorkflowRecorder,
)
from alphaapollo.records.workflow.models import (
    WorkflowInput as WorkflowInput,
)
from alphaapollo.records.workflow.models import (
    WorkflowResult as WorkflowResult,
)
from alphaapollo.records.workflow.storage import (
    agent_trajectory_record as agent_trajectory_record,
)
from alphaapollo.records.workflow.storage import (
    persist_results as persist_results,
)
from alphaapollo.workflows._data.gold import (
    _PUBLIC_TASK_METADATA_KEYS as _PUBLIC_TASK_METADATA_KEYS,
)
from alphaapollo.workflows._data.gold import (
    Cell as Cell,
)
from alphaapollo.workflows._data.gold import (
    _public_task_metadata as _public_task_metadata,
)
from alphaapollo.workflows._data.gold import (
    align_public_inputs_with_private_gold as align_public_inputs_with_private_gold,
)
from alphaapollo.workflows._data.gold import (
    expand_cells as expand_cells,
)
from alphaapollo.workflows._data.loaders import (
    _DECODABLE_ENVELOPES as _DECODABLE_ENVELOPES,
)
from alphaapollo.workflows._data.loaders import (
    InputDataError as InputDataError,
)
from alphaapollo.workflows._data.loaders import (
    _decode_task_payload as _decode_task_payload,
)
from alphaapollo.workflows._data.loaders import (
    _filter_split as _filter_split,
)
from alphaapollo.workflows._data.loaders import (
    _read_input_records as _read_input_records,
)
from alphaapollo.workflows._data.loaders import (
    _read_json_records as _read_json_records,
)
from alphaapollo.workflows._data.loaders import (
    _read_jsonl_records as _read_jsonl_records,
)
from alphaapollo.workflows._data.loaders import (
    _read_parquet_records as _read_parquet_records,
)
from alphaapollo.workflows._data.loaders import (
    _record_mappings as _record_mappings,
)
from alphaapollo.workflows._data.loaders import (
    _records_to_inputs as _records_to_inputs,
)
from alphaapollo.workflows._data.loaders import (
    _task_payloads as _task_payloads,
)
from alphaapollo.workflows._data.loaders import (
    load_prepared_inputs as load_prepared_inputs,
)
from alphaapollo.workflows._data.loaders import (
    validate_inputs as validate_inputs,
)
from alphaapollo.workflows._data.projection import (
    _TOKEN_COUNT_KEYS as _TOKEN_COUNT_KEYS,
)
from alphaapollo.workflows._data.projection import (
    _is_token_count as _is_token_count,
)
from alphaapollo.workflows._data.projection import (
    _response_token_count as _response_token_count,
)
from alphaapollo.workflows._data.projection import (
    _step_trajectory_events as _step_trajectory_events,
)
from alphaapollo.workflows._data.projection import (
    _token_count as _token_count,
)
from alphaapollo.workflows._data.projection import (
    _trajectory_event as _trajectory_event,
)
from alphaapollo.workflows._data.projection import (
    _validated_checkpoint as _validated_checkpoint,
)
from alphaapollo.workflows._data.projection import (
    _write_trajectory_events as _write_trajectory_events,
)
from alphaapollo.workflows._data.projection import (
    write_checkpoint_trajectory_projection as write_checkpoint_trajectory_projection,
)
from alphaapollo.workflows._data.projection import (
    write_trajectory_projection as write_trajectory_projection,
)
from alphaapollo.workflows._data.tool_events import (
    _environment_tool_event_payloads as _environment_tool_event_payloads,
)
from alphaapollo.workflows._data.tool_events import (
    _external_tool_event_payloads as _external_tool_event_payloads,
)
from alphaapollo.workflows._data.tool_events import (
    _external_tool_id as _external_tool_id,
)
from alphaapollo.workflows._data.tool_events import (
    _singular_tool_event as _singular_tool_event,
)
from alphaapollo.workflows._data.tool_events import (
    _tool_event_payloads as _tool_event_payloads,
)

__all__ = [
    "Cell",
    "InputDataError",
    "agent_trajectory_record",
    "IncrementalWorkflowRecorder",
    "align_public_inputs_with_private_gold",
    "expand_cells",
    "load_prepared_inputs",
    "persist_results",
    "validate_inputs",
    "write_trajectory_projection",
    "write_checkpoint_trajectory_projection",
]
