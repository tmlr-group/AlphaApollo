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

"""Generic batched interpreter for the strict Workflow configuration DSL.

Implementations live in ``alphaapollo.workflows._executor``; this module is the
supported import surface for callers and tests.
"""

from __future__ import annotations

from alphaapollo.workflows._executor.engine import (
    WorkflowExecutor as WorkflowExecutor,
)
from alphaapollo.workflows._executor.prompts import (
    _MAX_JOIN_INPUTS_BYTES as _MAX_JOIN_INPUTS_BYTES,
)
from alphaapollo.workflows._executor.prompts import (
    _candidate_result as _candidate_result,
)
from alphaapollo.workflows._executor.prompts import (
    _candidate_text as _candidate_text,
)
from alphaapollo.workflows._executor.prompts import (
    _join_inputs_payload as _join_inputs_payload,
)
from alphaapollo.workflows._executor.prompts import (
    _latest_feedback as _latest_feedback,
)
from alphaapollo.workflows._executor.prompts import (
    _output_text as _output_text,
)
from alphaapollo.workflows._executor.prompts import (
    _render_template as _render_template,
)
from alphaapollo.workflows._executor.prompts import (
    _select_verification_candidate as _select_verification_candidate,
)
from alphaapollo.workflows._executor.recovery import (
    _condition_matches as _condition_matches,
)
from alphaapollo.workflows._executor.recovery import (
    _source_step_id as _source_step_id,
)
from alphaapollo.workflows._executor.recovery import (
    _step_execution_identity as _step_execution_identity,
)
from alphaapollo.workflows._executor.recovery import (
    _validated_memory_provenance as _validated_memory_provenance,
)
from alphaapollo.workflows._executor.state import (
    WorkflowExecutionError as WorkflowExecutionError,
)
from alphaapollo.workflows._executor.state import (
    _coerce_inputs as _coerce_inputs,
)
from alphaapollo.workflows._executor.state import (
    _ExecutionSlot as _ExecutionSlot,
)
from alphaapollo.workflows._executor.state import (
    _invocation_id as _invocation_id,
)
from alphaapollo.workflows._executor.state import (
    _invocation_metadata as _invocation_metadata,
)
from alphaapollo.workflows._executor.state import (
    _validate_registry as _validate_registry,
)
from alphaapollo.workflows._executor.state import (
    _validate_unique_input_ids as _validate_unique_input_ids,
)

__all__ = ["WorkflowExecutionError", "WorkflowExecutor"]
