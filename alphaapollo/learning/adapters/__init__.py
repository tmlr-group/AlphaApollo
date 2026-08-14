"""Adapters from durable Common records to Learning runtime containers."""

from alphaapollo.learning.adapters.dataproto import (
    CORE_ROLLOUT_TENSOR_FIELDS,
    OUTPUT_TO_INPUT_TENSOR_FIELD,
    DataProtoAdapter,
    DataProtoRestoreError,
)
from alphaapollo.learning.adapters.rollout_tensors import (
    ROLLOUT_TENSOR_FIELDS,
    RolloutTensorError,
    TurnSegment,
    assemble_trajectory_row,
    build_rollout_row,
    rollout_response_row,
    stack_to_dataproto,
)

__all__ = [
    "CORE_ROLLOUT_TENSOR_FIELDS",
    "OUTPUT_TO_INPUT_TENSOR_FIELD",
    "ROLLOUT_TENSOR_FIELDS",
    "DataProtoAdapter",
    "DataProtoRestoreError",
    "RolloutTensorError",
    "TurnSegment",
    "assemble_trajectory_row",
    "build_rollout_row",
    "rollout_response_row",
    "stack_to_dataproto",
]
