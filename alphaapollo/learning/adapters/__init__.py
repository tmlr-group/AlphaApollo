"""Adapters from durable Common records to Learning runtime containers."""

from alphaapollo.learning.adapters.dataproto import (
    CORE_ROLLOUT_TENSOR_FIELDS,
    OUTPUT_TO_INPUT_TENSOR_FIELD,
    DataProtoAdapter,
    DataProtoRestoreError,
)
from alphaapollo.learning.adapters.rollout_dataproto import RolloutDataProtoAdapter

__all__ = [
    "CORE_ROLLOUT_TENSOR_FIELDS",
    "DataProtoAdapter",
    "DataProtoRestoreError",
    "OUTPUT_TO_INPUT_TENSOR_FIELD",
    "RolloutDataProtoAdapter",
]
