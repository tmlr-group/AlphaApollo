"""Adapters from durable Common records to Learning runtime containers."""

from alphaapollo.learning.adapters.dataproto import (
    CORE_ROLLOUT_TENSOR_FIELDS,
    DataProtoAdapter,
    DataProtoRestoreError,
)

__all__ = ["CORE_ROLLOUT_TENSOR_FIELDS", "DataProtoAdapter", "DataProtoRestoreError"]
