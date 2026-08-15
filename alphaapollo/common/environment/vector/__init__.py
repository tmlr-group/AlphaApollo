"""Common vector environment construction and presentation."""

from alphaapollo.common.environment.vector.alfworld import (
    AlfWorldVectorEnvironmentManager,
)
from alphaapollo.common.environment.vector.base import (
    VectorEnvironmentBatchAdapter,
    VectorEnvironmentManagerBase,
    VectorRuntimeEnvironmentBatch,
)
from alphaapollo.common.environment.vector.registry import make_vector_envs
from alphaapollo.common.environment.vector.search import SearchVectorEnvironmentManager
from alphaapollo.common.environment.vector.sokoban import (
    SokobanVectorEnvironmentManager,
)
from alphaapollo.common.environment.vector.webshop import (
    WebShopVectorEnvironmentManager,
)

__all__ = [
    "AlfWorldVectorEnvironmentManager",
    "SearchVectorEnvironmentManager",
    "SokobanVectorEnvironmentManager",
    "VectorEnvironmentBatchAdapter",
    "VectorEnvironmentManagerBase",
    "VectorRuntimeEnvironmentBatch",
    "WebShopVectorEnvironmentManager",
    "make_vector_envs",
]
