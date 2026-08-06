"""Vendored local and optional service-backed WebShop registration."""

from alphaapollo.learning.environments.webshop.client import WebShopClient
from alphaapollo.learning.environments.webshop.envs import WebShopVectorEnv, build_webshop_envs
from alphaapollo.learning.environments.webshop.local_envs import (
    WebShopLocalVectorEnv,
    WebshopMultiProcessEnv,
    build_local_webshop_envs,
)
from alphaapollo.learning.environments.webshop.manager import WebShopEnvironmentManager
from alphaapollo.learning.environments.webshop.projection import webshop_projection
from alphaapollo.learning.environments.webshop.success import (
    adapt_webshop_outcome,
    resolve_success_threshold,
)

__all__ = [
    "WebShopClient",
    "WebShopEnvironmentManager",
    "WebShopLocalVectorEnv",
    "WebShopVectorEnv",
    "WebshopMultiProcessEnv",
    "adapt_webshop_outcome",
    "build_local_webshop_envs",
    "build_webshop_envs",
    "resolve_success_threshold",
    "webshop_projection",
]
