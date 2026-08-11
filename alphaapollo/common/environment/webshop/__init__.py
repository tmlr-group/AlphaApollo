"""Vendored local and optional service-backed WebShop registration."""

from alphaapollo.common.environment.webshop.client import WebShopClient
from alphaapollo.common.environment.webshop.environment import WebShopEnvironment
from alphaapollo.common.environment.webshop.envs import WebShopVectorEnv, build_webshop_envs
from alphaapollo.common.environment.webshop.local_envs import (
    WebShopLocalVectorEnv,
    WebshopMultiProcessEnv,
    build_local_webshop_envs,
)
from alphaapollo.common.environment.webshop.projection import webshop_projection
from alphaapollo.common.environment.webshop.success import (
    adapt_webshop_outcome,
    resolve_success_threshold,
)

__all__ = [
    "WebShopClient",
    "WebShopEnvironment",
    "WebShopLocalVectorEnv",
    "WebShopVectorEnv",
    "WebshopMultiProcessEnv",
    "adapt_webshop_outcome",
    "build_local_webshop_envs",
    "build_webshop_envs",
    "resolve_success_threshold",
    "webshop_projection",
]
