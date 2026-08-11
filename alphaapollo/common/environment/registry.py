"""Lazy registry for canonical AlphaApollo environment implementations."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from alphaapollo.common.environment.base import BaseEnvironment

EnvironmentFactory = Callable[..., BaseEnvironment[Any, Any]]

_BUILTINS = {
    "default": "alphaapollo.common.environment.default:DefaultEnvironment",
    "alfworld": "alphaapollo.common.environment.alfworld:AlfWorldEnvironment",
    "search": "alphaapollo.common.environment.search:SearchEnvironment",
    "sokoban": "alphaapollo.common.environment.sokoban:SokobanEnvironment",
    "webshop": "alphaapollo.common.environment.webshop:WebShopEnvironment",
}
_FACTORIES: dict[str, EnvironmentFactory | str] = dict(_BUILTINS)


def register_environment(name: str, factory: EnvironmentFactory, *, replace: bool = False) -> None:
    """Register a task environment without importing Learning."""

    key = _normalize_name(name)
    if key in _FACTORIES and not replace:
        raise ValueError(f"environment {key!r} is already registered")
    if not callable(factory):
        raise TypeError("environment factory must be callable")
    _FACTORIES[key] = factory


def get_environment_factory(name: str) -> EnvironmentFactory:
    key = _normalize_name(name)
    try:
        factory = _FACTORIES[key]
    except KeyError as exc:
        available = available_environments()
        raise KeyError(f"unknown environment {key!r}; available: {available}") from exc
    if isinstance(factory, str):
        module_name, attribute = factory.split(":", 1)
        factory = getattr(importlib.import_module(module_name), attribute)
        _FACTORIES[key] = factory
    return factory


def create_environment(name: str, /, **kwargs: Any) -> BaseEnvironment[Any, Any]:
    environment = get_environment_factory(name)(**kwargs)
    if not isinstance(environment, BaseEnvironment):
        raise TypeError(f"factory for {name!r} did not return BaseEnvironment")
    return environment


def available_environments() -> tuple[str, ...]:
    return tuple(sorted(_FACTORIES))


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("environment name must be non-empty")
    return name.strip().casefold()


__all__ = [
    "EnvironmentFactory",
    "available_environments",
    "create_environment",
    "get_environment_factory",
    "register_environment",
]
