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

"""File loading, Hydra defaults composition, and dotted CLI override application."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.records._json import ConfigError


def read_config_mapping(path: str | Path) -> dict[str, Any]:
    """Read a JSON/YAML object without interpreting it as a config record."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ConfigError(f"unsupported config extension {suffix!r}; use .json, .yaml, or .yml")
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read config {source}: {exc}") from exc
    try:
        if suffix == ".json":
            raw = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - environment-specific
                raise ConfigError("PyYAML is required to load YAML configs") from exc
            raw = yaml.safe_load(text)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"could not parse config {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("config root must be a mapping")
    return dict(raw)


def compose_config_mapping(path: str | Path) -> dict[str, Any]:
    """Read one config and resolve its Hydra defaults list when present.

    Standalone JSON/YAML mappings keep their existing behavior. A YAML primary
    config containing ``defaults`` is composed relative to its own directory,
    with AlphaApollo's packaged config groups appended after that primary search
    path. Hydra control nodes are consumed before the strict RunConfig parser sees
    the resulting ordinary mapping.
    """

    source = Path(path).resolve()
    raw = read_config_mapping(source)
    if "defaults" not in raw:
        return raw
    if source.suffix.lower() != ".yaml":
        raise ConfigError("Hydra-composed configs must use the .yaml extension")

    try:
        from hydra import compose, initialize_config_dir
        from hydra.errors import HydraException
        from omegaconf import OmegaConf
        from omegaconf.errors import OmegaConfBaseException
    except ImportError as exc:  # pragma: no cover - packaging/install failure
        raise ConfigError("hydra-core and omegaconf are required to compose YAML configs") from exc

    hydra_node = raw.get("hydra", {})
    if not isinstance(hydra_node, Mapping):
        raise ConfigError("hydra must be a mapping when provided")
    configured_paths = hydra_node.get("searchpath", ())
    if isinstance(configured_paths, (str, bytes)) or not isinstance(configured_paths, Sequence):
        raise ConfigError("hydra.searchpath must be a sequence")
    search_paths = list(configured_paths)
    if any(not isinstance(item, str) or not item.strip() for item in search_paths):
        raise ConfigError("hydra.searchpath must contain non-empty strings")
    for packaged_path in ("pkg://alphaapollo.configs", "pkg://alphaapollo.prompts"):
        if packaged_path not in search_paths:
            search_paths.append(packaged_path)

    try:
        with initialize_config_dir(
            config_dir=str(source.parent),
            job_name="alphaapollo-workflow",
            version_base=None,
        ):
            composed = compose(
                config_name=source.stem,
                overrides=[f"hydra.searchpath={json.dumps(search_paths)}"],
            )
            resolved = OmegaConf.to_container(composed, resolve=True, throw_on_missing=True)
    except (HydraException, OmegaConfBaseException, OSError, ValueError) as exc:
        raise ConfigError(f"could not compose config {source}: {exc}") from exc

    if not isinstance(resolved, Mapping):
        raise ConfigError("composed config root must be a mapping")
    return dict(resolved)


def _apply_override(raw: dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ConfigError(f"override {expression!r} must use a.b=value syntax")
    dotted, encoded = expression.split("=", 1)
    parts = dotted.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ConfigError(f"override path {dotted!r} must contain dotted identifiers")
    value = _parse_override_value(encoded)
    cursor: dict[str, Any] = raw
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            raise ConfigError(f"override path {dotted!r} crosses non-mapping key {part!r}")
        cursor = child
    cursor[parts[-1]] = value


def _parse_override_value(encoded: str) -> Any:
    try:
        import yaml
    except ImportError:
        try:
            return json.loads(encoded)
        except json.JSONDecodeError:
            return encoded
    try:
        return yaml.safe_load(encoded)
    except Exception as exc:
        raise ConfigError(f"could not parse override value {encoded!r}: {exc}") from exc
