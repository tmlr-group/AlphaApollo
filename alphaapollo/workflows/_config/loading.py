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


def compose_config_mapping(path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Read one config, resolve its Hydra defaults list when present, and apply overrides.

    Standalone JSON/YAML mappings keep their existing behavior. A YAML primary
    config containing ``defaults`` is composed relative to its own directory,
    with AlphaApollo's packaged config groups appended after that primary search
    path. Hydra control nodes are consumed before the strict RunConfig parser sees
    the resulting ordinary mapping.

    ``overrides`` are ``a.b=value`` expressions (``--set``). Each value is parsed
    as YAML and set literally at its dotted path after composition, replacing the
    value there and adding the last key when absent; a value is never interpolated.
    One case changes: when the composed config cannot resolve (for example a
    ``${oc.env:...}`` without a default whose variable is unset), composition is
    retried with the overridden values in place, so an override can replace the
    value that failed. Interpolations that reference an overridden key then see the
    override. A config that resolves without that retry composes exactly as before.
    If the retry also fails, the original error is reported, followed by the
    retry's error.
    """

    parsed = [_parse_override(expression) for expression in overrides]
    source = Path(path).resolve()
    raw = read_config_mapping(source)
    if "defaults" not in raw:
        for override in parsed:
            _set_override(raw, override)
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

    retry_error: BaseException | None = None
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
            try:
                resolved = OmegaConf.to_container(composed, resolve=True, throw_on_missing=True)
            except OmegaConfBaseException as unresolved:
                if not _preset_overrides(composed, parsed):
                    raise
                try:
                    resolved = OmegaConf.to_container(composed, resolve=True, throw_on_missing=True)
                except OmegaConfBaseException as retried:
                    retry_error = retried
                    raise unresolved from None
    except (HydraException, OmegaConfBaseException, OSError, ValueError) as exc:
        message = f"could not compose config {source}: {exc}"
        if retry_error is not None and str(retry_error) != str(exc):
            message += f"\nretry with the --set values in place also failed: {retry_error}"
        raise ConfigError(message) from exc

    if not isinstance(resolved, Mapping):
        raise ConfigError("composed config root must be a mapping")
    resolved = dict(resolved)
    for override in parsed:
        _set_override(resolved, override)
    return resolved


def _parse_override(expression: str) -> tuple[str, list[str], Any]:
    if "=" not in expression:
        raise ConfigError(f"override {expression!r} must use a.b=value syntax")
    dotted, encoded = expression.split("=", 1)
    parts = dotted.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ConfigError(f"override path {dotted!r} must contain dotted identifiers")
    return dotted, parts, _parse_override_value(encoded)


def _preset_overrides(config: Any, parsed: Sequence[tuple[str, list[str], Any]]) -> bool:
    """Put overridden values into an unresolved composed config; return whether any changed.

    Used only after the config failed to resolve. A value that OmegaConf would
    interpret (``${...}``, ``???``, escapes) or cannot hold (for example a date)
    removes the existing node instead, so its own interpolation is not evaluated;
    the literal value is set after resolution either way. Paths through an
    interpolated, missing or non-mapping node are left alone. Never raises.
    """

    from omegaconf import OmegaConf, open_dict

    changed = False
    for _, parts, value in parsed:
        try:
            cursor = config
            for part in parts[:-1]:
                if (
                    part not in cursor.keys()
                    or OmegaConf.is_interpolation(cursor, part)
                    or OmegaConf.is_missing(cursor, part)
                    or not OmegaConf.is_dict(cursor[part])
                ):
                    break
                cursor = cursor[part]
            else:
                last = parts[-1]
                with open_dict(cursor):
                    if _is_plain_value(value):
                        cursor[last] = value
                    elif last in cursor.keys():
                        del cursor[last]
                    else:
                        continue
                changed = True
        except Exception:  # noqa: BLE001 - the retry is best effort; old semantics apply
            continue
    return changed


def _is_plain_value(value: Any) -> bool:
    """Whether OmegaConf stores ``value`` unchanged (no interpolation, escape or MISSING)."""

    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return "${" not in value and "\\" not in value and value != "???"
    if isinstance(value, list):
        return all(_is_plain_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_plain_value(item) for key, item in value.items())
    return False


def _apply_override(raw: dict[str, Any], expression: str) -> None:
    _set_override(raw, _parse_override(expression))


def _set_override(raw: dict[str, Any], override: tuple[str, list[str], Any]) -> None:
    dotted, parts, value = override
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
