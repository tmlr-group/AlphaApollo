"""Strict YAML parsing and non-secret operator path bindings."""

import os
import re
from pathlib import Path

import yaml


class UniqueLoader(yaml.SafeLoader):
    """Reject ambiguous configuration instead of silently replacing a key."""


def unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def load_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)


def bind_environment(value):
    if isinstance(value, dict):
        return {k: bind_environment(v) for k, v in value.items()}
    if isinstance(value, list):
        return [bind_environment(v) for v in value]
    if isinstance(value, str):

        def replace(match):
            name = match[1]
            if not name.startswith("BIO_") or any(x in name for x in ("KEY", "TOKEN", "PASSWORD")):
                raise ValueError(f"credential or unsupported environment binding: {name}")
            if not os.environ.get(name):
                raise ValueError(f"set {name} before executing this configuration")
            return os.environ[name]

        return re.sub(r"\$\{([A-Z][A-Z0-9_]*)\}", replace, value)
    return value
