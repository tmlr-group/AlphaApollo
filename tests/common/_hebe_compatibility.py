"""Reviewed finite shapes for legacy Hebe compatibility forwards."""

import ast


def normalized_ast(source):
    tree = ast.parse(source)
    # Only formatting, comments and docstrings are irrelevant to alias ownership.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


DIRECT = """import importlib
import sys
sys.modules[__name__] = importlib.import_module({target!r})
"""
OPTIONAL = """import importlib
import sys
try:
    _owner = importlib.import_module({target!r})
except ModuleNotFoundError as exc:
    if exc.name != "alphahebe":
        raise
    raise ImportError("Install alphaapollo[learning] to use the Hebe training provider.") from exc
sys.modules[__name__] = _owner
"""
PACKAGE = """from importlib import import_module
_owner = import_module({target!r})
def __getattr__(name):
    if name == "ARCH_REGISTRY" and hasattr(_owner, "ARCHS"):
        return _owner.ARCHS
    return getattr(_owner, name)
__all__ = getattr(_owner, "__all__", [])
"""
PRETRAIN_PACKAGE = """from importlib import import_module
_owner = import_module("alphahebe.integrations.megatron")
def __getattr__(name):
    if name in {"archs", "main_pretrain"}:
        return import_module(f"{__name__}.{name}")
    if name == "ARCH_REGISTRY" and hasattr(_owner, "ARCHS"):
        return _owner.ARCHS
    return getattr(_owner, name)
__all__ = getattr(_owner, "__all__", [])
"""
ARCHITECTURE_PACKAGE = """from importlib import import_module
_owner = import_module("alphahebe.integrations.megatron.archs")
def __getattr__(name):
    if name == "causal_mlp":
        return import_module(f"{__name__}.causal_mlp")
    if name == "ARCH_REGISTRY" and hasattr(_owner, "ARCHS"):
        return _owner.ARCHS
    return getattr(_owner, name)
__all__ = list(getattr(_owner, "__all__", []))
if "ARCH_REGISTRY" not in __all__:
    __all__.append("ARCH_REGISTRY")
"""
COMMAND = """import importlib
import sys
if __name__ == "__main__":
    raise SystemExit(importlib.import_module({command!r}).main())
else:
    sys.modules[__name__] = importlib.import_module({target!r})
"""
CAUSAL = """from importlib import import_module
from alphahebe.integrations.megatron.archs.causal_mlp import CausalMLPArch as CausalMLPArch
_MODEL_TYPES = {"CausalDepthwiseConv", "GLUMLP", "CausalMLPLayer", "CausalMLPModel"}
__all__ = ["CausalMLPArch", *sorted(_MODEL_TYPES)]
def __getattr__(name):
    if name in _MODEL_TYPES:
        return getattr(
            import_module("alphahebe.integrations.megatron.archs.causal_mlp_model"), name
        )
    return getattr(import_module("alphahebe.integrations.megatron.archs.causal_mlp"), name)
"""
CHECKPOINT = """from __future__ import annotations
def export_mcore_to_hf(mcore_ckpt_dir, hf_out_dir, **opts):
    from alphahebe.integrations.megatron.converters import get_converter
    return get_converter("qwen2").export(mcore_ckpt_dir, hf_out_dir, **opts)
__all__ = ["export_mcore_to_hf"]
"""
REFERENCE = """from importlib import import_module
def __getattr__(name):
    if name in {"parse_args", "_json_object"}:
        return getattr(import_module("alphacore_cli.improvement.dpo_reference"), name)
    return getattr(import_module("alphahebe.integrations.verl.prepare_dpo_reference"), name)
def main(argv=None):
    return import_module("alphacore_cli.improvement.dpo_reference").main(argv)
if __name__ == "__main__":
    main()
"""


def shape_matches(path, source, targets):
    if path == "learning/off_policy/pretrain/__init__.py":
        expected = [PRETRAIN_PACKAGE]
    elif path == "learning/off_policy/pretrain/archs/__init__.py":
        expected = [ARCHITECTURE_PACKAGE]
    elif path == "learning/off_policy/pretrain/archs/causal_mlp.py":
        expected = [CAUSAL]
    elif path == "learning/off_policy/pretrain/checkpoint_bridge.py":
        expected = [CHECKPOINT]
    elif path == "data_preprocess/prepare_dpo_reference.py":
        expected = [REFERENCE]
    else:
        assert len(targets) == 1
        target = targets[0]
        expected = [template.format(target=target) for template in (DIRECT, OPTIONAL, PACKAGE)]
        commands = {
            "learning/off_policy/pretrain/converters/mapping.py": (
                "alphacore_cli.checkpoint_mapping"
            ),
            "learning/off_policy/pretrain/converters/parity_check.py": (
                "alphacore_cli.checkpoint_parity"
            ),
        }
        if path in commands:
            expected.append(COMMAND.format(target=target, command=commands[path]))
    return normalized_ast(source) in {normalized_ast(x) for x in expected}
