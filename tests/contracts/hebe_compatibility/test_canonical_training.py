"""The Megatron architecture registry stays cold until a model is built."""

from __future__ import annotations

import subprocess
import sys


def test_canonical_architecture_registry_builders_stay_cold() -> None:
    script = """
import importlib.abc
import sys
class RejectTrainingRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'megatron', 'torch', 'verl', 'ray'}:
            raise AssertionError('architecture registry loaded optional runtime: ' + fullname)
        if fullname.startswith('alphaapollo.learning'):
            raise AssertionError('removed training alias imported: ' + fullname)
sys.meta_path.insert(0, RejectTrainingRuntime())
from alphahebe.backends.megatron.archs import ARCHS, get_model_builder
from alphahebe.backends.megatron.archs.causal_mlp import CausalMLPArch
assert isinstance(get_model_builder('causal_mlp'), CausalMLPArch)
assert ARCHS.get_or_custom('causal_mlp').name == 'causal_mlp'
assert 'alphahebe.backends.megatron.archs.causal_mlp_model' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
