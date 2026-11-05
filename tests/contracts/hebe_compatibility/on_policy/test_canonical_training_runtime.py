"""Canonical rollout imports must not recreate the removed learning namespace."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "suffix",
    ["compatibility", "execution", "observability", "sequential"],
)
def test_canonical_rollout_import_has_no_learning_alias_dependency(suffix):
    script = """
import importlib
import importlib.abc
import sys
class RejectRemovedLearning(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'alphaapollo.learning' or fullname.startswith('alphaapollo.learning.'):
            raise AssertionError('removed learning namespace imported: ' + fullname)
sys.meta_path.insert(0, RejectRemovedLearning())
module = importlib.import_module(sys.argv[1])
assert module.__name__ == sys.argv[1]
assert not any(name == 'alphaapollo.learning' or name.startswith('alphaapollo.learning.')
               for name in sys.modules)
"""
    module = f"alphahebe.integrations.apollo.on_policy.rollout.{suffix}"
    subprocess.run([sys.executable, "-c", script, module], check=True, timeout=30)
