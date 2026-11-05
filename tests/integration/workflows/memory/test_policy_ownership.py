"""Memory policy relocation preserves public identity and cold import boundaries."""

import importlib
import pickle
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "legacy,canonical",
    [
        ("alphaapollo.evolving.memory_profile", "alphaapollo.workflows.memory.profiles"),
        ("alphaapollo.evolving.memory.scratchpad", "alphaapollo.workflows.memory.scratchpad"),
        ("alphaapollo.evolving.memory.tool_adapters", "alphaapollo.workflows.memory.tool_adapters"),
    ],
)
def test_legacy_policy_module_is_canonical(legacy, canonical):
    assert importlib.import_module(legacy) is importlib.import_module(canonical)


def test_historical_profile_class_record_resolves_to_canonical_owner():
    from alphaapollo.workflows.memory.profiles import MEMORY_FULL, MemoryProfile

    # Protocol-0 GLOBAL records contain the historic module and class name.
    assert pickle.loads(b"calphaapollo.evolving.memory_profile\nMemoryProfile\n.") is MemoryProfile
    restored = pickle.loads(pickle.dumps(MEMORY_FULL))
    assert restored == MEMORY_FULL
    assert type(restored) is MemoryProfile


def test_policy_only_cold_import_needs_no_runtime_or_optional_provider():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphacore', 'alphadiana', 'alphahebe',
            'alphaapollo.common', 'alphaapollo.reasoning', 'alphaapollo.workflows.config',
            'alphaapollo.workflows.run', 'alphaapollo.workflows.memory.session')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from alphaapollo.workflows.memory.profiles import NAMED_PROFILES
from alphaapollo.workflows.memory.scratchpad import update_scratchpad
assert NAMED_PROFILES['full'].tier_names == ('semantic', 'lexical')
assert update_scratchpad('', op='append', content='own note') == 'own note'
import alphaapollo.evolving.memory_profile as old
assert old.NAMED_PROFILES is NAMED_PROFILES
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_lazy_public_exports_keep_original_objects_and_star_contract():
    import alphaapollo.workflows as workflows
    import alphaapollo.workflows.memory as memory
    from alphaapollo.workflows.config import RunConfig
    from alphaapollo.workflows.memory.session import WorkflowMemorySession
    from alphaapollo.workflows.run import run_workflow

    assert workflows.RunConfig is RunConfig
    assert workflows.run_workflow is run_workflow
    assert memory.WorkflowMemorySession is WorkflowMemorySession
    for package in (workflows, memory):
        namespace = {}
        exec(f"from {package.__name__} import *", namespace)
        assert set(namespace) - {"__builtins__"} == set(package.__all__)
        assert all(namespace[name] is getattr(package, name) for name in package.__all__)
        with pytest.raises(AttributeError):
            _ = package.not_a_public_contract
