"""Setup ownership preserves identity and independently importable resource families."""

import importlib
import pickle
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["environment", "lifecycle", "runtime", "verifier"])
def test_setup_modules_have_canonical_ownership(name):
    module = importlib.import_module(f"alphaapollo.workflows.setup.{name}")
    assert module.__name__ == f"alphaapollo.workflows.setup.{name}"
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"alphaapollo.workflows.setup.resources.{name}")


def test_public_composer_is_the_implementation_owner():
    from alphaapollo.workflows.setup.composition import compose_resources

    assert compose_resources.__module__ == "alphaapollo.workflows.setup.composition"


@pytest.mark.parametrize(
    "historical",
    [
        b"calphaapollo.workflows.setup.resources.lifecycle\nExecutionResources\n.",
        b"calphaapollo.workflows.resources\nExecutionResources\n.",
    ],
)
def test_historical_execution_resource_class_requires_preserved_old_environment(historical):
    from alphaapollo.workflows.setup.lifecycle import ExecutionResources

    with pytest.raises(ModuleNotFoundError):
        pickle.loads(historical)
    assert pickle.loads(pickle.dumps(ExecutionResources)) is ExecutionResources


def test_setup_package_cold_import_acquires_no_composition_or_provider():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphacore', 'alphadiana', 'alphahebe',
            'alphaapollo.common', 'alphaapollo.reasoning',
            'alphaapollo.workflows.config', 'alphaapollo.workflows.run',
            'alphaapollo.workflows.setup.composition')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import alphaapollo.workflows.setup as setup
assert 'compose_resources' in setup.__all__
assert 'alphaapollo.workflows.setup.composition' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_setup_public_exports_resolve_to_public_composer():
    import alphaapollo.workflows.setup as setup
    from alphaapollo.workflows.setup import composition

    namespace = {}
    exec("from alphaapollo.workflows.setup import *", namespace)
    assert set(namespace) - {"__builtins__"} == set(composition.__all__)
    assert all(namespace[name] is getattr(composition, name) for name in setup.__all__)
    with pytest.raises(AttributeError):
        _ = setup.not_a_public_contract
