"""Domain composition imports must not activate optional provider stacks."""

import subprocess
import sys


def test_all_domain_imports_are_cold_without_optional_providers():
    code = """
import importlib.abc, sys
forbidden = {'alphadiana', 'alphahebe', 'mujoco', 'rdkit', 'torch'}
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in forbidden:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Guard())
from alphaapollo.workflows.setup.domains.math import solve_math
from alphaapollo.workflows.setup.domains.bio import run_chemistry
from alphaapollo.workflows.setup.domains.robotics import run_mujoco
from alphaapollo.workflows.setup.domains.software import repair_workspace
assert all(callable(v) for v in (solve_math, run_chemistry, run_mujoco, repair_workspace))
assert not forbidden.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], text=True, capture_output=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr
