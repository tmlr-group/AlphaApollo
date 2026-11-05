"""The search controller operates without Workflow, memory storage or an optimizer."""

import random
import subprocess
import sys
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.search.population import CandidatePopulation, SampledContext


def state():
    return SimpleNamespace(
        random_state=random.Random(13).getstate(),
        database=SimpleNamespace(),
        pending=SampledContext("parent", "parent"),
        pending_attempts=0,
        logical_iteration=0,
        evaluations=1,
        last_error="invalid candidate",
        failed_attempts=[{"solution": "invalid"}],
    )


def controller(search_name="topk"):
    return CandidatePopulation(
        search_name=search_name,
        num_context_programs=2,
        database_options={},
        prompt_builder=None,
        system_message="selected task",
        retry_times=2,
        candidate_budget=3,
    )


def test_search_import_does_not_require_application_composition_or_optimizer():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.startswith(('alphaapollo.workflows', 'alphaapollo.domains',
      'alphaapollo.workbench', 'alphaapollo.evolving', 'alphahebe', 'alphadiana',
      'alphacore.memory')):
   raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
from alphaapollo.reasoning.search.population import CandidatePopulation, RuntimeLLMPool
assert CandidatePopulation and RuntimeLLMPool
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_branch_rng_restores_process_state_even_after_failed_search_operation():
    population, branch = controller(), state()
    process_before = random.getstate()
    expected = random.Random()
    expected.setstate(branch.random_state)
    first, second = expected.random(), expected.random()

    def fail():
        assert random.random() == first
        raise RuntimeError("population refused")

    with pytest.raises(RuntimeError, match="population refused"):
        population.with_state_random(branch, fail)
    assert random.getstate() == process_before
    assert population.with_state_random(branch, random.random) == second
    assert random.getstate() == process_before


@pytest.mark.parametrize("search_name", ["topk", "adaevolve"])
def test_invalid_retry_policy_and_native_iteration_boundary_are_preserved(search_name):
    population, branch = controller(search_name), state()
    ended = []
    branch.database.end_iteration = ended.append
    pending = branch.pending
    assert population.finish_attempt(branch, valid=False, attempt_number=1) is False
    assert branch.pending == (None if search_name == "adaevolve" else pending)
    assert branch.pending_attempts == 1 and branch.logical_iteration == 0
    assert ended == [] and branch.failed_attempts
    assert population.finish_attempt(branch, valid=False, attempt_number=2) is True
    assert branch.pending is None and branch.pending_attempts == 0
    assert branch.logical_iteration == 1 and branch.failed_attempts == []
    assert ended == ([0] if search_name == "adaevolve" else [])
