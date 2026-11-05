"""Legacy names retain identity while real Core environments enter Apollo."""

import pickle

import pytest
from alphacore.environments import lifecycle

from alphaapollo.tool_execution.environments import base


@pytest.mark.parametrize(
    "name",
    [
        "BaseEnvironment",
        "Env",
        "EnvironmentContext",
        "EnvironmentInitResult",
        "EnvironmentLifecycleError",
        "EnvironmentObservation",
        "EnvironmentSession",
        "EnvironmentState",
        "EnvironmentTransition",
        "EnvStepOutput",
        "ObsType",
        "ActType",
    ],
)
def test_legacy_type_is_exact_canonical_type(name):
    assert getattr(base, name) is getattr(lifecycle, name)
    # A legacy pickle GLOBAL still resolves the old module's class name.
    payload = f"calphaapollo.tool_execution.environments.base\n{name}\n.".encode()
    assert pickle.loads(payload) is getattr(lifecycle, name)


def test_real_core_environment_enters_existing_apollo_adapter():
    class CoreEnvironment(lifecycle.BaseEnvironment):
        def __init__(self):
            self.closed = 0
            self.context = None

        def init(self, context):
            self.context = context
            return lifecycle.EnvironmentInitResult("ready", {"scene": "ordinary"})

        def step(self, action):
            assert action == "finish"
            return lifecycle.EnvironmentTransition(
                "done", 0, True, termination_reason="model_output"
            )

        def close(self):
            self.closed += 1

    environment = CoreEnvironment()
    adapter = base.RuntimeEnvironmentAdapter(environment, session_id="session", actor="solver")
    assert adapter.init("system", "question") == ("ready", {"scene": "ordinary"})
    assert isinstance(environment.context, lifecycle.EnvironmentContext)
    assert environment.context.user_prompt == "question"
    result = adapter.step("finish")
    assert result["done"] is True
    assert result["observations"] == ""
    adapter.close()
    assert environment.closed == 1
