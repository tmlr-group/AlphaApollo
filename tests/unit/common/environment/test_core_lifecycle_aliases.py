"""Core lifecycle mechanisms enter Apollo through the model-facing adapter."""

from alphacore.environments import lifecycle

from alphaapollo.tool_execution.environments import base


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
    adapter = base.RuntimeEnvironmentAdapter(
        environment,
        session_id="session",
        actor="solver",
        task_id="task",
        branch_id="branch",
        round_index=2,
        seed=42,
    )
    assert adapter.init("system", "question") == ("ready", {"scene": "ordinary"})
    assert isinstance(environment.context, lifecycle.EnvironmentContext)
    assert environment.context.user_prompt == "question"
    assert environment.context.system_prompt == "system"
    assert environment.context.session_id == "session"
    assert environment.context.actor == "solver"
    assert environment.context.task_id == "task"
    assert environment.context.branch_id == "branch"
    assert environment.context.round_index == 2
    assert environment.context.seed == 42
    result = adapter.step("finish")
    assert result["done"] is True
    assert result["observations"] == ""
    adapter.close()
    assert environment.closed == 1
