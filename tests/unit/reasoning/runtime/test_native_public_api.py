"""The public native port preserves real execution and ownership contracts."""

import subprocess
import sys
from collections import Counter

import pytest

from alphaapollo import native_runtime
from tests.unit.reasoning.runtime.test_alphaapollo_agent_runtime import (
    _Backend,
    _Environment,
    _final,
    _Response,
)


@pytest.mark.parametrize("name", ["EnvironmentProvider", "make_environment_provider"])
def test_native_port_does_not_export_retired_benchmark_providers(name):
    assert name not in native_runtime.__all__
    with pytest.raises(AttributeError):
        getattr(native_runtime, name)


def test_native_public_exports_keep_actual_provider_identity():
    import alphacore.generation as core

    from alphaapollo.reasoning.agents import AgentTask, AlphaApolloAgentRuntime
    from alphaapollo.reasoning.agents.model import (
        GenerationResponse,
        VerlLLMServerGenerationBackend,
    )

    assert native_runtime.NATIVE_RUNTIME_API_VERSION == 1
    assert native_runtime.AgentTask is AgentTask
    assert native_runtime.AlphaApolloAgentRuntime is AlphaApolloAgentRuntime
    assert native_runtime.GenerationResponse is GenerationResponse
    assert native_runtime.VerlLLMServerGenerationBackend is VerlLLMServerGenerationBackend
    for name in (
        "GenerationResponse",
        "GenerationBackend",
        "BackendCapabilities",
        "Provenance",
        "ToolCall",
        "VerlLLMServerGenerationBackend",
    ):
        assert getattr(native_runtime, name) is getattr(core, name)


@pytest.mark.parametrize("failure", [None, RuntimeError("generation failed"), KeyboardInterrupt()])
def test_public_native_runtime_keeps_episode_cleanup_and_primary_failure(failure):
    events = []
    backend = _Backend(
        {
            "a": [failure if failure is not None else _Response("a:0", "5")],
            "b": [_Response("b:0", "6")],
        }
    )
    environments = {name: _Environment(name, [_final()], events) for name in ("a", "b")}
    runtime = native_runtime.AlphaApolloAgentRuntime(
        backend,
        model="fixture",
        environment_factory=lambda task: environments[task.task_id],
        max_turns=1,
    )
    tasks = [
        native_runtime.AgentTask(task_id=name, system="Solve", prompt=name) for name in ("a", "b")
    ]
    if failure is None:
        results = runtime.run_batch(tasks)
        assert [result.final_text for result in results] == ["5", "6"]
        assert all(isinstance(result, native_runtime.AgentResult) for result in results)
    else:
        with pytest.raises(type(failure)) as caught:
            runtime.run_batch(tasks)
        assert caught.value is failure
    assert Counter((task, kind) for task, kind, _ in events if kind == "close") == Counter(
        {("a", "close"): 1, ("b", "close"): 1}
    )


def test_importing_native_port_does_not_load_training_or_execution_backends():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import alphaapollo.native_runtime; "
            "assert not any(n.split('.')[0] in {'torch','ray','verl','alphadiana','alphahebe'} "
            "for n in sys.modules); assert 'alphaapollo.reasoning.agents' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
