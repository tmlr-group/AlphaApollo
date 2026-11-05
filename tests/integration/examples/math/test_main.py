"""Configuration and registration tests for the unified Math entry point."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.domains.math.verification.support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
)
from alphaapollo.reasoning.agents.external_agent_runtime import workflow_workspace_path
from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    create_custom_verifier,
)
from alphaapollo.workflows.setup.composition import validate_composition_config
from examples.math import MATH_VERIFIERS, register_math_verifiers
from examples.math.knot_simplification.problem import load_task
from examples.math.main import (
    TASKS,
    _display_path,
    _record_knot_tool_activity,
    _require_direct_tool_use,
    _validate_knot_publication,
    _validate_knot_result,
    configured_run,
)
from examples.math.run_metrics import agent_seconds, tool_call_activity, usage


def test_every_math_verifier_is_explicitly_registered() -> None:
    register_math_verifiers()

    assert set(MATH_VERIFIERS) <= set(available_custom_verifiers())


@pytest.mark.parametrize("task_name", tuple(TASKS))
def test_full_math_run_configs_use_native_reused_workspaces_and_custom_verifiers(
    tmp_path: Path,
    task_name: str,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    run_root = tmp_path / task_name
    config = configured_run(
        task,
        run_root=run_root,
        model=None,
        agent_timeout_s=30.0,
        verifier_timeout_s=15.0,
        keep_workspaces=False,
    )

    validate_composition_config(config)
    runtime = config.runtimes["solver"]
    if task_name == "knot-simplification":
        assert runtime.type == "alphaapollo"
        assert runtime.options["model"] == "qwen3.5-27b"
        assert runtime.options["tools"] == (
            "regina_inspect",
            "regina_propose_or_apply",
        )
        assert runtime.options["backend"]["options"]["timeout"] == 30.0
    else:
        assert runtime.type == "external"
        assert runtime.options["reuse_workspace"] is True
        assert runtime.options["keep_workspaces"] is False
    verifier = config.verifiers[task.verifier_key]
    assert verifier.type == "custom"
    custom_config = verifier.options["config"]
    assert custom_config["workspace"] == str(
        workflow_workspace_path(
            run_root / "workspaces",
            workflow_name=config.workflow.name,
            input_id=task.input_id,
            branch_index=0,
        )
    )
    assert custom_config["round_budget"] in {6, 8, 10, 12}
    assert custom_config["timeout_s"] == 15.0
    assert config.output.directory == run_root / "apollo"
    granted_tools = {tool_id for role in config.workflow.roles for tool_id in role.tools}
    if task_name == "knot-simplification":
        assert granted_tools == {"regina_inspect", "regina_propose_or_apply"}
        assert config.environment.type == "default"
    elif task.required_tool is None:
        assert not granted_tools
    else:
        assert granted_tools == {task.required_tool}
        assert config.environment.type == "none"


def test_display_path_accepts_publish_targets_outside_the_repository(tmp_path: Path) -> None:
    target = tmp_path / "run-data.js"

    assert _display_path(target) == str(target)


def test_cgal_demo_pins_sol_high_and_solver_owned_tool_execution(tmp_path: Path) -> None:
    config = configured_run(
        TASKS["cgal-remeshing"],
        run_root=tmp_path / "cgal-remeshing",
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    runtime = config.runtimes["solver"]

    assert runtime.options["model"] == "gpt-5.6-sol"
    assert runtime.options["session"]["model"] == "gpt-5.6-sol"
    assert runtime.options["session"]["sandbox"] == "workspace-write"
    assert runtime.options["session"]["eventless_error_retries"] == 2
    assert runtime.options["session"]["config_overrides"] == ('model_reasoning_effort="high"',)
    assert config.workflow.roles[0].tools == ("cgal_surface_remesh",)


def test_command_line_model_override_replaces_the_cgal_default(tmp_path: Path) -> None:
    config = configured_run(
        TASKS["cgal-remeshing"],
        run_root=tmp_path / "cgal-remeshing",
        model="gpt-5.5",
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )

    assert config.runtimes["solver"].options["model"] == "gpt-5.5"
    assert config.runtimes["solver"].options["session"]["model"] == "gpt-5.5"


def test_required_math_tool_must_appear_in_every_agent_invocation() -> None:
    def result(*names: str) -> SimpleNamespace:
        calls = [SimpleNamespace(name=name) for name in names]
        response = SimpleNamespace(tool_calls=calls)
        return SimpleNamespace(turns=[SimpleNamespace(generation_response=response)])

    assert (
        _require_direct_tool_use(
            (result("alphaapollo.matlab_execute"), result("matlab_execute")),
            "matlab_execute",
        )
        == 2
    )
    with pytest.raises(RuntimeError, match=r"missing from calls \[2\]"):
        _require_direct_tool_use(
            (result("alphaapollo.matlab_execute"), result("shell")),
            "matlab_execute",
        )


@pytest.mark.parametrize(
    ("task_name", "scaffold", "version"),
    (
        ("steiner", "optimizer.py", "round-00-scaffold.py"),
        ("robot-routing", "planner.py", "round-00-scaffold.py"),
        ("non-obtuse-mesh", "optimizer.py", "round-00-scaffold.py"),
        ("jobshop", "scheduler.py", "round-00-scaffold.py"),
        ("cgal-remeshing", "strategy.json", "round-00-scaffold.json"),
        ("matlab-topology", "strategy.json", "round-00-scaffold.json"),
        ("sage-spectral", "strategy.json", "round-00-scaffold.json"),
        ("knot-simplification", "candidate.json", "round-00-scaffold.json"),
    ),
)
def test_every_math_factory_initializes_its_isolated_workspace(
    tmp_path: Path,
    task_name: str,
    scaffold: str,
    version: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    config = configured_run(
        task,
        run_root=tmp_path / task_name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    resource = config.verifiers[task.verifier_key]
    options = resource.options
    custom_config = options["config"]

    if task_name == "knot-simplification":
        from examples.math.knot_simplification import verifier as knot_verifier
        from tests.integration.examples.math.test_knot_simplification import FakeReplayClient

        monkeypatch.setattr(
            knot_verifier,
            "ReginaProcessClient",
            lambda: FakeReplayClient({}),
        )

    if task_name == "cgal-remeshing":
        from examples.math.cgal_remeshing import verifier as cgal_verifier
        from examples.math.cgal_remeshing.smoke import write_small_fixture

        # This checks factory/workspace composition. Native CGAL baseline acquisition
        # belongs to the opt-in smoke, just as MATLAB/Regina execution does below.
        mesh = tmp_path / "constructed-reference.ply"
        write_small_fixture(mesh)

        def prepare_fixture_workspace(self) -> None:
            cgal_verifier.initialize_agent_workspace(
                self._suite, self._workspace, incumbent_mesh=mesh
            )

        monkeypatch.setattr(
            cgal_verifier.CgalFeedbackVerifier,
            "prepare_agent_workspace",
            prepare_fixture_workspace,
        )

    if task_name == "matlab-topology":
        from examples.math.matlab_topology import verifier as matlab_verifier

        class FakeMatlabEvaluator:
            def __init__(self, _workspace: Path, *, timeout_s: float) -> None:
                assert timeout_s > 0

            def evaluate(
                self, candidate: dict[str, object]
            ) -> tuple[dict[str, object], dict[str, str]]:
                problem = candidate["problem"]
                assert isinstance(problem, dict)
                volume = float(problem["volume_fraction"])
                return (
                    {
                        "compliance": 100.0,
                        "load_compliances": [34.0, 33.0, 33.0],
                        "max_displacement": 0.2,
                        "volume_fraction": volume,
                        "gray_fraction": 1.0,
                    },
                    {"source": "test", "revision": "test"},
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(
            matlab_verifier,
            "MatlabTopologyEvaluator",
            FakeMatlabEvaluator,
        )

    verifier = create_custom_verifier(options["name"], custom_config)
    assert isinstance(verifier, Verifier)
    assert (Path(custom_config["workspace"]) / scaffold).is_file()
    assert (Path(custom_config["algorithm_versions"]) / version).is_file()


def test_knot_public_problem_and_workflow_match_trusted_configuration(
    tmp_path: Path,
) -> None:
    math_task = TASKS["knot-simplification"]
    trusted = load_task(math_task.root / "instances" / "suite.json")
    dataset = json.loads((math_task.root / "instances" / "tasks.jsonl").read_text(encoding="utf-8"))
    question = dataset["question"]
    encoded_state = json.dumps(
        trusted.initial_state.to_dict(),
        separators=(",", ":"),
    )
    assert f"Initial state: {encoded_state}." in question
    assert f"at most {trusted.max_certificate_length} moves" in question
    assert (
        f"Temporary crossing increase is bounded by {trusted.max_temporary_crossing_increase}."
    ) in question
    assert f"instance_id={trusted.instance_id}" in question

    config = configured_run(
        math_task,
        run_root=tmp_path / "knot",
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    round_budget = config.verifiers[math_task.verifier_key].options["config"]["round_budget"]
    feedback_transition = next(
        transition
        for transition in config.workflow.transitions
        if transition.source == "evaluate" and transition.target == "revise"
    )
    assert round_budget >= 6
    assert feedback_transition.max_iterations == round_budget - 1
    workflow_prompts = "\n".join(
        filter(
            None,
            (
                *(role.system_prompt for role in config.workflow.roles),
                *(step.input_template for step in config.workflow.steps),
            ),
        )
    )
    assert "Round 1 of 6" not in workflow_prompts
    assert "all six rounds" not in workflow_prompts


def test_math_usage_normalizes_native_openai_and_external_agent_token_names() -> None:
    def result(raw_usage: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(
            turns=(
                SimpleNamespace(
                    generation_response=SimpleNamespace(usage=raw_usage),
                ),
            )
        )

    totals = usage(
        (
            result(
                {
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 4},
                }
            ),
            result({"input_tokens": 7, "cached_input_tokens": 2, "output_tokens": 5}),
        )
    )

    assert totals == {"input_tokens": 18, "cached_input_tokens": 6, "output_tokens": 8}


def test_math_runtime_does_not_turn_missing_wall_time_into_zero_seconds() -> None:
    measured = SimpleNamespace(metadata={"runtime_seconds": 1.25})
    missing = SimpleNamespace(metadata={})

    assert agent_seconds((measured,)) == 1.25
    assert agent_seconds((measured, missing)) is None


def _tool_result(
    *outcomes: str,
    tool_name: str = "regina_inspect",
) -> SimpleNamespace:
    turns = []
    for index, outcome in enumerate(outcomes, start=1):
        call_id = f"call-{index}"
        call = SimpleNamespace(id=call_id, name=tool_name)
        if outcome == "refused":
            metadata = {"tool_refused": "tool_budget_exhausted"}
        elif outcome in {"succeeded", "failed"}:
            metadata = {
                "tool_request": {"call_id": call_id, "tool_id": tool_name},
                "tool_record": {
                    "tool_id": tool_name,
                    "exit_code": 0 if outcome == "succeeded" else 1,
                },
            }
        elif outcome == "unmatched":
            metadata = {}
        else:
            raise ValueError(f"unsupported outcome: {outcome}")
        turns.append(
            SimpleNamespace(
                generation_response=SimpleNamespace(tool_calls=(call,)),
                environment_transition=SimpleNamespace(metadata=metadata),
            )
        )
    return SimpleNamespace(turns=tuple(turns))


def _evidence_state(label: str, crossings: int) -> dict[str, object]:
    return {
        "pd": [],
        "zero_crossing_components": 1 if crossings == 0 else 0,
        "crossing_count": crossings,
        "component_count": 1,
        "digest": f"sha256:{label * 64}",
    }


def _apply_result(
    before: dict[str, object],
    after: dict[str, object],
    move: dict[str, object],
) -> SimpleNamespace:
    call_id = "apply-call"
    tool_name = "regina_propose_or_apply"
    arguments = {"mode": "apply", "state": before, "move": move}
    stdout = json.dumps(
        {
            "ok": True,
            "result": {
                "input_digest": before["digest"],
                "move": move,
                "after_state": after,
                "receipt": {
                    "operation": move["operation"],
                    "before_digest": before["digest"],
                    "after_digest": after["digest"],
                },
            },
        }
    )
    metadata = {
        "tool_request": {
            "call_id": call_id,
            "tool_id": tool_name,
            "arguments": arguments,
        },
        "tool_response": {
            "call_id": call_id,
            "tool_id": tool_name,
            "exit_code": 0,
            "stdout": stdout,
        },
        "tool_record": {
            "tool_id": tool_name,
            "exit_code": 0,
            "args": arguments,
            "stdout": stdout,
        },
    }
    return SimpleNamespace(
        turns=(
            SimpleNamespace(
                generation_response=SimpleNamespace(
                    tool_calls=(SimpleNamespace(id=call_id, name=tool_name),)
                ),
                environment_transition=SimpleNamespace(metadata=metadata),
            ),
        )
    )


def _candidate_solution(
    before: dict[str, object],
    after: dict[str, object],
    move: dict[str, object],
    *,
    best_crossings: int,
) -> dict[str, object]:
    return {
        "iteration": 1,
        "status": "improved",
        "candidate": {
            "moves": [move],
            "trace": [{"state": before}, {"state": after}],
        },
        "best": {"crossing_count": best_crossings},
    }


def _publication_evidence() -> tuple[dict[str, object], tuple[SimpleNamespace, ...]]:
    before = _evidence_state("a", 10)
    after = _evidence_state("b", 8)
    move: dict[str, object] = {"operation": "R2_REMOVE", "crossing_index": 0}
    solutions = [
        {"iteration": 0, "status": "unanswered", "best": {"crossing_count": 10}},
        _candidate_solution(before, after, move, best_crossings=8),
        *[
            {
                "iteration": index,
                "status": "invalid",
                "candidate": None,
                "best": {"crossing_count": 8},
            }
            for index in range(2, 7)
        ],
    ]
    payload: dict[str, object] = {
        "run": {
            "round_budget": 6,
            "optimization_rounds": 6,
            "valid_replays": 1,
            "invalid_rounds": 5,
            "iterations": [{"iteration": index, "valid": index == 1} for index in range(1, 7)],
        },
        "cases": [{"solutions": solutions}],
    }
    retained = (
        _apply_result(before, after, move),
        *tuple(_tool_result("succeeded") for _ in range(5)),
    )
    return payload, retained


def test_knot_tool_activity_separates_attempts_executions_and_refusals() -> None:
    activity = tool_call_activity(
        (
            _tool_result("succeeded", "refused"),
            _tool_result("failed", "unmatched", tool_name="regina_propose_or_apply"),
        )
    )

    assert activity == (
        {
            "iteration": 1,
            "tool_call_attempts": 2,
            "executed_tool_calls": 1,
            "successful_tool_calls": 1,
            "failed_tool_calls": 0,
            "refused_tool_calls": 1,
            "unmatched_tool_calls": 0,
        },
        {
            "iteration": 2,
            "tool_call_attempts": 2,
            "executed_tool_calls": 1,
            "successful_tool_calls": 0,
            "failed_tool_calls": 1,
            "refused_tool_calls": 0,
            "unmatched_tool_calls": 1,
        },
    )


def test_knot_tool_activity_rejects_a_mismatched_execution_record() -> None:
    result = _tool_result("succeeded")
    result.turns[0].environment_transition.metadata["tool_record"]["tool_id"] = "other_tool"

    activity = tool_call_activity((result,))[0]

    assert activity["tool_call_attempts"] == 1
    assert activity["executed_tool_calls"] == 0
    assert activity["successful_tool_calls"] == 0
    assert activity["unmatched_tool_calls"] == 1


def test_knot_tool_activity_is_recorded_per_round_and_for_the_whole_run() -> None:
    payload = {
        "run": {"iterations": [{"iteration": 1}, {"iteration": 2}]},
        "cases": [
            {
                "solutions": [
                    {"iteration": 0, "status": "unanswered"},
                    {"iteration": 1, "status": "invalid", "candidate": None},
                    {"iteration": 2, "status": "invalid", "candidate": None},
                ]
            }
        ],
    }
    retained = (
        _tool_result("succeeded", "refused"),
        _tool_result("succeeded", "succeeded", tool_name="regina_propose_or_apply"),
    )

    _record_knot_tool_activity(payload, retained)

    assert payload["run"]["tool_call_attempts"] == 4
    assert payload["run"]["executed_tool_calls"] == 3
    assert payload["run"]["successful_tool_calls"] == 3
    assert payload["run"]["refused_tool_calls"] == 1
    assert payload["run"]["iterations"][0]["executed_tool_calls"] == 1
    assert payload["run"]["iterations"][1]["executed_tool_calls"] == 2


def test_knot_result_gate_rejects_a_normal_looking_all_invalid_run() -> None:
    payload, retained = _publication_evidence()
    payload["run"]["valid_replays"] = 0
    payload["run"]["invalid_rounds"] = 6
    for row in payload["run"]["iterations"]:
        row["valid"] = False
    payload["cases"][0]["solutions"][1]["candidate"] = None

    with pytest.raises(RuntimeError, match="no successful trusted certificate replay"):
        _validate_knot_result(payload, retained)


def test_knot_result_gate_rejects_inconsistent_replay_counts() -> None:
    payload, retained = _publication_evidence()
    payload["run"]["valid_replays"] = 6

    with pytest.raises(RuntimeError, match="inconsistent replay counts"):
        _validate_knot_result(payload, retained)


def test_knot_publication_gate_requires_a_regina_call_in_every_model_round() -> None:
    payload, retained = _publication_evidence()

    _validate_knot_publication(payload, retained)
    with pytest.raises(RuntimeError, match="round 6 has no successful executed"):
        _validate_knot_publication(payload, (*retained[:5], _tool_result("refused")))

    with pytest.raises(RuntimeError, match="round 6 has unmatched"):
        _validate_knot_publication(
            payload,
            (*retained[:5], _tool_result("succeeded", "unmatched")),
        )


def test_knot_publication_gate_binds_certificate_to_same_round_apply_result() -> None:
    payload, retained = _publication_evidence()
    wrong_after = _evidence_state("c", 7)
    before = _evidence_state("a", 10)
    move: dict[str, object] = {"operation": "R2_REMOVE", "crossing_index": 0}

    with pytest.raises(RuntimeError, match="certificate does not match same-round"):
        _validate_knot_publication(
            payload,
            (_apply_result(before, wrong_after, move), *retained[1:]),
        )


def test_knot_publication_gate_does_not_count_non_regina_tools() -> None:
    payload, retained = _publication_evidence()

    with pytest.raises(RuntimeError, match="used non-Regina tools"):
        _validate_knot_publication(
            payload,
            (*retained[:5], _tool_result("succeeded", tool_name="python")),
        )


def test_knot_publication_gate_rejects_six_model_revisions_without_improvement() -> None:
    payload, retained = _publication_evidence()
    payload["cases"][0]["solutions"][-1]["best"]["crossing_count"] = 10

    with pytest.raises(RuntimeError, match="trusted retained improvement"):
        _validate_knot_publication(payload, retained)


def test_math_verifier_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        FeedbackVerifierConfig.from_mapping(
            {
                "suite": "suite.json",
                "workspace": "workspace",
                "algorithm_versions": "versions",
                "round_budget": 1,
                "timeout_s": 1,
                "unexpected": True,
            }
        )


def test_candidate_environment_does_not_forward_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "secret")

    environment = candidate_process_environment(tmp_path)

    assert "EXAMPLE_API_KEY" not in environment
    assert environment["PWD"] == str(tmp_path)
    assert environment["PYTHONHASHSEED"] == "0"


def test_math_factory_refuses_to_overwrite_an_existing_run_workspace(tmp_path: Path) -> None:
    register_math_verifiers()
    task = TASKS["jobshop"]
    config = configured_run(
        task,
        run_root=tmp_path / task.name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    options = config.verifiers[task.verifier_key].options

    create_custom_verifier(options["name"], options["config"])
    with pytest.raises(FileExistsError):
        create_custom_verifier(options["name"], options["config"])
