"""Branch search database bootstrap and canonical initial-program seeding."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents import AgentResult, AgentTask, AgentTurn
from alphaapollo.reasoning.agents.environment_lifecycle import invoke_environment_init
from alphaapollo.reasoning.agents.model import (
    GenerationRequest,
    GenerationResponse,
    SamplingOptions,
)
from alphaapollo.reasoning.search.population import (
    _GLOBAL_RANDOM_LOCK,
    _load_skydiscover_database,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.memory._math.evidence import _candidate_evidence, _observation_text
from alphaapollo.workflows.memory._math.journal import _initial_candidate_event, _save_database
from alphaapollo.workflows.memory._math.settings import (
    _CIRCLE_PACKING_SYSTEM_PROMPT,
    _INITIAL_PROGRAM_STEP_ID,
    _OPTIMIZER_ROLE_ID,
    _facade_override,
    _SearchState,
    _SessionConfig,
)


def _create_branch_state(
    session_config: _SessionConfig,
    *,
    journal_path: Path,
    run_id: str,
    workflow_input: WorkflowInput,
    branch_index: int,
) -> _SearchState:
    seed_material = (
        f"{session_config.random_seed}:{session_config.workflow_name}:"
        f"{workflow_input.input_id}:{branch_index}"
    )
    derived_seed = int.from_bytes(
        hashlib.sha256(seed_material.encode("utf-8")).digest()[:8],
        "big",
    )
    rng = random.Random(derived_seed)
    checkpoint = (
        journal_path.parent
        / "math-memory"
        / hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
        / hashlib.sha256(workflow_input.input_id.encode("utf-8")).hexdigest()[:16]
        / f"branch-{branch_index}"
    )
    load_database = _facade_override("_load_skydiscover_database", _load_skydiscover_database)
    with _GLOBAL_RANDOM_LOCK:
        process_state = random.getstate()
        random.setstate(rng.getstate())
        try:
            database, program_type = load_database(
                session_config.search_name,
                session_config.database_options,
                checkpoint,
            )
            search_random_state = random.getstate()
        finally:
            random.setstate(process_state)
    return _SearchState(
        database=database,
        program_type=program_type,
        checkpoint_path=checkpoint,
        random_state=search_random_state,
    )


def _evaluate_initial_program(
    session_config: _SessionConfig,
    workflow_input: WorkflowInput,
    *,
    branch_index: int,
    environment_factory: Callable[[AgentTask], object],
) -> AgentResult:
    task_id = (
        f"{workflow_input.input_id}:branch-{branch_index}:"
        f"initial-program:{session_config.initial_program_sha256[:16]}"
    )
    action = f"<program>\n{session_config.initial_program}\n</program>"
    task = AgentTask(
        task_id=task_id,
        system=_CIRCLE_PACKING_SYSTEM_PROMPT,
        prompt=workflow_input.problem,
        routing_key=f"{workflow_input.input_id}:{session_config.workflow_name}:initial-program",
        metadata={
            "actor": "solver",
            "role": _OPTIMIZER_ROLE_ID,
            "workflow_input_id": workflow_input.input_id,
            "workflow_name": session_config.workflow_name,
            "workflow_step_id": _INITIAL_PROGRAM_STEP_ID,
            "branch_index": branch_index,
            "iteration": 0,
            "environment_user_prompt": workflow_input.problem,
        },
        task_payload=_thaw_json(workflow_input.task_payload),
        branch_id=f"branch-{branch_index}",
        round_index=0,
        sample_id=branch_index,
    )
    environment = environment_factory(task)
    try:
        initialization = invoke_environment_init(
            environment,
            task,
            seed=session_config.random_seed,
        )
        transition = environment.step(action)  # type: ignore[attr-defined]
    finally:
        close = getattr(environment, "close", None)
        if callable(close):
            close()

    request = GenerationRequest(
        request_id=f"{task_id}:0",
        model="repository-initial-program",
        messages=(
            {"role": "system", "content": _CIRCLE_PACKING_SYSTEM_PROMPT},
            {"role": "user", "content": workflow_input.problem},
        ),
        sampling=SamplingOptions(temperature=0.0, max_tokens=1, top_p=1.0),
        group_id=f"initial:{session_config.initial_program_sha256[:16]}",
        sample_id=branch_index,
        routing_key=task.routing_key,
    )
    response = GenerationResponse(
        request_id=request.request_id,
        group_id=request.group_id,
        sample_id=branch_index,
        content=action,
        finish_reason="repository_seed",
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        backend_metadata={
            "source": "repository_initial_program",
            "source_path": str(session_config.initial_program_path),
            "source_sha256": session_config.initial_program_sha256,
        },
    )
    return AgentResult(
        task_id=task_id,
        final_text=action,
        turns=(
            AgentTurn(
                index=0,
                generation_request=request,
                generation_response=response,
                environment_transition=transition,
            ),
        ),
        termination_reason=str(transition.termination_reason),
        metadata={"source": "repository_initial_program"},
        initial_observation=getattr(initialization, "observation", None),
    )


def _seed_initial_program(
    session_config: _SessionConfig,
    workflow_input: WorkflowInput,
    *,
    branch_index: int,
    state: _SearchState,
    evaluate_initial: Callable[[], AgentResult],
    with_state_random: Callable[[_SearchState, Callable[[], Any]], Any],
    observe_initial: Callable[[AgentResult], str | None],
    append_journal: Callable[[Mapping[str, object]], None],
) -> None:
    result = evaluate_initial()
    reward, metrics, valid, error = _candidate_evidence(result)
    if not valid:
        raise RuntimeError(f"Math initial program failed canonical Environment evaluation: {error}")
    candidate_id = result.task_id
    program = state.program_type(
        id=candidate_id,
        solution=session_config.initial_program,
        language="python",
        metrics=metrics,
        iteration_found=0,
        metadata={
            "alphaapollo_candidate_id": candidate_id,
            "alphaapollo_initial_program_sha256": session_config.initial_program_sha256,
        },
        artifacts={
            "feedback": _observation_text(result.turns[-1].environment_transition.observation)
        },
        generation=0,
    )
    with_state_random(
        state,
        lambda: state.database.add(program, iteration=0),  # type: ignore[attr-defined]
    )
    state.database.initial_program_id = program.id  # type: ignore[attr-defined]
    state.database.initial_program_score = reward  # type: ignore[attr-defined]
    _save_database(state, 0)
    assert state.results is not None
    assert state.rewards is not None
    assert state.program_sources is not None
    state.results[candidate_id] = result
    state.rewards[candidate_id] = reward
    state.program_sources[program.id] = candidate_id
    state.initial_candidate_id = candidate_id
    state.logical_iteration = 1
    entry_id = observe_initial(result)
    append_journal(
        _initial_candidate_event(
            session_config,
            workflow_input=workflow_input,
            branch_index=branch_index,
            candidate_id=candidate_id,
            entry_id=entry_id,
            program_id=program.id,
            reward=reward,
            metrics=metrics,
            random_state=state.random_state,
            result=result,
        )
    )
