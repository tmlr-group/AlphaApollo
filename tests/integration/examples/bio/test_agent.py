"""Runnable Bio Agent composition tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio
import pytest
from alphacore.generation.base import SamplingOptions, ToolCall

from alphaapollo.domains.bio.runtime.evolution import (
    AggregateObservation,
    ProposalContext,
    RankingStrategy,
)
from alphaapollo.domains.bio.tools import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)
from alphaapollo.domains.bio.tools.mcp import (
    BIO_BRIDGE_MODULE,
    bio_external_bridge,
    build_bio_mcp_server,
)
from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external.agents.fake import FakeExternalSession
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
    project_outcome,
)
from alphaapollo.tool_execution import ArtifactStore
from examples.bio import agent as agent_runtime
from examples.bio.agent import (
    AgentToolEvidence,
    ExternalAgentRankingProposer,
    build_bio_external_agent_runtime,
)
from examples.bio.prompts import BioPromptConfig


def _executor(tmp_path: Path) -> BioScientificToolExecutor:
    store = ArtifactStore(tmp_path / "artifacts")
    basal = store.ref(store.put(b"{}", type_="application/json", created_by="test"))
    predicted_cells = store.ref(
        store.put(
            b"constructed-h5ad-fixture",
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **kwargs: StatePrediction(
            data={
                "effects": {
                    candidate: float(index)
                    for index, candidate in enumerate(kwargs["candidate_ids"])
                }
            },
            predicted_cells=predicted_cells,
        ),
        benchmark_validator=lambda **_: {
            "recall_at_budget": 0.5,
            "recall_at_fdr": 0.5,
            "evaluation_receipt_digest": "receipt",
            "sandboxed": True,
        },
        state_revision="state@frozen",
        benchmark_revision="perturbhd@frozen",
        frozen_candidate_ids=("G1", "G2"),
        state_basal_artifact=basal,
    )
    return executor


def test_bio_mcp_server_advertises_and_executes_injected_tools(tmp_path: Path) -> None:
    memory = pytest.importorskip("mcp.shared.memory")
    executor = _executor(tmp_path)
    server, bridge = build_bio_mcp_server(
        executor,
        tool_ids=("state_predict", "response_analyze"),
        max_tool_calls=2,
    )

    async def run() -> tuple[Any, Any]:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            listed = await client.list_tools()
            result = await client.call_tool(
                "state_predict",
                {"candidate_ids": ["G1", "G2"]},
            )
            hidden = await client.call_tool("benchmark_validate", {"ranking_artifact_id": "x"})
            return listed, result, hidden

    try:
        listed, result, hidden = anyio.run(run)
    finally:
        bridge.close()

    assert [tool.name for tool in listed.tools] == ["state_predict", "response_analyze"]
    assert result.isError is False
    assert result.structuredContent["tool_id"] == "state_predict"
    assert result.structuredContent["artifacts"]
    model_observation = json.loads(result.structuredContent["stdout"])
    assert (
        model_observation["result"]["response_manifest_artifact_id"]
        == (model_observation["artifact"]["id"])
    )
    assert model_observation["result"]["predicted_cells_artifact_id"] in {
        artifact["id"] for artifact in result.structuredContent["artifacts"]
    }
    assert hidden.isError is True
    assert hidden.structuredContent["error"]["code"] == "tool_not_allowed"


def test_external_bridge_declaration_uses_bio_entrypoint(tmp_path: Path) -> None:
    config = tmp_path / "bridge.json"
    config.write_text("{}", encoding="utf-8")

    declaration = bio_external_bridge(
        factory="package.module:create_executor",
        config=config,
        tool_ids=("state_predict", "benchmark_validate"),
        timeout_s=30,
        max_tool_calls=4,
    )

    assert declaration["args"][:2] == ["-m", BIO_BRIDGE_MODULE]
    assert declaration["args"][declaration["args"].index("--tools") + 1] == (
        "state_predict,benchmark_validate"
    )
    assert declaration["args"][declaration["args"].index("--max-tool-calls") + 1] == "4"


@pytest.mark.parametrize(("row_count", "call_count"), [(2500, 20), (200_000, 1)])
def test_bio_unlimited_tools_preserve_all_result_rows(
    tmp_path: Path, row_count: int, call_count: int
) -> None:
    memory = pytest.importorskip("mcp.shared.memory")
    executor = _executor(tmp_path)
    store = executor._store
    rows = [{"candidate_id": f"G{i // 100}", "gene": f"feature{i}"} for i in range(row_count)]
    ref = store.ref(
        store.put(
            json.dumps({"data": {"rows": rows}}).encode(),
            type_="application/json",
            created_by="constructed-test",
        )
    )
    executor.grant_artifact(ref)
    server, bridge = build_bio_mcp_server(executor, tool_ids=("artifact_get",))

    async def exercise():
        async with memory.create_connected_server_and_client_session(server) as client:
            for _ in range(call_count):
                result = await client.call_tool("artifact_get", {"artifact_id": ref.id})
                assert not result.isError
                assert json.loads(result.content[0].text) == result.structuredContent
                if row_count == 200_000:
                    # Bio's complete JSON result can exceed the multimodal bridge ceiling.
                    assert len(result.content[0].text) > 8 * 1024 * 1024
                content = json.loads(result.structuredContent["stdout"])["content"]
                assert content["data"]["rows"] == rows

    try:
        anyio.run(exercise)
    finally:
        bridge.close()


def test_runtime_builder_uses_registered_external_agent_session(
    monkeypatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}
    session = FakeExternalSession(answer="done")

    def factory(agent: str, options: dict[str, Any]):
        captured.update(agent=agent, options=options)
        return lambda: session

    monkeypatch.setattr(agent_runtime, "registered_session_factory", factory)
    runtime = build_bio_external_agent_runtime(
        agent="pi",
        model="test-model",
        bridge={"command": "python", "args": ["-m", BIO_BRIDGE_MODULE]},
        workspace_root=tmp_path,
    )
    result = runtime.run(
        AgentTask(
            task_id="external-bio",
            system="use tools",
            prompt="rank genes",
            tools=("state_predict",),
        )
    )

    assert result.final_text == "done"
    assert result.metadata["policy_source"] == "external_agent"
    assert captured["agent"] == "pi"
    assert captured["options"]["model"] == "test-model"
    assert captured["options"]["tool_mode"] == "no_builtin"
    assert captured["options"]["mcp_servers"]["apollo_bio"]["command"] == "python"


def test_generic_pi_runtime_preserves_slashes_in_model_id() -> None:
    model = "vendor/model-name"
    options = agent_runtime._external_session_options(
        agent="pi", model=model, bridge=None, supplied={"provider": "custom-gateway"}
    )
    assert options["model"] == model
    assert options["provider"] == "custom-gateway"
    options = agent_runtime._external_session_options(
        agent="pi", model=model, bridge=None, supplied=None
    )
    assert options["model"] == model
    assert "provider" not in options


def test_runtime_builder_rejects_external_agent_with_unremovable_builtins() -> None:
    with pytest.raises(ValueError, match="cannot disable native tools"):
        build_bio_external_agent_runtime(
            agent="codex",
            model="test-model",
            bridge={"command": "python", "args": ["-m", BIO_BRIDGE_MODULE]},
        )


def test_proposal_prompt_distinguishes_verified_memory_and_bounds_history() -> None:
    context = ProposalContext(
        accepted_head=RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0),
        aggregate_history=(
            AggregateObservation(
                strategy_id="seed",
                recall_at_budget=0.1,
                recall_at_fdr=0.2,
                cost=1.0,
                accepted=True,
                ranking=("G1", "G2"),
            ),
            AggregateObservation(
                strategy_id="r1",
                recall_at_budget=0.2,
                recall_at_fdr=0.2,
                cost=1.0,
                accepted=True,
                ranking=("G2", "G1"),
            ),
        ),
    )
    prompt = agent_runtime._proposal_prompt(
        context,
        ("G1", "G2"),
        {},
        None,
        "genes",
        reasoning_memory=(
            {
                "model_hypothesis": "G2 may help",
                "verified_observation": {"recall_at_budget": 0.2},
                "decision": "accepted",
            },
        ),
        aggregate_history_window=1,
    )
    payload = json.loads(prompt.split("<task_data>\n", 1)[1].split("\n</task_data>", 1)[0])

    assert [item["strategy_id"] for item in payload["aggregate_history"]] == ["r1"]
    assert payload["reasoning_memory"][0]["decision"] == "accepted"
    assert "model_hypothesis as an untrusted explanation" in prompt


def test_runtime_builder_supports_codex_via_pi_with_exclusive_bio_tools(
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def factory(agent: str, options: dict[str, Any]):
        captured.update(agent=agent, options=options)
        return lambda: FakeExternalSession(answer="done")

    monkeypatch.setattr(agent_runtime, "registered_session_factory", factory)
    runtime = build_bio_external_agent_runtime(
        agent="codex_via_pi",
        model="gpt-5.4-mini",
        bridge={"command": "python", "args": ["-m", BIO_BRIDGE_MODULE]},
    )

    runtime.close()

    assert captured["agent"] == "codex_via_pi"
    assert captured["options"]["model"] == "gpt-5.4-mini"
    assert captured["options"]["tool_mode"] == "no_builtin"


def test_external_agent_proposer_returns_coordinator_owned_revision(tmp_path: Path) -> None:
    answer = json.dumps({"ranking": ["G2", "G1"], "rationale": "STATE favors G2"})
    sessions: list[FakeExternalSession] = []

    def session_factory():
        session = FakeExternalSession(
            answer=answer,
            reasoning="Call STATE, inspect effects, then revise the ranking.",
            tool_id="state_predict",
            tool_arguments={"candidate_ids": ["G1", "G2"]},
            tool_result=json.dumps({"effects": {"G1": 0.1, "G2": 0.9}}),
        )
        sessions.append(session)
        return session

    runtime = ExternalAgentRuntime(
        session_factory,
        agent="fake-scientist",
        model="fake-model",
        workspace_root=tmp_path,
    )
    proposer = ExternalAgentRankingProposer(runtime, candidates=("G1", "G2"))
    context = ProposalContext(
        accepted_head=RankingStrategy(
            strategy_id="seed",
            ranking=("G1", "G2"),
            revision=0,
        ),
        gold_free_artifact_refs=("state-artifact",),
        aggregate_history=(
            AggregateObservation(
                strategy_id="seed",
                recall_at_budget=0.1,
                recall_at_fdr=0.2,
                cost=1.0,
                accepted=True,
                ranking=("G1", "G2"),
            ),
        ),
    )

    proposal = proposer(context)

    assert proposal.strategy_id == "seed-r1"
    assert proposal.parent_id == "seed"
    assert proposal.ranking == ("G2", "G1")
    assert proposal.state_evidence_refs == ("state-artifact",)
    assert ":propose-ranking:iteration-1" in sessions[0].calls[0]
    assert sessions[0].calls and sessions[0].closed is True


def test_yaml_prompts_reach_the_external_agent(tmp_path: Path) -> None:
    import yaml

    path = tmp_path / "prompts.yaml"
    path.write_text(
        "system: Custom scientist role\n"
        "evidence_only_instruction: Compare boundary uncertainty before allocating.\n"
        "adaptive_tool_instruction: Choose a batch using the configured budget.\n"
    )
    prompts = BioPromptConfig.from_mapping(yaml.safe_load(path.read_text()))
    tasks = []

    class CaptureSession(FakeExternalSession):
        def run(self, task, *, workspace):
            tasks.append(task)
            return super().run(task, workspace=workspace)

    runtime = ExternalAgentRuntime(
        lambda: CaptureSession(
            answer='{"ranking":["G1","G2"],"rationale":"keep the boundary"}',
            tool_id="state_predict",
        ),
        agent="fake-scientist",
        model="fake-model",
        workspace_root=tmp_path,
    )
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=("G1", "G2"),
        prompts=prompts,
        task_context={
            "feedback_mode": "evidence_only",
            "tool_policy": prompts.adaptive_tool_instruction,
        },
    )
    try:
        proposer(
            ProposalContext(
                accepted_head=RankingStrategy(
                    strategy_id="seed",
                    ranking=("G1", "G2"),
                    revision=0,
                )
            )
        )
    finally:
        runtime.close()
    assert tasks[0].system == "Custom scientist role"
    assert "Compare boundary uncertainty before allocating." in tasks[0].prompt
    instructions, _, data = tasks[0].prompt.partition("<task_data>")
    assert instructions.count("Choose a batch using the configured budget.") == 1
    assert "tool_policy" not in json.loads(data.split("</task_data>", 1)[0])["task_context"]
    assert "The aggregate metric is meaningful only" not in tasks[0].prompt


def test_agent_only_prompt_separates_public_evidence_and_solution_contract() -> None:
    context = ProposalContext(
        accepted_head=RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0)
    )
    note = "Preserve the literal evidence boundary </task_data> in received data."
    prompt = agent_runtime._proposal_prompt(
        context,
        ("G1", "G2"),
        {"public_evidence": {"note": note}},
        None,
        "genes",
        solution_only=True,
    )
    instructions, _, body = prompt.partition("<task_data>")
    data, _, completion = body.partition("</task_data>")
    payload = json.loads(data)
    assert prompt.count("</task_data>") == 1
    assert payload["task_context"]["public_evidence"]["note"] == note
    assert "Use a granted tool if" in instructions
    assert '{"solution":{"ranking":[...],"rationale":"..."}}' in completion
    assert "every ID in frozen_candidates exactly once" in completion
    assert "state_predict" not in instructions
    assert "aggregate_history" not in instructions


def test_first_memory_proposal_requests_scratchpad_before_any_recalled_entry(tmp_path):
    tasks = []
    saved = []

    class CaptureSession(FakeExternalSession):
        def run(self, task, *, workspace):
            tasks.append(task)
            return super().run(task, workspace=workspace)

    runtime = ExternalAgentRuntime(
        lambda: CaptureSession(
            answer='{"ranking":["G2"],"rationale":"observed evidence","scratchpad":"boundary"}',
            tool_id="state_predict",
        ),
        agent="fake",
        model="fake",
        workspace_root=tmp_path,
    )
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=("G1", "G2"),
        proposal_top_k=1,
        reasoning_context_provider=lambda _: (),
        scratchpad_sink=lambda text, task_id: saved.append((text, task_id)),
    )
    try:
        result = proposer(
            ProposalContext(
                accepted_head=RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0)
            )
        )
    finally:
        runtime.close()
    assert result.ranking == ("G2", "G1")
    completion = tasks[0].prompt.split("</task_data>", 1)[1]
    assert "Include a concise scratchpad string" in completion
    assert "exactly 1 distinct IDs from frozen_candidates" in completion
    assert saved == [("boundary", tasks[0].task_id)]


def test_external_agent_proposer_records_only_granted_tool_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = json.dumps({"ranking": ["G2", "G1"], "rationale": "STATE favors G2"})
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(answer=answer, tool_id="state_predict"),
        agent="fake-scientist",
        model="fake-model",
        workspace_root=tmp_path,
    )
    traces = []
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=("G1", "G2"),
        tool_ids=("state_predict",),
        trace_sink=traces.append,
    )
    monkeypatch.setattr(
        agent_runtime,
        "_tool_evidence",
        lambda _: (
            AgentToolEvidence("state-call", "state_predict", {}, "state result"),
            AgentToolEvidence("internal-call", "research_tracker", {}, "internal result"),
        ),
    )
    context = ProposalContext(
        accepted_head=RankingStrategy(
            strategy_id="seed",
            ranking=("G1", "G2"),
            revision=0,
        )
    )

    proposer(context)

    assert [item.tool_id for item in traces[0].tool_evidence] == ["state_predict"]


def test_external_agent_top_k_is_completed_from_the_accepted_head(tmp_path: Path) -> None:
    answer = json.dumps({"ranking": ["G3"], "rationale": "STATE prioritizes G3"})
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer=answer,
            tool_id="state_predict",
            tool_result=json.dumps({"artifact": {"id": "state-ref"}}),
        ),
        agent="fake-scientist",
        model="fake-model",
        workspace_root=tmp_path,
    )
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=("G1", "G2", "G3"),
        proposal_top_k=1,
    )
    context = ProposalContext(
        accepted_head=RankingStrategy(
            strategy_id="seed",
            ranking=("G2", "G1", "G3"),
            revision=0,
        )
    )

    proposal = proposer(context)

    assert proposal.ranking == ("G3", "G2", "G1")
    assert proposal.state_evidence_refs == ("state-ref",)


@pytest.mark.parametrize("termination", ["final", "timeout"])
def test_agent_audit_retains_full_observation_even_on_failure(tmp_path, termination):
    observation = "evidence-row\n" * 3000
    runtime = ExternalAgentRuntime(
        lambda: FakeExternalSession(
            answer='{"ranking":["G1","G2"],"rationale":"evidence"}',
            reasoning="available provider reasoning",
            tool_id="artifact_get",
            tool_arguments={"artifact_id": "visible"},
            tool_result=observation,
            termination_reason=termination,
        ),
        agent="fake",
        model="test-model",
        workspace_root=tmp_path / "workspace",
    )
    audit = tmp_path / "audit"
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=("G1", "G2"),
        tool_ids=("artifact_get",),
        audit_directory=audit,
    )
    context = ProposalContext(
        accepted_head=RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0)
    )
    try:
        if termination == "timeout":
            with pytest.raises(RuntimeError, match="did not complete"):
                proposer(context)
        else:
            proposer(context)
    finally:
        runtime.close()
    saved = next(audit.glob("*.output.json")).read_text()
    assert json.dumps(observation)[1:-1] in saved
    assert json.loads(next(audit.glob("*.input.json")).read_text())["tools"] == ["artifact_get"]
    checkpoint = json.loads(next((audit / "trajectory").glob("workflow-step-*.json")).read_text())
    trajectory = checkpoint["agent_trajectory"]
    assert trajectory["termination_reason"] == termination
    assert "available provider reasoning" in json.dumps(trajectory)
    assert observation in json.dumps(trajectory).replace("\\n", "\n")
    assert all(
        "generation_request" in turn
        and "generation_response" in turn
        and "environment_transition" in turn
        for turn in trajectory["turns"]
    )


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_tool_evidence_matches_each_runtime_result_by_call_id(parallel, failed, wrapped):
    calls = [
        ToolCall(id="call-a", name="bio_database_retrieve", arguments='{"candidate_ids":["G1"]}')
    ]
    if parallel:
        calls.append(
            ToolCall(
                id="call-b", name="response_analyze", arguments='{"response_artifact_id":"state"}'
            )
        )
    contents = {
        call.id: json.dumps({"artifact": {"id": f"artifact-{call.id}"}, "result": {"row": call.id}})
        for call in calls
    }
    if wrapped:
        contents = {
            call.id: json.dumps(
                {
                    "tool_id": call.name,
                    "call_id": call.id,
                    "stdout": contents[call.id],
                    "stderr": "",
                    "exit_code": int(failed),
                    "artifacts": [{"id": f"artifact-{call.id}"}],
                }
            )
            for call in calls
        }
    events = (
        tuple(ExternalEvent(kind="tool_call", tool_call=call) for call in calls)
        + tuple(
            ExternalEvent(
                kind="tool_result",
                call_id=call.id,
                tool_id=call.name,
                content=contents[call.id],
                failed=failed,
            )
            for call in reversed(calls)
        )
        + (ExternalEvent(kind="message", content="answer"),)
    )
    result = project_outcome(
        AgentTask(task_id="parallel-evidence", prompt="test", system="test"),
        ExternalRunOutcome(final_text="answer", events=events),
        agent="fake",
        model="test",
        sampling=SamplingOptions(temperature=1.0, max_tokens=1024),
    )
    if parallel:
        assert result.turns[0].environment_transition.observation.call_id is None
    evidence = agent_runtime._tool_evidence(result)
    assert [item.call_id for item in evidence] == [call.id for call in calls]
    for item, call in zip(evidence, calls, strict=True):
        assert item.observation == contents[call.id]
        assert item.artifact_refs == (f"artifact-{call.id}",)
        assert item.tool_id == call.name
        assert item.arguments == json.loads(call.arguments)


def test_tool_artifact_extraction_accepts_text_results_and_absent_refs():
    assert (
        agent_runtime._artifact_ids(json.dumps({"stdout": "plain text", "artifacts": None})) == ()
    )
    assert agent_runtime._artifact_ids(
        json.dumps(
            {
                "artifact": {"id": "primary"},
                "artifacts": [None, {"id": "matrix"}],
                "stdout": json.dumps({"artifact": {"id": "primary"}}),
            }
        )
    ) == ("primary", "matrix")


@pytest.mark.parametrize("agent", ["pi", "codex_via_pi"])
def test_bio_pi_disables_discovered_resources_but_keeps_explicit_bridge(agent):
    options = agent_runtime._external_session_options(
        agent=agent,
        model="test",
        bridge={"command": "python", "args": []},
        supplied=None,
    )
    assert options["isolate_discovery"] is True
    assert not options.get("extra_args")
    assert options["tool_mode"] == "no_builtin"
    assert agent_runtime.BIO_BRIDGE_SERVER_NAME in options["mcp_servers"]
    session = agent_runtime.registered_session_factory(agent, options)()
    try:
        argv = session.argv(AgentTask(task_id="isolation", system="Rules", prompt="Rank genes"))
        for flag in (
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
        ):
            assert argv.count(flag) == 1
        assert "--no-builtin-tools" in argv
        assert "-e" in argv
    finally:
        session.close()


@pytest.mark.parametrize("agent", ["pi", "codex_via_pi"])
def test_bio_pi_rejects_explicit_discovery_opt_out(agent):
    with pytest.raises(ValueError, match="isolate_discovery=True"):
        agent_runtime._external_session_options(
            agent=agent, model="test", bridge=None, supplied={"isolate_discovery": False}
        )


@pytest.mark.parametrize("agent", ["pi", "codex_via_pi"])
@pytest.mark.parametrize(
    "supplied,error",
    [
        ({"extra_args": ["--extension", "untrusted.ts"]}, "unchecked CLI"),
        ({"mcp_servers": {"foreign": {"command": "untrusted"}}}, "non-Bio MCP"),
        ({"model": "different-model"}, "model must match"),
        ({"tool_mode": "coding"}, "tool_mode='no_builtin'"),
    ],
)
def test_bio_isolated_sessions_keep_bridge_restrictions(agent, supplied, error):
    with pytest.raises(ValueError, match=error):
        agent_runtime._external_session_options(
            agent=agent,
            model="test",
            bridge={"command": "python", "args": []},
            supplied=supplied,
        )


def test_structured_final_rationale_is_lossless_and_does_not_change_ranking():
    rationale = {
        "basis": "signed cumulative score",
        "scores": {"G2": 0.2},
        "uncertainty": ["model bias", "limited cells"],
    }
    payload = {"ranking": ["G2", "G1"], "rationale": rationale}
    for wrapped in (False, True):
        parsed = agent_runtime._parse_proposal(
            json.dumps({"solution": payload} if wrapped else payload), solution_only=wrapped
        )
        assert parsed.ranking == ("G2", "G1")
        assert json.loads(parsed.rationale) == rationale
    with pytest.raises(ValueError, match="invalid schema"):
        agent_runtime._parse_proposal(json.dumps({"ranking": ["G2"], "rationale": {}}))
    with pytest.raises(ValueError, match="invalid schema"):
        agent_runtime._parse_proposal(json.dumps({"ranking": ["G2", "G2"], "rationale": rationale}))
