"""Scout + two real coordinator rounds using an offline scripted external agent."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphacore.artifacts.schemas import ArtifactRef
from alphacore.generation.base import ToolCall

from alphaapollo.domains.bio.runtime.evolution import RankingStrategy
from alphaapollo.domains.bio.tools import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)
from alphaapollo.domains.bio.tools.research_protocol import (
    ResearchJournal,
    ResearchProtocolConfig,
    RoundBinding,
)
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from examples.bio import research_rounds
from examples.bio.adaptive_vc import AdaptiveVCBudget, AdaptiveVCBudgetLedger
from examples.bio.prompts import BioPromptConfig
from examples.bio.tool_config import effective_adaptive_tools


@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("extra_tools", [True, False])
def test_round_lifecycle_exact_grants_and_complete_trajectory(
    tmp_path, monkeypatch, complete, extra_tools
):
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "inference.json",
        budget=AdaptiveVCBudget(24, 3, 24, (1, 2, 3)),
        candidates=("G1",),
        cells_per_candidate=8,
    )
    ledger.initialize()
    ledger.reserve("scout", ("G1",))
    ledger.complete(
        "scout",
        effects={"G1": 0.5},
        predicted_cells_artifact_id="scout-matrix",
        evidence_artifact_id="scout-receipt",
        elapsed_ms=1,
    )
    store = ArtifactStore(tmp_path / "artifacts")
    basal = store.ref(store.put(b"{}", type_="application/json", created_by="test"))
    matrix = store.ref(store.put(b"matrix", type_=PREDICTED_CELLS_ARTIFACT_TYPE, created_by="test"))
    protocol = ResearchProtocolConfig(max_tool_calls_per_inference=7)
    tools = effective_adaptive_tools(
        ("state_predict", "artifact_get", "response_analyze", "bio_database_retrieve")
        if extra_tools
        else ("state_predict",),
        protocol,
    )
    sessions = []
    manifests = []

    class Session:
        closed = False

        def __init__(self, executor, binding):
            self.executor, self.binding = executor, binding

        def run(self, task, *, workspace):
            assert task.tools == tools
            assert '"feedback_mode":"evidence_only"' in task.prompt
            assert '"discovery_budget_count":1' in task.prompt
            instructions, _, data = task.prompt.partition("<task_data>")
            assert "Evaluation scores are withheld until the episode ends." in instructions
            assert (
                instructions.index("Call record_experiment_plan")
                < instructions.index("Call state_predict")
                < instructions.index("Call record_experiment_interpretation")
                < instructions.index("submit the ranking")
            )
            assert (
                "research_instruction"
                not in json.loads(data.split("</task_data>", 1)[0])["task_context"]
            )
            assert "after a batch has positive recall" not in task.prompt
            assert self.binding.nonce not in task.prompt
            assert '"state_call_id"' not in task.prompt
            if self.binding.round_id == 2:
                assert '"phase":"closed"' in task.prompt
            events = [ExternalEvent(kind="reasoning", content="available reasoning")]

            def call(tool, args, index):
                call_id = f"round-{self.binding.round_id}-call-{index}"
                response = self.executor.execute(
                    ToolRequest(call_id=call_id, tool_id=tool, arguments=args, source="test"),
                    ExecutionContext(session_id=task.task_id),
                )
                assert response.exit_code == 0, response.stderr
                events.extend(
                    (
                        ExternalEvent(
                            kind="tool_call",
                            tool_call=ToolCall(id=call_id, name=tool, arguments=json.dumps(args)),
                        ),
                        ExternalEvent(
                            kind="tool_result",
                            call_id=call_id,
                            tool_id=tool,
                            content=response.stdout,
                        ),
                    )
                )
                return json.loads(response.stdout)["result"]

            if extra_tools:
                call("bio_database_retrieve", {"candidate_ids": ["G1"]}, "retrieval")
                if manifests:
                    call(
                        "response_analyze",
                        {"response_artifact_id": manifests[-1]},
                        "prior-analysis",
                    )
            call(
                "record_experiment_plan",
                {
                    "hypothesis": "G1 has positive effect",
                    "candidate_ids": ["G1"],
                    "predicted_observation": "positive",
                    "falsification_condition": "nonpositive",
                },
                1,
            )
            result = call("state_predict", {"candidate_ids": ["G1"]}, 2)
            manifests.append(result["response_manifest_artifact_id"])
            if extra_tools:
                call("response_analyze", {"response_artifact_id": manifests[-1]}, "analysis")
            if complete:
                call(
                    "record_experiment_interpretation",
                    {
                        "interpretation": "confirmed",
                        "claims": [
                            {
                                "candidate_id": "G1",
                                "response_artifact_id": result["response_manifest_artifact_id"],
                                "value": result["effects"]["G1"],
                            }
                        ],
                    },
                    3,
                )
            answer = json.dumps({"ranking": ["G1"], "rationale": "observed positive effect"})
            events.append(ExternalEvent(kind="message", content=answer))
            return ExternalRunOutcome(
                final_text=answer,
                events=tuple(events),
                termination_reason="final",
                usage={"input_tokens": 12, "output_tokens": 10},
            )

        def close(self):
            self.closed = True

    def build(**kwargs):
        assert kwargs["audit_directory"] == tmp_path / "pi-audit"
        assert not sessions or sessions[-1].closed
        args = kwargs["bridge"]["args"]
        payload = json.loads(Path(args[args.index("--config") + 1]).read_text())
        assert tuple(payload["allowed_tool_ids"]) == tools
        assert args[args.index("--tools") + 1] == ",".join(tools)
        assert args[args.index("--max-tool-calls") + 1] == "7"
        binding = RoundBinding(**payload["research_round"]["binding"])
        journal = ResearchJournal(Path(payload["research_round"]["journal"]))

        def predictor(**kwargs):
            call_id = kwargs["request"].call_id
            ledger.reserve(call_id, kwargs["candidate_ids"])
            ledger.complete(
                call_id,
                effects={"G1": 0.123456789},
                predicted_cells_artifact_id=matrix.id,
                evidence_artifact_id="receipt",
                elapsed_ms=1,
            )
            return StatePrediction(data={"effects": {"G1": 0.123456789}}, predicted_cells=matrix)

        executor = BioScientificToolExecutor(
            artifact_store=store,
            state_predictor=predictor,
            benchmark_validator=lambda **_: {},
            state_revision="state",
            benchmark_revision="benchmark",
            frozen_candidate_ids=("G1",),
            state_basal_artifact=basal,
            granted_artifacts=tuple(
                ArtifactRef.model_validate(ref) for ref in payload.get("granted_artifacts", [])
            ),
            allowed_tool_ids=tools,
            database_retriever=SimpleNamespace(
                retrieve=lambda request: {
                    "active_sources": ["reactome"],
                    "results": [{"candidate_id": "G1", "status": "matched"}],
                }
            )
            if extra_tools
            else None,
            research_journal=journal,
            research_binding=binding,
        )
        session = Session(executor, binding)
        if extra_tools and binding.round_id == 2:
            assert executor.resolve_response_matrix(manifests[-1]) == matrix
        sessions.append(session)
        return ExternalAgentRuntime(
            lambda: session,
            agent="fake",
            model="test-model",
            workspace_root=kwargs["workspace_root"],
        )

    monkeypatch.setattr(research_rounds, "build_gene_discovery_pi_runtime", build)

    def run():
        return research_rounds.run_research_rounds(
            run_dir=tmp_path,
            run_id="run",
            protocol=protocol,
            bridge_payload={},
            tool_ids=tools,
            ledger=ledger,
            rounds=3,
            seed=RankingStrategy(strategy_id="seed", ranking=("G1",), revision=0),
            candidates=("G1",),
            agent="fake",
            model="test-model",
            thinking="medium",
            session_timeout_s=10,
            network_environment={},
            prompts=BioPromptConfig.from_mapping(),
            task_context={},
            proposal_top_k=1,
            pi_audit_directory=tmp_path / "pi-audit",
        )

    if complete:
        head, traces, records = run()
        assert head.revision == 2 and len(traces) == 2
        assert all(record["phase"] == "closed" for record in records)
        assert [record["tool_attempts"] for record in records] == (
            [5, 6] if extra_tools else [3, 3]
        )
        assert "granted_artifacts" not in json.dumps(records)
        assert len(ledger.snapshot()["calls"]) == 3
    else:
        with pytest.raises(ValueError, match="interpreted"):
            run()
        assert (
            ResearchJournal(tmp_path / "research-rounds.json").public_records()[0]["phase"]
            == "incomplete"
        )
        assert len(ledger.snapshot()["calls"]) == 2
    assert all(session.closed for session in sessions)
    checkpoints = list((tmp_path / "agent-audit").glob("round-*/trajectory/workflow-step-*.json"))
    assert len(checkpoints) == len(sessions)
    for checkpoint in checkpoints:
        saved = json.loads(checkpoint.read_text())["agent_trajectory"]
        assert "available reasoning" in json.dumps(saved)
        assert "generation_request" in json.dumps(saved)
        assert "response_manifest_artifact_id" in json.dumps(saved)
        assert "0.123456789" in json.dumps(saved)
