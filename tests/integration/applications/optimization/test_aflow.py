from __future__ import annotations

import asyncio
import json
import os
import types
from pathlib import Path

import pytest
from alphahebe.optimization.lifecycle import (
    ArtifactVersion,
    ExecutionEvidence,
    TrialBudget,
    WorkflowOptimizationController,
)
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLM
from alphahebe.optimization.methods.text.aflow import AFlowAdapterError, BoundedExperienceUtils
from alphahebe.optimization.methods.text.aflow.contracts import AFlowTrialResult
from alphahebe.optimization.methods.text.aflow.optimizer import AFlowWorkflowOptimizer
from alphahebe.optimization.methods.text.aflow.search import (
    _load_search_result,
    run_aflow_search,
)
from alphahebe.optimization.methods.text.aflow.upstream import (
    AFlowUpstream,
    run_official_optimizer,
)

from alphaapollo.integrations.hebe.adapters.workflow import WorkflowArtifactAdapter
from alphaapollo.integrations.hebe.adapters.workflow.mutation import (
    WorkflowMutationPolicy,
    validate_workflow_candidate,
)
from alphaapollo.integrations.hebe.adapters.workflow.serialization import workflow_to_json
from alphaapollo.workflows.config import ConfigError, parse_run_config

_OFFICIAL_AFLOW_SOURCE_DIGEST = "bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009"


class _StaticLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def propose(self, messages):  # noqa: ANN001, ANN201 - MessageLLM protocol fixture
        self.prompts.append(messages[-1]["content"])
        return self.response


def _config(tmp_path: Path):  # noqa: ANN202 - compact integration fixture
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "toy-workflow",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "Solve.",
                        "tools": [],
                    },
                    {
                        "id": "reviewer",
                        "target": "solver",
                        "system_prompt": "Review.",
                        "tools": [],
                    },
                ],
                "steps": [
                    {"id": "solve", "kind": "agent", "role": "solver"},
                    {"id": "final", "kind": "agent", "role": "reviewer", "output": True},
                ],
                "entry_step": "solve",
                "transitions": [{"source": "solve", "target": "final"}],
            },
            "dataset": {"path": "tasks.jsonl"},
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {
                            "type": "openai_compatible",
                            "options": {
                                "base_url": "http://localhost/v1",
                                "api_key": "test",
                            },
                        },
                        "model": "test-model",
                    },
                }
            },
            "verifiers": {},
            "environment": {
                "type": "default",
                "options": {
                    "max_steps": 8,
                    "max_tool_calls": 4,
                    "tool_timeout_s": 30,
                    "execution_mode": "isolated",
                    "feedback_mode": "differentiated",
                    "enable_python_code": False,
                },
            },
            "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


def _candidate_xml(config) -> str:  # noqa: ANN001
    raw = json.loads(workflow_to_json(config.workflow))
    raw["steps"].append(
        {
            "id": "review",
            "kind": "agent",
            "role": "reviewer",
            "input_template": "Review the complete upstream result.\n\n{previous_output}",
            "candidate_from": None,
            "output": False,
        }
    )
    raw["transitions"] = [
        {"source": "solve", "target": "review", "condition": "always", "max_iterations": None},
        {"source": "review", "target": "final", "condition": "always", "max_iterations": None},
    ]
    graph = json.dumps(raw, ensure_ascii=False)
    return (
        "<modification>Add one review step between solve and final.</modification>"
        f"<graph>{graph}</graph><prompt></prompt>"
    )


def _artifact_adapter(base, tmp_path: Path) -> WorkflowArtifactAdapter:  # noqa: ANN001
    return WorkflowArtifactAdapter(base)


def test_official_optimizer_controls_the_complete_workflow_search(tmp_path: Path) -> None:
    base = _config(tmp_path)
    upstream = _write_fake_aflow(tmp_path / "aflow")
    llm = _StaticLLM(_candidate_xml(base))
    assert isinstance(llm, MessageLLM)

    result = run_aflow_search(
        base,
        lambda config, candidate_id: AFlowTrialResult(
            candidate_id=candidate_id,
            proposal_label=candidate_id,
            score=float(len(config.workflow.steps)),
            avg_cost=0.25,
            total_cost=0.25 * len(config.workflow.steps),
        ),
        artifact_adapter=_artifact_adapter(base, tmp_path),
        aflow_root=upstream,
        optimizer_llm=llm,
        workspace=tmp_path / "search",
        rounds=1,
        validation_rounds=2,
    )

    official_root = tmp_path / "search" / "Workflow"
    assert (official_root / "official-optimize-called").read_text() == "Graph"
    assert result.initial_score == 2.0
    assert result.best_score == 3.0
    assert len(result.upstream_digest) == 64
    assert [step.id for step in result.best_candidate.workflow.steps] == [
        "solve",
        "final",
        "review",
    ]
    assert result.records[-1].scores == (3.0, 3.0)
    assert result.records[-1].trial_ids == (
        "aflow-round-000002-repeat-001",
        "aflow-round-000002-repeat-002",
    )
    assert result.records[-1].avg_cost == 0.25
    assert result.records[-1].total_cost == 1.5
    assert "complete AlphaApollo WorkflowConfig" in llm.prompts[0]


def test_pinned_official_aflow_checkout_smoke(tmp_path: Path) -> None:
    root = os.environ.get("ALPHAHEBE_AFLOW_ROOT")
    if root is None:
        pytest.skip("set ALPHAHEBE_AFLOW_ROOT to the pinned official AFlow checkout")

    base = _config(tmp_path)
    llm = _StaticLLM(_candidate_xml(base))
    result = run_aflow_search(
        base,
        lambda config, candidate_id: AFlowTrialResult(
            candidate_id=candidate_id,
            proposal_label=candidate_id,
            score=float(len(config.workflow.steps)),
            avg_cost=0.25,
            total_cost=0.25 * len(config.workflow.steps),
        ),
        artifact_adapter=_artifact_adapter(base, tmp_path),
        aflow_root=root,
        optimizer_llm=llm,
        workspace=tmp_path / "official-search",
        rounds=1,
        validation_rounds=1,
    )

    assert result.upstream_digest == _OFFICIAL_AFLOW_SOURCE_DIGEST
    assert result.initial_score == 2.0
    assert result.best_score == 3.0
    assert len(result.records) == 2
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_official_optimizer_closes_created_loops_and_restores_previous_loop(fail: bool) -> None:
    module = types.ModuleType("fake_aflow_optimizer")
    module.asyncio = asyncio

    class Optimizer:
        def __init__(self) -> None:
            self.loops: list[asyncio.AbstractEventLoop] = []

        def optimize(self, mode: str) -> None:
            assert mode == "Graph"
            for _ in range(2):
                loop = module.asyncio.new_event_loop()
                module.asyncio.set_event_loop(loop)
                loop.run_until_complete(module.asyncio.sleep(0))
                self.loops.append(loop)
            if fail:
                raise RuntimeError("upstream failure")

    upstream = AFlowUpstream(module, Optimizer, object, Exception, "a" * 64)
    optimizer = Optimizer()
    previous_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(previous_loop)
    try:
        if fail:
            with pytest.raises(RuntimeError, match="upstream failure"):
                run_official_optimizer(upstream, optimizer, "Graph")
        else:
            run_official_optimizer(upstream, optimizer, "Graph")

        assert asyncio.get_event_loop() is previous_loop
        assert all(loop.is_closed() for loop in optimizer.loops)
    finally:
        asyncio.set_event_loop(None)
        previous_loop.close()


def test_official_aflow_runs_through_the_shared_controller_and_final_gate(tmp_path: Path) -> None:
    incumbent = _config(tmp_path)
    upstream = _write_fake_aflow(tmp_path / "aflow")
    optimizer = AFlowWorkflowOptimizer(
        artifact_adapter=_artifact_adapter(incumbent, tmp_path),
        aflow_root=upstream,
        optimizer_llm=_StaticLLM(_candidate_xml(incumbent)),
        workspace=tmp_path / "search",
        rounds=1,
        validation_rounds=1,
    )

    class Adapter:
        def __init__(self) -> None:
            digest = WorkflowArtifactAdapter.candidate_digest(incumbent)
            self.seed = ArtifactVersion("seed", None, "artifact://seed", digest)
            self.configs = {self.seed.artifact_ref: incumbent}
            self.materialized: list[str] = []
            self.evaluated: list[str] = []

        def read_config(self, version):  # noqa: ANN001, ANN201
            return self.configs[version.artifact_ref]

        @staticmethod
        def candidate_digest(candidate):  # noqa: ANN001, ANN205
            return WorkflowArtifactAdapter.candidate_digest(candidate)

        @staticmethod
        def validate_candidate(incumbent, candidate, mutation_policy):  # noqa: ANN001, ANN205
            validate_workflow_candidate(incumbent, candidate, mutation_policy)

        def materialize_workflow(self, parent, candidate, candidate_id):  # noqa: ANN001, ANN201
            self.materialized.append(candidate_id)
            version = ArtifactVersion(
                f"version-{candidate_id}",
                parent.version_id,
                f"artifact://{candidate_id}",
                WorkflowArtifactAdapter.candidate_digest(candidate),
            )
            self.configs[version.artifact_ref] = candidate
            return version

        def collect(self, version, candidate_id):  # noqa: ANN001, ANN201
            self.evaluated.append(candidate_id)
            config = self.read_config(version)
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=version.artifact_digest,
                score=float(len(config.workflow.steps)),
            )

    adapter = Adapter()
    controller = WorkflowOptimizationController(
        optimizer,
        adapter,
        budget=TrialBudget(2),
        mutation_policy=WorkflowMutationPolicy(
            frozenset({"workflow.steps", "workflow.transitions"})
        ),
        search_collector=adapter,
        promotion_collector=adapter,
    )

    result = controller.run(adapter.seed)

    assert result.promoted is True
    assert result.reason == "higher_promotion_score"
    assert result.method_id == "aflow"
    assert result.trial_count == 2
    assert result.proposal is not None
    assert [step.id for step in result.proposal.candidate_config.workflow.steps] == [
        "solve",
        "final",
        "review",
    ]
    assert adapter.materialized == [
        "trial-000001-aflow-round-000001-repeat-001",
        "trial-000002-aflow-round-000002-repeat-001",
        "candidate",
    ]
    assert adapter.evaluated == [
        "trial-000001-aflow-round-000001-repeat-001",
        "trial-000002-aflow-round-000002-repeat-001",
        "incumbent",
        "candidate",
    ]


def test_invalid_complete_workflow_fails_before_evaluation(tmp_path: Path) -> None:
    base = _config(tmp_path)
    upstream = _write_fake_aflow(tmp_path / "aflow")
    raw = json.loads(workflow_to_json(base.workflow))
    raw["roles"][0]["tools"] = ["python"]
    llm = _StaticLLM(
        "<modification>Change tools.</modification>"
        f"<graph>{json.dumps(raw)}</graph><prompt></prompt>"
    )
    evaluated: list[int] = []

    def evaluator(config, candidate_id):  # noqa: ANN001, ANN202
        assert candidate_id.startswith("aflow-round-")
        evaluated.append(len(config.workflow.steps))
        return AFlowTrialResult(candidate_id, candidate_id, 1.0)

    with pytest.raises(ConfigError, match="fixed role fields"):
        run_aflow_search(
            base,
            evaluator,
            artifact_adapter=_artifact_adapter(base, tmp_path),
            aflow_root=upstream,
            optimizer_llm=llm,
            workspace=tmp_path / "search",
            rounds=1,
        )

    assert evaluated == [2]


def test_incompatible_upstream_checkout_fails_closed(tmp_path: Path) -> None:
    base = _config(tmp_path)
    with pytest.raises(AFlowAdapterError, match="has no scripts directory"):
        run_aflow_search(
            base,
            lambda _config, candidate_id: AFlowTrialResult(
                candidate_id,
                candidate_id,
                1.0,
            ),
            artifact_adapter=_artifact_adapter(base, tmp_path),
            aflow_root=tmp_path / "not-aflow",
            optimizer_llm=_StaticLLM(""),
            workspace=tmp_path / "search",
            rounds=1,
        )


def test_duplicate_proposal_regeneration_is_bounded() -> None:
    class RejectAll:
        @staticmethod
        def check_modification(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN205
            return False

    experience = BoundedExperienceUtils(RejectAll(), proposal_attempt_limit=2)

    assert experience.check_modification({}, "same", 1) is False
    with pytest.raises(AFlowAdapterError, match="exhausted 2"):
        experience.check_modification({}, "same", 1)


@pytest.mark.parametrize(
    "row_update",
    [
        {"round": True},
        {"round": 1.5},
        {"score": "1.0"},
        {"avg_cost": -0.1},
    ],
)
def test_search_result_rejects_malformed_durable_rows(
    tmp_path: Path,
    row_update: dict[str, object],
) -> None:
    base = _config(tmp_path)
    workflows = tmp_path / "workflows"
    round_dir = workflows / "round_1"
    round_dir.mkdir(parents=True)
    (round_dir / "artifact.txt").write_text("{}", encoding="utf-8")
    row = {
        "round": 1,
        "score": 1.0,
        "avg_cost": 0.0,
        "total_cost": 0.0,
        "candidate_id": "trial-1",
    }
    row.update(row_update)
    (workflows / "results.json").write_text(json.dumps([row]), encoding="utf-8")

    class GraphUtils:
        workflows_path = workflows

        @staticmethod
        def load_graph(round_index, workflows_path):  # noqa: ANN001, ANN205
            assert round_index == 1
            assert workflows_path == workflows
            return base

    with pytest.raises(AFlowAdapterError, match="result row 0"):
        _load_search_result(GraphUtils(), _artifact_adapter(base, tmp_path), 1, "a" * 64)


def test_search_result_rejects_non_boolean_acceptance_evidence(tmp_path: Path) -> None:
    base = _config(tmp_path)
    workflows = tmp_path / "workflows"
    for round_index in (1, 2):
        round_dir = workflows / f"round_{round_index}"
        round_dir.mkdir(parents=True)
        (round_dir / "artifact.txt").write_text("{}", encoding="utf-8")
    (workflows / "round_2" / "experience.json").write_text(
        json.dumps({"succeed": "false"}),
        encoding="utf-8",
    )
    rows = [
        {
            "round": round_index,
            "score": float(round_index),
            "candidate_id": f"trial-{round_index}",
        }
        for round_index in (1, 2)
    ]
    (workflows / "results.json").write_text(json.dumps(rows), encoding="utf-8")

    class GraphUtils:
        workflows_path = workflows

        @staticmethod
        def load_graph(_round_index, _workflows_path):  # noqa: ANN001, ANN205
            return base

    with pytest.raises(AFlowAdapterError, match="non-boolean succeed"):
        _load_search_result(GraphUtils(), _artifact_adapter(base, tmp_path), 1, "a" * 64)


def _write_fake_aflow(root: Path) -> Path:
    files = {
        "scripts/__init__.py": "",
        "scripts/optimizer_utils/__init__.py": "",
        "scripts/formatter.py": _FORMATTER,
        "scripts/optimizer_utils/graph_utils.py": _GRAPH_UTILS,
        "scripts/optimizer_utils/data_utils.py": _DATA_UTILS,
        "scripts/optimizer_utils/experience_utils.py": _EXPERIENCE_UTILS,
        "scripts/optimizer_utils/convergence_utils.py": _CONVERGENCE_UTILS,
        "scripts/optimizer.py": _OPTIMIZER,
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


_FORMATTER = r"""
import re

class FormatError(Exception):
    pass

class XmlFormatter:
    @classmethod
    def from_model(cls, model):
        return cls()

    def prepare_prompt(self, prompt):
        return prompt

    def validate_response(self, response):
        fields = {
            name: value.strip()
            for name, value in re.findall(r"<(\w+)>(.*?)</\1>", response, re.S)
        }
        return ({"modification", "graph", "prompt"} <= set(fields), fields)

    def format_error_message(self):
        return "invalid XML"
"""

_GRAPH_UTILS = r"""
from pathlib import Path

class GraphUtils:
    def __init__(self, root_path):
        self.root_path = root_path

    def create_graph_optimize_prompt(
        self, experience, score, graph, prompt, operator_description, type, log_data
    ):
        return (
            f"score={score}\ngraph={graph}\noperators={operator_description}"
            f"\nexperience={experience}\nlog={log_data}"
        )
"""

_DATA_UTILS = r"""
import json
from pathlib import Path

class DataUtils:
    def __init__(self, root_path):
        self.root_path = Path(root_path)

    def load_results(self, path):
        target = Path(path) / "results.json"
        return json.loads(target.read_text()) if target.exists() else []

    def get_top_rounds(self, sample):
        rows = self.load_results(self.root_path / "workflows")
        scores = {}
        for row in rows:
            scores.setdefault(row["round"], []).append(row["score"])
        return [
            {"round": round_index, "score": sum(values) / len(values)}
            for round_index, values in sorted(
                scores.items(), key=lambda item: -sum(item[1]) / len(item[1])
            )
        ][:sample]

    def select_round(self, rows):
        return rows[0]

    def load_log(self, round_index):
        return ""

    def create_result_data(self, round, score, avg_cost, total_cost):
        return {"round": round, "score": score, "avg_cost": avg_cost, "total_cost": total_cost}

    def get_results_file_path(self, graph_path):
        return str(Path(graph_path) / "results.json")

    def save_results(self, path, data):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data))
"""

_EXPERIENCE_UTILS = r"""
import json
from pathlib import Path

class ExperienceUtils:
    def __init__(self, root_path):
        self.root_path = Path(root_path)

    def load_experience(self):
        return {}

    def format_experience(self, processed, round_index):
        return "No experience."

    def check_modification(self, processed, modification, round_index):
        return True

    def create_experience_data(self, sample, modification):
        return {
            "father node": sample["round"],
            "modification": modification,
            "before": sample["score"],
        }

    def update_experience(self, directory, experience, score):
        experience.update({"after": score, "succeed": score > experience["before"]})
        Path(directory, "experience.json").write_text(json.dumps(experience))
"""

_CONVERGENCE_UTILS = r"""
class ConvergenceUtils:
    def __init__(self, root_path):
        self.root_path = root_path

    def check_convergence(self, top_k=3):
        return False, None, None

    def print_results(self):
        pass
"""

_OPTIMIZER = r"""
import asyncio
from pathlib import Path
from pydantic import BaseModel
from scripts.formatter import XmlFormatter
from scripts.optimizer_utils.graph_utils import GraphUtils
from scripts.optimizer_utils.data_utils import DataUtils
from scripts.optimizer_utils.experience_utils import ExperienceUtils
from scripts.optimizer_utils.convergence_utils import ConvergenceUtils

def create_llm_instance(config):
    raise AssertionError("AlphaApollo must inject its optimizer LLM")

class GraphOptimize(BaseModel):
    modification: str = ""
    graph: str = ""
    prompt: str = ""

class Optimizer:
    def __init__(self, dataset, question_type, opt_llm_config, exec_llm_config, operators, sample,
                 check_convergence=False, optimized_path=None, initial_round=1, max_rounds=20,
                 validation_rounds=5):
        self.optimize_llm = create_llm_instance(opt_llm_config)
        self.execute_llm_config = exec_llm_config
        self.dataset = dataset
        self.type = question_type
        self.operators = operators
        self.sample = sample
        self.check_convergence = check_convergence
        self.root_path = f"{optimized_path}/{dataset}"
        self.round = initial_round
        self.max_rounds = max_rounds
        self.validation_rounds = validation_rounds
        self.graph_utils = GraphUtils(self.root_path)
        self.data_utils = DataUtils(self.root_path)
        self.experience_utils = ExperienceUtils(self.root_path)
        self.convergence_utils = ConvergenceUtils(self.root_path)

    def optimize(self, mode="Graph"):
        Path(self.root_path).mkdir(parents=True, exist_ok=True)
        Path(self.root_path, "official-optimize-called").write_text(mode)
        for _ in range(self.max_rounds):
            asyncio.run(self._optimize_graph())
            self.round += 1

    async def _optimize_graph(self):
        graph_path = f"{self.root_path}/workflows"
        data = self.data_utils.load_results(graph_path)
        if self.round == 1:
            directory = self.graph_utils.create_round_directory(graph_path, self.round)
            self.graph = self.graph_utils.load_graph(self.round, graph_path)
            await self.evaluation_utils.evaluate_graph(
                self, directory, self.validation_rounds, data, initial=True
            )
        directory = self.graph_utils.create_round_directory(graph_path, self.round + 1)
        sample = self.data_utils.select_round(self.data_utils.get_top_rounds(self.sample))
        prompt_text, graph_text = self.graph_utils.read_graph_files(sample["round"], graph_path)
        graph = self.graph_utils.extract_solve_graph(graph_text)
        processed = self.experience_utils.load_experience()
        experience = self.experience_utils.format_experience(processed, sample["round"])
        operator_description = self.graph_utils.load_operators_description(self.operators)
        log_data = self.data_utils.load_log(sample["round"])
        prompt = self.graph_utils.create_graph_optimize_prompt(
            experience, sample["score"], graph[0], prompt_text, operator_description,
            self.type, log_data
        )
        response = await self.optimize_llm.call_with_format(
            prompt, XmlFormatter.from_model(GraphOptimize)
        )
        assert self.experience_utils.check_modification(
            processed, response["modification"], sample["round"]
        )
        self.graph_utils.write_graph_files(directory, response, self.round + 1, self.dataset)
        experience = self.experience_utils.create_experience_data(sample, response["modification"])
        self.graph = self.graph_utils.load_graph(self.round + 1, graph_path)
        score = await self.evaluation_utils.evaluate_graph(
            self, directory, self.validation_rounds, data, initial=False
        )
        self.experience_utils.update_experience(directory, experience, score)
"""
