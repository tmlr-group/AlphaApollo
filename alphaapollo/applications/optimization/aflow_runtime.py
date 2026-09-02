"""Inject AlphaApollo Workflow I/O into the upstream AFlow controller."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from alphaapollo.applications.optimization.aflow_contracts import WorkflowEvaluation
from alphaapollo.applications.optimization.aflow_serialization import (
    materialize_workflow_candidate,
    workflow_to_json,
)
from alphaapollo.workflows.config import RunConfig, config_digest, parse_workflow_config
from alphaapollo.workflows.resources import validate_composition_config
from alphaloop.optimizers.aflow import AFlowAdapterError

AFlowTrialProjection = Callable[[RunConfig, str], WorkflowEvaluation]


class ApolloWorkflowGraphUtils:
    """AFlow GraphUtils contract backed by complete Apollo Workflow JSON."""

    def __init__(
        self,
        root_path: str | Path,
        fixture: RunConfig,
        upstream_graph_utils,
    ) -> None:  # noqa: ANN001
        self.root_path = Path(root_path)
        self._fixture = fixture
        self._upstream = upstream_graph_utils
        self._selected_parent_round: int | None = None

    @property
    def workflows_path(self) -> Path:
        return self.root_path / "workflows"

    def bootstrap(self, initial_round: int) -> None:
        """Materialize the incumbent as AFlow's first complete search node."""

        if initial_round != 1:
            target = self.workflows_path / f"round_{initial_round}" / "workflow.json"
            if not target.is_file():
                raise AFlowAdapterError(
                    f"resume round {initial_round} has no complete Apollo Workflow: {target}"
                )
            return
        target = self.workflows_path / "round_1"
        result_path = self.workflows_path / "results.json"
        if result_path.exists() or (target / "workflow.json").exists():
            raise AFlowAdapterError(
                f"AFlow workspace already contains a run; use a new workspace: {self.root_path}"
            )
        target.mkdir(parents=True, exist_ok=True)
        self._write_workflow(target, self._fixture)
        (target / "modification.txt").write_text("Initial Apollo Workflow", encoding="utf-8")

    def create_round_directory(self, graph_path: str | Path, round_number: int) -> str:
        directory = Path(graph_path) / f"round_{round_number}"
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory)

    def load_graph(self, round_number: int, workflows_path: str | Path) -> RunConfig:
        source = Path(workflows_path) / f"round_{round_number}" / "workflow.json"
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AFlowAdapterError(
                f"could not load Apollo Workflow round {round_number}: {exc}"
            ) from exc
        workflow = parse_workflow_config(raw)
        config = replace(self._fixture, workflow=workflow)
        validate_composition_config(config)
        return config

    def read_graph_files(self, round_number: int, workflows_path: str | Path) -> tuple[str, str]:
        self._selected_parent_round = round_number
        config = self.load_graph(round_number, workflows_path)
        return "", workflow_to_json(config.workflow)

    @staticmethod
    def extract_solve_graph(graph_load: str) -> list[str]:
        return [graph_load]

    @staticmethod
    def load_operators_description(_operators: list[str]) -> str:
        return (
            "ApolloWorkflow: return one complete AlphaApollo WorkflowConfig JSON object. "
            "You may make one prompt, topology, transition/retry, or ensemble modification. "
            "Every step must reference a declared role; every non-output step must route to "
            "another step; exactly one reachable output step must be terminal."
        )

    def create_graph_optimize_prompt(
        self,
        experience: str,
        score: float,
        graph: str,
        prompt: str,
        operator_description: str,
        type: str,
        log_data: str,
    ) -> str:
        upstream = self._upstream.create_graph_optimize_prompt(
            experience,
            score,
            graph,
            prompt,
            operator_description,
            type,
            log_data,
        )
        return upstream + (
            "\n\n# AlphaApollo representation contract\n"
            "The <graph> field must be one complete AlphaApollo WorkflowConfig JSON object, "
            "not Python and not a patch. Preserve version and name. Return every role, step, "
            "transition, entry_step, and ensemble setting required by the child Workflow. "
            "Where the upstream prompt mentions Python code, imports, prompt_custom, or lines "
            "of code, treat those as representation-specific examples superseded by this JSON "
            "contract. Step input_template values may use the placeholders already accepted "
            "by the supplied parent Workflow. "
            "Make exactly one semantic modification relative to the supplied parent. Preserve "
            "role identities and every role field except one selected system_prompt. Prompts "
            "are stored inside role.system_prompt or step.input_template, "
            "so emit an empty <prompt></prompt>. Do not modify resource targets, role model "
            "overrides, role input_template values, tool grants, prompt_ref identities, output "
            "formats, datasets, runtimes, "
            "verifiers, the Environment, evaluator, execution budget, or executable code."
        )

    def write_graph_files(
        self,
        directory: str | Path,
        response: Mapping[str, Any],
        round_number: int,
        _dataset: str,
    ) -> None:
        if self._selected_parent_round is None:
            raise AFlowAdapterError("AFlow wrote a child before selecting its parent")
        modification = response.get("modification")
        graph = response.get("graph")
        if not isinstance(modification, str) or not modification.strip():
            raise AFlowAdapterError("AFlow response has no non-empty modification")
        if not isinstance(graph, str) or not graph.strip():
            raise AFlowAdapterError("AFlow response has no complete Workflow graph")

        target = Path(directory)
        parent = self.load_graph(self._selected_parent_round, self.workflows_path)
        try:
            candidate, change = materialize_workflow_candidate(
                self._fixture,
                parent.workflow,
                graph,
            )
        except Exception as exc:
            target.mkdir(parents=True, exist_ok=True)
            (target / "error.json").write_text(
                json.dumps(
                    {
                        "error": f"{type(exc).__name__}: {exc}",
                        "parent_round": self._selected_parent_round,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            raise

        target.mkdir(parents=True, exist_ok=True)
        self._write_workflow(target, candidate)
        (target / "modification.txt").write_text(modification.strip(), encoding="utf-8")
        (target / "prompt.txt").write_text(str(response.get("prompt", "")), encoding="utf-8")
        (target / "parent.json").write_text(
            json.dumps(
                {
                    "round": self._selected_parent_round,
                    "digest": config_digest(parent),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (target / "change.json").write_text(
            json.dumps(asdict(change), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._selected_parent_round = None

    @staticmethod
    def _write_workflow(directory: Path, config: RunConfig) -> None:
        (directory / "workflow.json").write_text(
            workflow_to_json(config.workflow) + "\n",
            encoding="utf-8",
        )


class ApolloWorkflowEvaluationUtils:
    """Evaluate complete candidates while writing AFlow-compatible score evidence."""

    def __init__(self, evaluator: AFlowTrialProjection) -> None:
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        self._evaluator = evaluator

    async def evaluate_graph(
        self,
        optimizer,
        directory: str | Path,
        validation_n: int,
        data: list[dict[str, Any]],
        initial: bool = False,
    ) -> float:  # noqa: ANN001
        if isinstance(validation_n, bool) or not isinstance(validation_n, int) or validation_n <= 0:
            raise ValueError("validation_rounds must be a positive integer")
        round_index = optimizer.round if initial else optimizer.round + 1
        observations: list[WorkflowEvaluation] = []
        try:
            for repeat_index in range(validation_n):
                proposal_label = f"aflow-round-{round_index:06d}-repeat-{repeat_index + 1:03d}"
                observation = self._evaluator(optimizer.graph, proposal_label)
                if not isinstance(observation, WorkflowEvaluation):
                    raise TypeError("AFlow evaluator must return a WorkflowEvaluation")
                if observation.proposal_label != proposal_label:
                    raise ValueError("AFlow evaluator changed the optimizer trial label")
                observations.append(observation)
                row = optimizer.data_utils.create_result_data(
                    round_index,
                    observation.score,
                    observation.avg_cost,
                    observation.total_cost,
                )
                if not isinstance(row, dict):
                    raise TypeError("AFlow DataUtils.create_result_data() must return a dict")
                row["candidate_id"] = observation.candidate_id
                row["proposal_label"] = proposal_label
                data.append(row)
                result_path = optimizer.data_utils.get_results_file_path(
                    f"{optimizer.root_path}/workflows"
                )
                optimizer.data_utils.save_results(result_path, data)
        except Exception as exc:
            Path(directory, "evaluation-error.json").write_text(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2),
                encoding="utf-8",
            )
            raise

        Path(directory, "evaluation.json").write_text(
            json.dumps([asdict(item) for item in observations], indent=2),
            encoding="utf-8",
        )
        return sum(item.score for item in observations) / len(observations)

    async def evaluate_initial_round(self, optimizer, graph_path, directory, validation_n, data):  # noqa: ANN001, ANN201
        optimizer.graph = optimizer.graph_utils.load_graph(optimizer.round, graph_path)
        return await self.evaluate_graph(optimizer, directory, validation_n, data, initial=True)

    async def evaluate_graph_test(self, optimizer, directory, is_test=True):  # noqa: ANN001, ANN201, ARG002
        observation = self._evaluator(optimizer.graph, "aflow-test")
        if not isinstance(observation, WorkflowEvaluation):
            raise TypeError("AFlow evaluator must return a WorkflowEvaluation")
        return observation.score, observation.avg_cost, observation.total_cost


__all__ = [
    "ApolloWorkflowEvaluationUtils",
    "ApolloWorkflowGraphUtils",
    "AFlowTrialProjection",
]
