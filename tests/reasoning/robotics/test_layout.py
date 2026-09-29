from __future__ import annotations

from importlib import import_module
from pathlib import Path

import alphaapollo.common.execution.robotics as common_robotics
import alphaapollo.workflows.robotics as workflow_robotics
import alphaapollo.workflows.run as workflow_run
from alphaapollo.reasoning import robotics
from alphaapollo.reasoning.robotics.methods import agentic

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_COMMON = _PROJECT_ROOT / "alphaapollo" / "common" / "execution" / "robotics"
_REASONING = _PROJECT_ROOT / "alphaapollo" / "reasoning" / "robotics"


def test_robotics_evaluation_modules_have_one_reasoning_owner() -> None:
    expected = {
        "controller.py",
        "evaluator.py",
        "interaction.py",
        "manifests.py",
        "metrics.py",
        "planning.py",
        "profile.py",
    }

    assert expected <= {path.name for path in _REASONING.glob("*.py")}
    assert {"agentic.py", "direct.py"} <= {
        path.name for path in (_REASONING / "methods").glob("*.py")
    }
    assert not {"agentic.py", "direct.py", "evidence.py"} & {
        path.name for path in _REASONING.glob("*.py")
    }
    assert not tuple((_COMMON / "drivers").glob("*.py"))
    assert not (_COMMON / "evaluation_episode.py").exists()
    assert not (_COMMON / "interaction.py").exists()


def test_common_facade_does_not_reexport_evaluation_policy() -> None:
    forbidden = {
        "AgenticEvaluationMethod",
        "DirectEvaluationMethod",
        "EpisodeInteraction",
        "EpisodeSpec",
        "RoboticsEvaluator",
        "run_robot_episode",
    }

    assert forbidden.isdisjoint(common_robotics.__all__)
    assert all(hasattr(robotics, name) for name in forbidden)


def test_run_module_reexports_the_workflow_robotics_composition_entrypoints() -> None:
    assert workflow_run.build_robotics_episode_plan is workflow_robotics.build_robotics_episode_plan
    assert workflow_run.run_robotics_evaluation is workflow_robotics.run_robotics_evaluation


def test_agentic_facade_reexports_split_implementations() -> None:
    owners = {
        "grants": ("EVALUATION_TOOL_IDS", "validate_evaluation_tool_ids"),
        "outcome": ("AgenticRunFailure", "AgenticRunOutcome"),
        "runner": ("AgenticEvaluationMethod", "RuntimeAgentEpisodeRunner"),
        "vla_provider": ("AgenticVLAProvider",),
        "workflow_session": ("WorkflowEpisodeSession",),
    }
    for module_name, names in owners.items():
        implementation = import_module(
            f"alphaapollo.reasoning.robotics.methods._agentic.{module_name}"
        )
        for name in names:
            assert getattr(agentic, name) is getattr(implementation, name), name

    assert robotics.WorkflowEpisodeSession is agentic.WorkflowEpisodeSession
    methods = import_module("alphaapollo.reasoning.robotics.methods")
    assert methods.WorkflowEpisodeSession is agentic.WorkflowEpisodeSession
