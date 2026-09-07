"""Public imports retain one identity after the controller implementation moves."""

from alphaapollo.reasoning import robotics
from alphaapollo.reasoning.robotics import controller
from alphaapollo.reasoning.robotics._controller import contracts, runner


def test_controller_facade_reexports_the_original_public_surface() -> None:
    names = {
        "ActionEvidence",
        "ActionAttemptEvidence",
        "ActionPhase",
        "DriverCallEvidence",
        "DriverAttemptEvidence",
        "DriverDecision",
        "DriverRequest",
        "DriverStopReason",
        "EpisodeFailureStage",
        "EpisodeOutcome",
        "EpisodeResult",
        "EpisodeSpec",
        "EpisodeValidity",
        "InteractiveRoboticsEvaluationMethod",
        "RoboticsEvaluationMethod",
        "run_robot_episode",
    }
    assert set(controller.__all__) == names
    for name in names:
        implementation = runner if name == "run_robot_episode" else contracts
        assert getattr(controller, name) is getattr(implementation, name)
        assert getattr(robotics, name) is getattr(controller, name)
    assert controller.DriverCallEvidence is controller.DriverAttemptEvidence
