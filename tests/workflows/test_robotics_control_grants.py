"""Direct-control feedback is an explicit task grant in generic workflows."""

import json

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.workflows._robotics.environment import _robotics_environment
from tests.workflows.test_robotics import _robot_task, _robotics_options


@pytest.mark.parametrize("granted,measured", [(False, False), (False, True), (True, True)])
def test_direct_control_catalog_and_feedback_require_explicit_grant(granted, measured):
    options = _robotics_options()
    if measured:
        options["backend"]["options"]["initial_observation"]["state"] = {
            "robot0_eef_pos": [0.1, 0.2, 0.3],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        }
    task = _robot_task(tools=("vla_act", "control_arm") if granted else ("vla_act",))
    environment = _robotics_environment(task, options)
    try:
        assert ("control_arm" in {spec.tool_id for spec in environment.tool_specs()}) is granted
        initial = environment.init(
            EnvironmentContext(
                session_id="direct-grant",
                actor="solver",
                task_id=task.task_id,
                user_prompt=task.prompt,
                task_payload=task.task_payload,
            )
        )
        payload = json.loads(initial.observation.split("\n\n", 1)[1])
        assert ("proprio" in payload["observation"]) is granted
        if granted:
            assert payload["observation"]["proprio"]["end_effector_position_m"] == [0.1, 0.2, 0.3]
            assert payload["observation"]["proprio"]["end_effector_quaternion_xyzw"] == [
                0.0,
                0.0,
                0.0,
                1.0,
            ]
            assert payload["remaining_steps"] == 4
    finally:
        environment.close()


def test_explicit_direct_control_still_refuses_missing_measured_pose():
    task = _robot_task(tools=("vla_act", "control_arm"))
    environment = _robotics_environment(task, _robotics_options())
    try:
        with pytest.raises(ValueError, match="control_arm requires measured EEF"):
            environment.init(
                EnvironmentContext(
                    session_id="missing-direct-pose",
                    actor="solver",
                    task_id=task.task_id,
                    user_prompt=task.prompt,
                    task_payload=task.task_payload,
                )
            )
    finally:
        environment.close()
