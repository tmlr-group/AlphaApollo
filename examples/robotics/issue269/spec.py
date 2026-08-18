"""Immutable experiment contract for the Issue 269 LIBERO-Pro comparison."""

from __future__ import annotations

from dataclasses import dataclass

DATASET_SCHEMA_VERSION = 1
DATASET_NAME = "issue269_libero_demo"
DATASET_VERSION = "v1"
PACKAGE_DISTRIBUTION = "rpent-liberopro"
PACKAGE_VERSION = "0.1.1"
ENVIRONMENT_VERSION = f"{PACKAGE_DISTRIBUTION}=={PACKAGE_VERSION}"
ALLOWED_SUITES = ("libero_goal_swap", "libero_goal_task", "libero_10_swap")
CASE_ORDER = ("C1", "C2", "C3", "C4")
SUITE_MAX_EPISODE_STEPS = {
    "libero_goal_swap": 300,
    "libero_goal_task": 300,
    "libero_10_swap": 520,
}
MAX_EPISODE_STEPS = max(SUITE_MAX_EPISODE_STEPS.values())
EVALUATION_SEED = 20260811
PI05_MODEL = "RLinf-Pi05-LIBERO-130-fullshot-SFT"
PI05_CHECKPOINT_REVISION = "6222623f635769bfc73c9472e29fab9b7fd8e027"
PI05_TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
PI05_RUNTIME = "rlinf-openpi==0.1.1"
PI05_CHUNK_SIZE = 5
PI05_FLOW_STEPS = 5
AGENT_MODEL = "gpt-5.5"
AGENT_REASONING_EFFORT = "low"
AGENT_TOOL_GRANT = ("vla_act",)


@dataclass(frozen=True, slots=True)
class PreparedCase:
    case_id: str
    suite: str
    task_index: int
    initial_state_index: int
    task_name: str
    instruction: str
    bddl_sha256: str
    init_states_sha256: str
    selected_state_sha256: str
    max_episode_steps: int


CASES = (
    PreparedCase(
        case_id="C1",
        suite="libero_goal_swap",
        task_index=6,
        initial_state_index=2,
        task_name="put_the_cream_cheese_in_the_bowl",
        instruction="Put the cream cheese on the bowl",
        bddl_sha256="53ab183c49350548625456d23574023165616a38bc06baf03403112eb47118fd",
        init_states_sha256="99ed286464b1f7c8f852a2e3fe6d4d692a7a44e50d2a5b08d721705c6e390f54",
        selected_state_sha256="1113d86bd89354e9e734a3ce52298f49460d8f7cb8bece2068be037c32243270",
        max_episode_steps=SUITE_MAX_EPISODE_STEPS["libero_goal_swap"],
    ),
    PreparedCase(
        case_id="C2",
        suite="libero_goal_task",
        task_index=3,
        initial_state_index=1,
        task_name="open_the_top_drawer_and_put_the_bowl_inside",
        instruction="Open the top layer of the drawer and put the cream cheese inside",
        bddl_sha256="468fc65a5aa7e63cc829efb9f7970cadbfc39bfe5695930c5e1d252f05ed5078",
        init_states_sha256="74b021b8965a24e7cda501c236683f862853ca4fe883621328156c78ad5414c0",
        selected_state_sha256="69b007b9932659c0c87f580c08dad2f18b9833660faa46de3cb86a68cceb93ea",
        max_episode_steps=SUITE_MAX_EPISODE_STEPS["libero_goal_task"],
    ),
    PreparedCase(
        case_id="C3",
        suite="libero_goal_task",
        task_index=6,
        initial_state_index=1,
        task_name="put_the_cream_cheese_in_the_bowl",
        instruction="put the wine bottle in the bowl",
        bddl_sha256="6b1313fed55a99f993f2a8c158b7dcf23fc1359ef54977e21516c479d187e36a",
        init_states_sha256="8beb8a6afa57c15148a5758565a5070ce1370424572a42081b6fc561be5417ee",
        selected_state_sha256="8588c647ea7df813acd7b511778a1adf3de61259c609f56efe4192e3aa3b5711",
        max_episode_steps=SUITE_MAX_EPISODE_STEPS["libero_goal_task"],
    ),
    PreparedCase(
        case_id="C4",
        suite="libero_10_swap",
        task_index=6,
        initial_state_index=1,
        task_name=(
            "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_"
            "chocolate_pudding_to_the_right_of_the_plate"
        ),
        instruction=(
            "put the white mug on the plate and put the chocolate pudding to the right of the plate"
        ),
        bddl_sha256="7a34660733f6e7e2db3e84c78b7fe4d1d0b1003b19ccf38da265ccb3170dd796",
        init_states_sha256="9c08e6b17852a2a0a11e7a5de82e6a7faac70574808b94d2d65d0484d89db0c6",
        selected_state_sha256="970cf4c0646b4270368649a68218b45e627c3eb828ed64d4ba4a9fd7a783e181",
        max_episode_steps=SUITE_MAX_EPISODE_STEPS["libero_10_swap"],
    ),
)

CASES_BY_ID = {case.case_id: case for case in CASES}
