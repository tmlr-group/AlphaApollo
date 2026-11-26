"""RobotBackend over a serialized RoboDojo task stream, with no motion replay."""

from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    RobotEpisodeStatus,
    RobotResetResult,
    RobotTask,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
    PROTOCOL,
    ROBODOJO_REVISION,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_memory import (
    PROTOCOL as MEMORY_PROTOCOL,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_official import (
    PROTOCOL as OFFICIAL_PROTOCOL,
)

from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control
from alphaapollo.domains.robotics.runtime.backends.robodojo.observation import Observation
from alphaapollo.domains.robotics.runtime.backends.robodojo.rpc import _PROTOCOL_SHA256

# Diana's robodojo_fast10 and robodojo_fast5x50 PROTOCOLs, named here so older
# Diana installs still import. Fast10 and Fast50 require each case's exact layout.
FAST_PROTOCOL = "robodojo_fast10_v1"
FAST50_PROTOCOL = "robodojo_fast50_v1"
FAST_OFFICIAL_LOOP_PROTOCOL = "robodojo_fast5x50_officialloop_v1"


class RoboDojoBackend(Control, Observation):
    def __init__(
        self, *, client, artifact_store, expected_harness_revision=None, require_exact_layout=False
    ):
        if type(require_exact_layout) is not bool:
            raise TypeError("require_exact_layout must be a boolean")
        self._require_exact_layout = require_exact_layout
        self._expected_harness_revision = expected_harness_revision
        self._client = client
        self._store = artifact_store
        self._episode_id = None
        self._reset_attempted = False
        self._closed = False
        self._poisoned = False
        self._observation = None
        self._status = RobotEpisodeStatus(False, False, None, None, 0)
        self._finished = False
        self._gripper_command_protocol = None
        self._motion_reset_reference = None

    def _request(self, op, *, before_dispatch=None, **args):
        if self._closed or self._poisoned:
            raise RuntimeError("RoboDojo connection closed or uncertain; motion cannot be replayed")
        if before_dispatch is not None:
            before_dispatch()
        try:
            return self._client.request(op, **args)
        except BaseException:
            self._poisoned = True
            self._client.close()
            raise

    def _active_request(self, op, **args):
        if self._episode_id is None:
            raise RuntimeError("RoboDojo episode has not reset")
        return self._request(op, episode_id=self._episode_id, step_id=self.steps_used, **args)

    def next_episode(self, *, case_file, output):
        """Advance a finalized worker without carrying episode state forward."""
        if not self._finished:
            raise RuntimeError("RoboDojo episode must finish before advancing")
        reply = self._request("next_episode", case_file=str(case_file), output=str(output))
        if reply.get("ready") is not True:
            self._poisoned = True
            self._client.close()
            raise RuntimeError("RoboDojo worker did not prepare the next episode")
        self.__init__(
            client=self._client,
            artifact_store=self._store,
            expected_harness_revision=self._expected_harness_revision,
            require_exact_layout=self._require_exact_layout,
        )

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        if self._reset_attempted:
            raise RuntimeError(
                "RoboDojo episode already reset; finish and advance before another reset"
            )
        if task.benchmark != "robodojo" or task.environment_version != ROBODOJO_REVISION:
            raise ValueError("RoboDojo task must declare the pinned benchmark/environment revision")
        native_task = task.backend_metadata.get("native_task")
        if not isinstance(native_task, str) or not native_task.strip():
            raise ValueError("RoboDojo task.backend_metadata.native_task is required")
        self._reset_attempted = True
        try:
            meta = self._request("metadata")
            expected = {
                "simulator": "RoboDojo",
                "robot_adapter": "dual_arx_x5",
                "action_dim": 14,
                "action_horizon": 50,
                "frame": "environment_origin",
                "gripper_semantics": "continuous_0_closed_1_open",
                "task": native_task,
            }
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError("RoboDojo worker task/embodiment metadata does not match")
            evaluated = task.backend_metadata.get("protocol") in {
                PROTOCOL,
                MEMORY_PROTOCOL,
                OFFICIAL_PROTOCOL,
                FAST_PROTOCOL,
                FAST50_PROTOCOL,
                FAST_OFFICIAL_LOOP_PROTOCOL,
            }
            if self._expected_harness_revision is not None and (
                meta.get("harness_revision") != self._expected_harness_revision
                or meta.get("episode_lifecycle") != "task"
                or meta.get("capture_lifecycle") != "soft_reset_reuse_v1"
            ):
                raise ValueError(
                    "RoboDojo evaluation requires the Apollo harness worker; update worker_command"
                )
            if (
                evaluated
                and meta.get("max_episode_steps") != task.backend_metadata["max_episode_steps"]
            ):
                raise ValueError("RoboDojo native horizon differs from the prepared catalog")
            self._gripper_command_protocol = meta.get("gripper_command_protocol")
            reply = self._request(
                "reset",
                seed=context.initial_state_index,
            )
            self._episode_id = reply["episode_id"]
            if (
                not isinstance(self._episode_id, str)
                or not self._episode_id
                or reply["step_id"] != 0
            ):
                raise ValueError("Invalid RoboDojo reset identity")
            reset_meta = reply["metadata"]
            memory_stream = evaluated
            layout_matches = reset_meta.get("layout_id") == context.initial_state_index
            if memory_stream:
                actual = reset_meta.get("layout_id")
                layout_matches = (
                    reset_meta.get("layout_selection") == "native_harness"
                    and reset_meta.get("rollout_index")
                    == task.backend_metadata["case"]["rollout_index"]
                    and type(actual) is int
                    and actual >= context.initial_state_index
                )
            if reset_meta.get("eval_seed") != context.simulator_seed or not layout_matches:
                raise ValueError("RoboDojo eval_seed/layout_id differs from the prepared task")
            # A Fast case names one exact scene; a replacement layout is a different one.
            exact = self._require_exact_layout or (
                task.backend_metadata.get("protocol") in {FAST_PROTOCOL, FAST50_PROTOCOL}
            )
            if exact and (
                type(reset_meta.get("layout_id")) is not int
                or reset_meta["layout_id"] != context.initial_state_index
            ):
                raise ValueError("RoboDojo selected a replacement layout; exact layout required")
            raw = self._active_request("teacher_observation")
            if not isinstance(raw["instruction"], str) or not raw["instruction"].strip():
                raise ValueError("RoboDojo requires a native task instruction")
            if raw["instruction"] != reply["instruction"] or (
                not evaluated and raw["instruction"] != task.instruction
            ):
                raise ValueError("RoboDojo native instruction differs from the public task prompt")
            if evaluated:
                identity = reset_meta.get("evaluation_case", {})
                if (
                    identity.get("case_id") != task.backend_metadata["case"]["case_id"]
                    or identity.get("panel_sha256") != task.backend_metadata["panel_sha256"]
                ):
                    raise ValueError("RoboDojo worker did not verify the prepared evaluation case")
            self._observation = self._convert_observation(raw)
            from alphaapollo.domains.robotics.runtime.backends.robodojo.motion_policy import (
                capture_reset_reference,
            )

            self._motion_reset_reference = capture_reset_reference(
                self._observation,
                generation=self._episode_id,
                geometry=self.grasp_geometry(),
                native_step=self.steps_used,
            )
            return RobotResetResult(
                self._observation,
                info={
                    "native_reset": reply,
                    "rpc_codec_sha256": _PROTOCOL_SHA256,
                    "remote_source_revision_verified": False,
                    "apollo_episode_id": context.episode_id,
                },
            )
        except BaseException:
            self._poisoned = True
            self._client.close()
            raise

    def observe(self):
        if self._observation is None or self._poisoned or self._closed:
            raise RuntimeError("No valid RoboDojo observation")
        return self._observation

    def status(self):
        if self._poisoned:
            raise RuntimeError("RoboDojo state is uncertain; episode is invalid")
        return self._status

    @property
    def steps_used(self):
        return self._status.episode_steps_used

    @property
    def terminated(self):
        return self._status.terminated

    @property
    def truncated(self):
        return self._status.truncated

    @property
    def success(self):
        return self._status.success

    @property
    def termination_reason(self):
        return self._status.termination_reason

    def close(self):
        if self._closed:
            return
        try:
            self.finish(reason="apollo_close")
        finally:
            self._closed = True
            self._client.close()

    def finish(self, *, reason):
        if self._episode_id is not None and not self._poisoned and not self._finished:
            result = self._active_request("finish_pilot", reason=reason)
            self._finished = True
            return result
        return None
