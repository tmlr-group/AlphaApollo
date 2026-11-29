"""RoboDojo ARX-X5 policy boundary for the native harness Pi05 server.

This server reports a checkpoint digest and inference sequence, not Apollo's
canonical OpenPI provenance handshake. Do not use it as a formal-score identity.
Images remain native upright RGB; resizing/normalization belongs to the pinned
policy server, exactly as in the upstream Pi05Client.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from io import BytesIO

import numpy as np
from alphacore.generation.vla.result import VLAResult
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ACTION_LAYOUT
from PIL import Image

from alphaapollo.domains.robotics.runtime import RobotAction, RobotImageOrientation
from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

ROBODOJO_POLICY_CONFIG = "pi05_base_aloha_full_sim_arx-x5_seed_0"
# A per-episode owned server; its one session starts after the native warmup.
ROBODOJO_OWNED_IMPLEMENTATION = "native_harness"
# One operator-owned service; every connection gets a session in that same state.
ROBODOJO_SHARED_IMPLEMENTATION = "native_harness_shared_v1"
_CAMERAS = {
    "fixed_camera": "cam_high",
    "left_wrist_camera": "cam_left_wrist",
    "right_wrist_camera": "cam_right_wrist",
}


def connect_robodojo_policy(
    *, host: str, port: int, startup_timeout_s: float, alive: Callable[[], bool] | None = None
):
    """Bound the native client's connection and metadata handshake together.

    Override only startup: inference and serialization remain native OpenPI.
    The upstream constructor otherwise retries forever and receives metadata
    without a timeout. No background constructor or late socket outlives failure.
    ``alive`` reports whether the process expected to serve the port still runs;
    when it has exited, waiting for the rest of the startup budget is pointless.
    """
    if (
        type(startup_timeout_s) not in (int, float)
        or not math.isfinite(startup_timeout_s)
        or startup_timeout_s <= 0
    ):
        raise ValueError("RoboDojo startup_timeout_s must be finite and positive")

    from openpi_client import msgpack_numpy
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    from websockets.sync.client import connect

    deadline = time.monotonic() + startup_timeout_s
    message = f"RoboDojo policy startup exceeded {startup_timeout_s:g}s"

    def remaining():
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError(message)
        return budget

    class BoundedPolicy(WebsocketClientPolicy):
        def _wait_for_server(self):
            while True:
                try:
                    connection = connect(
                        self._uri,
                        compression=None,
                        max_size=None,
                        open_timeout=remaining(),
                        # Native inference blocks the server event loop during
                        # first JAX compilation. RoboDojoPolicy owns its deadline.
                        ping_timeout=None,
                    )
                except ConnectionRefusedError:
                    if alive is not None and not alive():
                        raise RuntimeError(
                            "RoboDojo policy process exited before it accepted connections"
                        ) from None
                    time.sleep(min(0.1, remaining()))
                    continue
                except TimeoutError as exc:
                    raise TimeoutError(message) from exc
                try:
                    metadata = msgpack_numpy.unpackb(connection.recv(timeout=remaining()))
                    remaining()
                    return connection, metadata
                except BaseException as exc:
                    # A stalled peer must not add the normal close-handshake
                    # wait to an exhausted startup budget.
                    connection.close_timeout = 0
                    connection.close()
                    if isinstance(exc, TimeoutError):
                        raise TimeoutError(message) from exc
                    raise

    return BoundedPolicy(host=host, port=port)


class RoboDojoOpenPIAdapter:
    action_layout = ACTION_LAYOUT

    def __init__(
        self,
        *,
        policy,
        load_artifact,
        checkpoint_sha256: str,
        implementation: str = ROBODOJO_OWNED_IMPLEMENTATION,
        server_id: str | None = None,
        task_session: bool = False,
    ):
        self._policy = policy
        self._load = load_artifact
        self._digest = checkpoint_sha256
        metadata = policy.get_server_metadata()
        self._server_metadata = metadata
        self._task_session = task_session
        self._harness_session_id = None
        expected = {
            "checkpoint_sha256": checkpoint_sha256,
            "config": ROBODOJO_POLICY_CONFIG,
            "action_horizon": 50,
            "action_dim": 14,
            "backend": "OpenPI/JAX",
            "inferences": 0,
            "harness_revision": REVISION,
            "implementation": "native_harness_batched_v1" if server_id else implementation,
            "warmup_inferences": 1,
        }
        if server_id is not None:
            sampling = metadata.get("alphaapollo", {}).get("sampling")
            if sampling not in (None, "episode_v1"):
                raise ValueError("Unsupported RoboDojo sampling protocol")
            if task_session and sampling is not None:
                raise ValueError("Memory60 requires the continuous post-warmup policy RNG")
            expected.update(
                server_id=server_id,
                session_rng="episode_v1" if sampling else "post_native_warmup",
                policy_rng_seed=0,
            )
            if not isinstance(metadata.get("session_id"), str) or not metadata["session_id"]:
                raise ValueError("Shared RoboDojo policy omitted session identity")
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError("RoboDojo requires a fresh identified native pi05 server")
        self._service_id = self._session_id = None
        if implementation == ROBODOJO_SHARED_IMPLEMENTATION:
            self._service_id = metadata.get("service_id")
            self._session_id = metadata.get("session_id")
            if any(
                not isinstance(value, str) or not value
                for value in (self._service_id, self._session_id)
            ):
                raise ValueError("Shared RoboDojo policy requires service and session identity")
        self._sampler_bucket_policy = metadata.get("sampler_bucket_policy")
        self._sampler_buckets = metadata.get("sampler_buckets")
        if self._sampler_bucket_policy is not None:
            if self._sampler_bucket_policy not in ("power_of_two", "fixed_max_batch") or (
                not isinstance(self._sampler_buckets, list)
                or not self._sampler_buckets
                or any(type(bucket) is not int or bucket < 1 for bucket in self._sampler_buckets)
            ):
                raise ValueError("RoboDojo sampler bucket identity is invalid")
            max_batch = metadata.get("max_batch")
            if type(max_batch) is not int or max_batch < 1:
                raise ValueError("RoboDojo sampler bucket identity requires a positive max_batch")
            expected_buckets = (
                [max_batch] if self._sampler_bucket_policy == "fixed_max_batch" else [1]
            )
            while expected_buckets[-1] < max_batch:
                expected_buckets.append(min(expected_buckets[-1] * 2, max_batch))
            if self._sampler_buckets != expected_buckets:
                raise ValueError("RoboDojo sampler buckets contradict the policy and max_batch")
            self._sampler_buckets = list(expected_buckets)
        elif self._sampler_buckets is not None:
            raise ValueError("RoboDojo sampler buckets require a sampler bucket policy")
        self._connection_session_id = (
            metadata["session_id"] if server_id is not None else self._session_id
        )
        self._index = 0
        self._failed = False

    def infer(self, *, observation, prompt):
        inputs, views = self._request(observation=observation, prompt=prompt)
        try:
            from alphaapollo.domains.robotics.policy.sampling import infer_with_sampling

            return self._result(
                infer_with_sampling(self._policy, inputs, self._server_metadata), views
            )
        except BaseException:
            self._failed = True
            raise

    def iter_infer(self, *, observation, prompt, require_harness: bool = True):
        """Yield the model request for a harness connection and validate its response.

        The harness runner performs the inference; this adapter only owns the
        request layout, the response contract and the service identity check.
        """
        from alphaapollo.domains.robotics.policy.sampling import prediction_request

        service_id = self._server_metadata.get("alphaapollo", {}).get("harness_service_id")
        if require_harness and (not isinstance(service_id, str) or not service_id):
            raise ValueError(
                "Harness evaluation requires an identified native RoboDojo model service; "
                "start it with --harness-port"
            )
        inputs, views = self._request(observation=observation, prompt=prompt)
        try:
            response = yield from prediction_request(inputs, self._server_metadata)
            if require_harness and response.get("alphaapollo_harness_service_id") != service_id:
                raise ValueError("Harness inference came from a different model-service instance")
            if not require_harness:
                return self._result(
                    response, views, expected_session_id=self._connection_session_id
                )
            session_id = response.get("alphaapollo_policy_session_id")
            scope = "task" if self._task_session else "context"
            if (
                not isinstance(session_id, str)
                or not session_id
                or response.get("alphaapollo_policy_scope") != scope
            ):
                raise ValueError("RoboDojo inference omitted the expected producing policy session")
            if self._harness_session_id is not None and session_id != self._harness_session_id:
                raise ValueError("RoboDojo producing policy session changed during its stream")
            result = self._result(response, views, expected_session_id=session_id)
            self._harness_session_id = session_id
            return result
        except BaseException:
            self._failed = True
            raise

    def _request(self, *, observation, prompt):
        if self._failed:
            raise RuntimeError("RoboDojo policy inference failed; use a fresh server")
        if set(observation.arms) != {"left", "right"}:
            raise ValueError("RoboDojo policy requires measured left/right arms")
        state = []
        for name in ("left", "right"):
            arm = observation.arms[name]
            if len(arm.joint_positions_rad) != 6 or arm.end_effector_frame != "environment_origin":
                raise ValueError("RoboDojo policy requires native ARX-X5 joints/frame")
            state.extend((*arm.joint_positions_rad, arm.gripper_opening))
        views = {v.name: v for v in observation.rgb_views}
        if set(views) != set(_CAMERAS):
            raise ValueError("RoboDojo policy requires the three native camera views")
        images = {}
        for public, native in _CAMERAS.items():
            view = views[public]
            if view.orientation != RobotImageOrientation.UPRIGHT:
                raise ValueError("RoboDojo policy requires upright images")
            content = self._load(view.artifact_ref)
            digest = hashlib.sha256(content).hexdigest()
            if digest != view.artifact_ref.id or digest != view.artifact_ref.hash:
                raise ValueError("RoboDojo image artifact hash mismatch")
            with Image.open(BytesIO(content)) as image:
                if image.mode != "RGB" or image.format != "PNG":
                    raise ValueError("RoboDojo image must be RGB PNG")
                images[native] = np.transpose(np.array(image), (2, 0, 1))
        return {"state": np.asarray(state, np.float32), "prompt": prompt, "images": images}, views

    def _result(self, response, views, *, expected_session_id=None):
        if expected_session_id is None:
            expected_session_id = self._connection_session_id
        identity = response.get("policy_identity", {})
        if (
            identity.get("checkpoint_sha256") != self._digest
            or identity.get("inference_index") != self._index
        ):
            raise ValueError("RoboDojo pi05 identity/sequence mismatch")
        if self._service_id is not None and (
            response.get("service_id") != self._service_id
            or identity.get("session_id") != self._session_id
        ):
            raise ValueError("RoboDojo response service/session identity mismatch")
        if self._sampler_bucket_policy is not None:
            timing = response.get("batch_timing")
            if (
                identity.get("sampler_bucket_policy") != self._sampler_bucket_policy
                or not isinstance(timing, dict)
                or type(timing.get("bucket_size")) is not int
                or timing["bucket_size"] not in self._sampler_buckets
            ):
                raise ValueError("RoboDojo response sampler bucket identity mismatch")
        if expected_session_id is not None and identity.get("session_id") != expected_session_id:
            raise ValueError("RoboDojo model response omitted or mismatched its producing session")
        actions = np.asarray(response["actions"])
        if (
            actions.dtype.kind not in "fiu"
            or actions.shape != (50, 14)
            or not np.isfinite(actions).all()
        ):
            raise ValueError("RoboDojo policy must return a finite 50x14 action chunk")
        actions = actions.astype(np.float32, copy=True)
        # Match upstream's continuous opening; never convert to a binary closure.
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0, 1)
        index = self._index
        self._index += 1
        return VLAResult(
            tuple(RobotAction("joint_position", {"values": row.tolist()}) for row in actions),
            provider="robodojo_openpi",
            model=ROBODOJO_POLICY_CONFIG,
            metadata={
                **({"inference_session_id": expected_session_id} if expected_session_id else {}),
                **(
                    {"sampling": response["alphaapollo_sampling"]}
                    if "alphaapollo_sampling" in response
                    else {}
                ),
                **(
                    {"service_id": self._service_id, "inference_session_id": self._session_id}
                    if self._service_id is not None
                    else {}
                ),
                **(
                    {
                        "sampler_bucket_policy": self._sampler_bucket_policy,
                        "sampler_buckets": list(self._sampler_buckets),
                        "sampler_bucket_size": response["batch_timing"]["bucket_size"],
                    }
                    if self._sampler_bucket_policy is not None
                    else {}
                ),
                "checkpoint_sha256": self._digest,
                "inference_index": index,
                "formal_provenance_verified": False,
                "camera_artifacts": {k: v.artifact_ref.id for k, v in views.items()},
            },
        )
