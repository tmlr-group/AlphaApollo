# RoboDojo in Apollo

RoboDojo supports standard dataset preparation and the shared
dedicated Robotics entry point for Direct VLA and a single Agent. Each
episode acquires a fresh native worker and Pi0.5 server, verifies the native
outcome, and releases both before the next case. This targets GPT-as-Policy's
60-case panel; it does not claim a certified leaderboard score.

## Ownership

```mermaid
flowchart TD
  Prep[prepare_robodojo: catalog and asset hashes] --> Data[PreparedDataset: public tasks / private cases]
  Data --> Plan[Profile and shared episode plan]
  Plan --> Eval[RoboticsEvaluator and controller]
  Eval --> Method[Direct VLA or single Agent]
  Method --> Actions[vla_act / control_arm]
  Actions --> Eval
  Eval --> Owner[Episode resource owner]
  Owner --> Worker[Fresh RoboDojo worker / Isaac Sim]
  Owner --> Policy[Fresh native Pi0.5 server]
  Worker --> Obs[Three images and measured dual-arm state]
  Obs --> Method
  Owner --> Evidence[Native outcome, files and hashes]
  Evidence --> Report[Shared episode.json and report.json]
```

- `backends/robodojo/adapter.py`, `control.py`, `observation.py`: the
  RobotBackend, dual-arm motion and public observation conversion.
- `backends/robodojo/protocol.py`: fixed-layout semantics over the pinned
  harness benchmark; `rpc.py` preserves the native wire codec.
- `backends/robodojo/runtime.py`, `contracts.py`: source/asset verification
  and task contracts. Source pins live in the shared `robotics/versions.json`.
- `backends/robodojo/session.py`, `worker.py`: simulator process acquisition,
  native RPC launch and cleanup, in Common Execution.
- `vla/serving/robodojo.py`, `vla/adapters/robodojo_openpi.py`: policy process
  lifecycle, bounded inference and policy input/output transformation.
- `reasoning/robotics/robodojo.py`: reconcile native evidence with the shared
  Episode result. Workflows validates configuration and composes the shared
  evaluator and method; it does not own simulator or policy processes.
- The common controller owns all physical steps and the step budget.

Like LIBERO and RoboCasa, RoboDojo has a benchmark package and a protocol
adapter loaded through `harness.resolve`. Isaac requires a fresh isolated
process per case; its serialized RPC server is the simulator owner instead
of the MuJoCo backends' in-process owner thread. The pinned native launcher
still constructs Isaac and the pinned RPC session still records native
results and initializes reward/support-arm evaluation. All RPC reset and
motion calls cross the harness protocol adapter. It never invokes the
harness default layout-skipping reset, and it reads native termination
without evaluating native rewards a second time.

`control_arm` retains its generic name. Its dual-arm schema requires
`targets.left` and `targets.right`, each with `position`, `quaternion_xyzw`
and `gripper_closed`. Both targets execute in one native step, with robot-only
IK recomputed each step. Calls allow 1–10 steps; targets are limited to
0.05 m / 0.35 rad from the current measured pose. Positions are absolute in
`environment_origin`; Apollo converts XYZW to native WXYZ at the IK boundary.

`vla_act` executes bounded prefixes of the native 50×14 policy chunk.
The Agent recipe permits up to 15 actions per call; Direct replans every 10
steps. Joint/action order is left six joints, left gripper, right six joints,
right gripper. Openings remain continuous in [0,1], with 0 closed. Public
capabilities distinguish this layout and dual-arm pose control from single-arm
world-frame control before execution.

Images remain upright RGB at native 640×480. `cam_high`, `cam_left_wrist`,
`cam_right_wrist` map to `fixed_camera`, `left_wrist_camera`,
`right_wrist_camera`. The policy receives CHW RGB; its server owns resizing
and normalization. Public observations contain images, measured robot state
and the native instruction. Layouts, support trajectories and goal internals
remain private.

## Sources and panel

- GPT-as-Policy: [8f3d362b](https://github.com/anonymous-report-421/GPT-as-Policy/tree/8f3d362b077d8efb77e2a7274d5b2c20e2243846/hybrid_rollout/robodojo).
- RoboDojo: `ee67a1468510da7624a089164402359f2afc72c8`.
- Native OpenPI: `432f82b1758c5b1202e42a3dfe014546dbc50871`.
- Policy: `pi05_base_aloha_full_sim_arx-x5_seed_0`, checkpoint
  `RoboDojo-sim-arx_x5-joint-0/59999`, with native `arx_x5_sim` normalization.
  LIBERO/RoboCasa checkpoints are incompatible.
- RPC codec SHA256: `815c2ee8b6a5086825b057ddeff3261c37411eabd6a2a5541e297307cf3c4942`.

The packaged `robodojo/panel60_v1` Profile covers ten task families, six cases
each. `simulator_seed` selects published layout **group** 0, 1 or 2; it is
not a physics PRNG seed. The packaged Profile selects group 0. Native startup
and each fresh policy use seed 0, without a warm-up inference.

| Task | Native step limit | Cases |
|---|---:|---|
| organize_table | 1000 | standard layouts 0–5 |
| classify_objects_by_language | 1100 | standard layouts 0–5 |
| imitate_sorting_sequence | 1600 | standard layouts 0–5 |
| arrange_largest_number | 1050 | standard 0–2, random 0–2 |
| pack_objects_into_box | 1300 | standard 0–2, random 0–2 |
| classify_objects | 1100 | standard layouts 0–5 |
| build_tower | 1050 | standard layouts 0–5 |
| make_kong | 600 | standard layouts 0–5 |
| fold_clothes | 500 | standard 0–2, random 0–2 |
| put_bottles_into_dustbin | 700 | standard layouts 0–5 |

Prepared rollout indices are 0–5. For the generalization tasks, indices 3–5
select the random variant's layouts 0–2. The plan records native layout
separately. Native numerical file ordering determines layout identity, not
an assumed filename suffix. Preparation checks native horizons and freezes
source, layout and support-trajectory hashes. Runtime verifies the complete
panel before launching a service.

## Standard preparation and evaluation

Keep the Isaac and policy environments separate from the Apollo client.
The client needs Apollo's `robodojo-client` extra, pinned native
`openpi_client`, and `pyarrow` for Parquet output. JSONL is also supported.
Preparation does not launch a simulator.

```bash
export APOLLO_GPT_AS_POLICY_CHECKOUT=/path/to/pinned/GPT-as-Policy
export APOLLO_ROBODOJO_CHECKOUT=/path/to/pinned/RoboDojo
python -m alphaapollo.data_preprocess.robotics.prepare_robodojo \
  --source-checkout "$APOLLO_GPT_AS_POLICY_CHECKOUT" \
  --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" \
  --eval-seed 0 --output-root /path/to/prepared
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_panel60/v1
```

This writes normal `public/test.parquet`, `private/test.parquet`, a dataset
manifest and `private/robodojo_panel.json`. Public rows carry task labels;
the controller obtains the possibly layout-dependent instruction from reset.
No handwritten task rows are needed.

Provide two trusted launchers forwarding appended arguments with `"$@"`.
They select allocated GPUs, environments, container binds and camera settings.
Apollo owns these per-episode arguments:

| Launcher | Native module | Appended arguments |
|---|---|---|
| worker | `alphaapollo.common.execution.robotics.backends.robodojo.worker` | task, eval-seed, output, port, eval-manifest, case-file |
| policy | `hybrid_rollout.robodojo.pi05_server.server` | checkpoint, host, port, identity-output |

The worker environment also needs Apollo and the clean pinned
`vla-evaluation-harness` checkout installed on its Python path. Use the
shared `ALPHAAPOLLO_ROBOTICS_SOURCES` root when the checkout is outside
Apollo's `third_party`; its `vla-evaluation-harness` entry may be a symlink.
Update existing worker launchers to the Apollo module above. Managed cases
reject workers that do not report the pinned harness revision; the older
externally managed pilot remains compatible with its native worker.

Workers must see the same sources, assets and output paths inside the
container. Git is required for native source verification. The tested
read-only Isaac image uses a read-only host Git binary bind and external
dependency/cache directories. Launchers stay in Apollo-owned process groups:
use `exec`, not detached background services. On Slurm, run the evaluator
and both services inside one allocated compute-node job.

```bash
export APOLLO_ROBODOJO_WORKER_LAUNCHER=/path/to/worker-launcher.sh
export APOLLO_ROBODOJO_POLICY_LAUNCHER=/path/to/policy-launcher.sh
export APOLLO_ROBODOJO_CHECKPOINT=/path/to/checkpoint/59999
export APOLLO_ROBODOJO_CHECKPOINT_SHA256='<native checkpoint identity digest>'
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/path/to/fresh/artifacts
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/fresh/run
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_pi05_direct.yaml
```

For Agent + VLA, select `robodojo_pi05_agentic.yaml` and set
`ALPHAAPOLLO_AGENT_BASE_URL`, `ALPHAAPOLLO_AGENT_API_KEY` and
`ALPHAAPOLLO_AGENT_MODEL` to a vision/tool-capable OpenAI-compatible model.
It grants `control_arm`, `vla_act` and `finish`. The shared Agent evaluator
requires empty `sampling.provider_options` so its method identity covers
all result-affecting sampling settings.

Coverage accepts task UIDs, e.g. `robodojo:6:build_tower`, and rollout indices.
For a short smoke, copy the resolved Profile under a distinct `profile_id`
and reduce its horizon ceiling. Actual episode budget is the smaller of
that ceiling and the native task limit. Changing layout group also requires
a distinct Profile ID and a matching prepared dataset.

## Lifecycle, evidence and limitations

Concurrency is 1, resume is false and invalid retries are 0. The managed panel route rejects Workflow graphs, formal scope, single-arm
reviewed VLA tools, SAM3 and unsupported motion tools at preflight.
`robodojo_gpt_hybrid.yaml` uses the same dedicated Robotics CLI with an
operator-owned worker and policy. It selects a controller-owned Workflow episode
from standard prepared `statement` / `task_uid` rows. Set
`APOLLO_ROBODOJO_TASK_ID` and optionally `APOLLO_ROBODOJO_ROLLOUT_INDEX` (default 0).
See the [application migration](../../docs/design/robotics-application.md).

Each case starts a fresh policy at inference index 0. Worker startup, policy
connection/metadata, inference and shutdown have deadlines. The worker's
`startup_timeout_s` bounds connection acquisition; after connecting, each RPC
uses `timeout_s` even when startup used nearly all its budget. Heartbeat timeout
is disabled for first JAX compilation; Apollo's inference deadline remains.
Uncertain motions are never retried. A failed policy persists the invalid
episode, closes both services and aborts later episodes.

Apollo flushes `finish_pilot` before releasing the worker. Episode execution
evidence records native file paths/digests, policy metadata, cleanup errors
and `evaluation_outcome.json`. Keep `native/<episode-digest>/worker/` for
native action records and video; reset metadata points there. Apollo image
artifacts and trajectories use their standard stores.

Only native-completed, eligible cases with matching Apollo/native success
contribute to success rate. Native-invalid layouts, runtime errors, missing
or mismatched evidence and budget-censored cases remain invalid. Resource
finalization has its own failure stage; it does not fabricate a Driver error.
Native completed failure is a measurement; an early Apollo cutoff is not.
Runs without scoreable episodes exit nonzero and report an unavailable rate.
Native partial scores remain evidence and are not aggregated as another metric.

The local codec and panel contents are checked. The external launch recipe
and server-reported implementation/checkpoint metadata remain diagnostic
provenance, not Apollo's certified OpenPI handshake. Fixed seeds do not
guarantee bit-identical physics across hardware. The upstream dual-arm
proposal/review/edit mode and formal benchmark certification remain outside
this integration.
