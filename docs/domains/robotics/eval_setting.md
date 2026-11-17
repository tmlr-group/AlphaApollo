# Robotics Evaluation Settings

RoboDojo is the main benchmark for daily iteration.

## Shared settings

| Setting | All datasets |
|---|---|
| Agent | **Pi Coding Agent 0.85.1** |
| LLM | **Qwen3.8 27B FP8**; `xhigh`; temperature **0**; top_p **1**; generation seed **7** |
| Context | **262,144 tokens**; output budget comes from the remaining context |
| Compaction | Enabled; `reserveTokens=32144`, `keepRecentTokens=20000`; nominal trigger **230,000 tokens** |
| Images | Keep all images in the latest **4 image-bearing messages**, including every camera view in each message |
| Memory | Fresh conversation/workspace per episode. Use persistent memory only when it is part of the method being tested |
| Retries | Up to **3** retries for transient model/API errors, within the episode deadline; SDK retries **0**. No automatic episode reruns |
| Execution | Maximize parallelism; one attempt per selected scene |

Episode time starts before per-episode environment initialization/reset and includes model queueing, compaction, tools and retries. Shared startup and finalization are separate. Stop on native termination or budget exhaustion. Budget exhaustion is a failure; record infrastructure errors separately.

Compare methods under the same settings and record their code, model and configuration versions. Counts below are **per method, per tier**; overlapping cases are not added together.

### Qwen server

A100-2 GPUs **4–7** run two **TP2** replicas with **vLLM 0.23.0**. The command below uses their running parameters, checked on 2026-11-12. Run it in the existing vLLM environment and set the local FP8 checkpoint path.

```bash
QWEN_MODEL_DIR="/path/to/Qwen3.8-27B-FP8"

for replica in "4,5:18950:0.90" "6,7:18951:0.75"; do
  IFS=: read -r gpu_devices service_port memory_fraction <<< "$replica"
  CUDA_VISIBLE_DEVICES="$gpu_devices" vllm serve "$QWEN_MODEL_DIR" \
    --host 127.0.0.1 --port "$service_port" \
    --served-model-name qwen3.8-27b-fp8 \
    --tensor-parallel-size 2 --dtype bfloat16 \
    --max-model-len 262144 \
    --gpu-memory-utilization "$memory_fraction" \
    --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --enable-prefix-caching --no-enable-log-requests \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --seed 42 \
    > "qwen-${service_port}.log" 2>&1 &
done
wait
```

Use the existing endpoints when they are already running. Clients use model ID `qwen3.8-27b-fp8` and send `reasoning_effort="xhigh"`, temperature **0**, top_p **1** and request seed **7**. The server seed **42** is separate. `bfloat16` is the compute dtype; the checkpoint supplies FP8 weights.

### When to use each setting

Choose any tier independently.

| Setting | Purpose |
|---|---|
| **Single Sample (debug, validation)** | Debug tool calls, feedback and termination on one episode |
| **Fast Subset (fast iteration)** | Quickly compare alternatives on a small, fixed task set |
| **Formal Subset** | Compare a stable candidate with the baseline on more fixed scenes |
| **Full Set** | Run occasionally to measure performance across the full benchmark |

Formal Subset includes scenes used during development. Keep any reserved scenes separate when reporting generalization.

## RoboDojo

| Setting | Single Sample | Fast Subset | Formal Subset | Full Set |
|---|---|---|---|---|
| Tasks | **T5** | Five tasks below | Same five tasks | **42 tasks** |
| Scenes per task | Group 1 / layout 1 | Group 1 / layouts 0, 1 | Group 0 / layouts 0, 1<br>Group 1 / layouts 0, 1<br>Group 2 / layouts 0, 1 | Groups **0, 1, 2**; **50 episodes per group** |
| Episodes | **1** | **10** | **30** | **6,300** |
| Time limit per episode | **100 min** | **100 min** | **180 min** | **180 min**, proposed |
| Step budget | Native | Native | Native **+1,000** | Native **+1,000** |

| ID | Task | Native steps |
|---|---|---:|
| T1 | `classify_objects_by_language` | 1,100 |
| T3 | `arrange_largest_number` | 1,050 |
| T5 | `classify_objects` | 1,100 |
| T6 | `build_tower` | 1,050 |
| T8 | `fold_clothes` | 500 |

A **group** is a scene bank; a **layout** is one scene within it. Initial simulator seed = **0**; reset seed = layout ID; policy seed = **0**. Keep group 2 out of daily iteration.

Single/Fast/Formal use standard layouts. Full Set uses **25 standard + 25 randomized episodes** per group for each of the 12 Generalization tasks, and 50 for each other task: **42 × 50 × 3 = 6,300**. [Official coverage](https://robodojo-benchmark.com/doc/usage/quick-evaluation/#complete-evaluation)

Each Fast episode has its own **100-minute clock starting before initialization**, including simulator reset, model queueing/calls, tool execution, retries and compaction. Concurrency does not share or defer these episode clocks. Record post-episode artifact finalization and cleanup separately. The extra 1,000 steps in Formal/Full are our custom budget, so report their results separately from Fast.

### Simulator version

RoboDojo pins **Isaac Sim 5.1.0** and **IsaacLab 0.54.3** (the `third_party/IsaacLab` submodule), with cuRobo, **torch 2.7.0+cu128** and **numpy 1.26.0** ([`scripts/install.sh`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f/scripts/install.sh)).

- Formal and leaderboard-comparable results must use this stack.
- Results from any other simulator version, such as Isaac Sim 6 containers, are **development-only** and must be labeled with that version. Known difference: Isaac Sim 6 removes `SingleClothPrim`, so `fold_clothes` (T8) cannot run.
- Paired comparisons are valid only within the same simulator version and the same batch.

### Hardware and run-to-run variation

- Isaac Sim 5.1 does not support GPUs without RT cores ([Installation Issues](https://robodojo-benchmark.com/doc/common-issue/installation/)), so official runs require RTX GPUs.
- RoboDojo renders camera frames with stochastic RTX ray tracing at 1 sample per pixel, so frames differ from run to run. The VLA consumes these frames, so its actions diverge from step 0, while replaying a fixed action sequence reproduces the same physics. The official docs also note that Isaac Sim GPU simulation is not fully deterministic and recommend repeated runs ([Evaluation Issues](https://robodojo-benchmark.com/doc/common-issue/evaluation/)).
- Single-run comparisons are therefore noisy. Use repeats and same-batch paired designs.
- Non-RTX datacenter GPUs (A800/A100) are under evaluation. Until an equivalence study passes, do not mix their results with RTX results. No conclusion has been drawn yet.

### Protocol rules

These follow the [Agent Track compliance review](evaluation/robodojo-agent-track-compliance.md).

| Rule | Setting |
|---|---|
| Episode budget | Wall clock **6,000 s** (the 100-minute Fast limit), measured from before environment initialization. Native success criteria are unchanged |
| Task text | The planner sees only the official **Detail Description**, verbatim. System prompt and tool descriptions are identical across tasks |
| Privileged information | No ground truth and no scorer output reach the agent during an episode |
| Observations | Declare the setting with every result: RGB, RGB + calibration, or RGB-D. Depth is an optional switch, off by default; RGB-D results are labeled and reported separately |
| Memory | No cross-episode memory in reported results |
| Task identity | No branching on task, seed or layout |
| Groups | Group **0**: development. Group **1**: frozen candidates (`eval_seed=1`; layout id = rollout slot). Group **2**: not used for development or candidate selection |
| Seeds | In AlphaApollo profiles, `simulator_seed` names the layout group and must equal the case `eval_seed`; the planner rejects a mismatch |
| Failures | Record every invalid or failed episode with its reason; never drop or silently rerun one |
| Reference | Rerun the VLA-only reference whenever the environment or the VLA path changes |

**Tools (9)**

| Tool name | Tool description v1 |
|---|---|
| `view_env_state` | Read robot poses, joints, gripper state and steps used; no images or object positions. |
| `inspect_image` | View or crop an existing camera observation without moving the robot. |
| `review_history` | List or revisit retained observations and their preceding actions from this episode. |
| `control_arm` | Move each arm toward an absolute end-effector pose and set its gripper, using the observation's coordinate frame. |
| `move_to` | Move the selected end effector toward an absolute position while maintaining orientation and gripper command; no collision avoidance. |
| `retreat` | Lift the selected end effector along the reported frame's +Z axis by a given distance; no collision avoidance. |
| `rotate_wrist` | Rotate the selected end effector around the reported frame's Z axis by a relative angle in radians. |
| `set_gripper` | Open or close the selected gripper in place; completion does not confirm a grasp. |
| `vla_act` | Run the learned policy on a language instruction for a bounded number of steps, using fresh observations between action chunks. |

**VLA:** [Official RoboDojo π0.5, checkpoint 59999](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/63fcc045f2e974902eb7800d29de48004cf86016/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999). Predict **50 actions**; the framework executes **10**, reads a new observation and calls π0.5 again. Each `vla_act` executes at most **50 steps** before returning to the LLM. Direct-control tools do not use this loop.

## LIBERO-Pro

| Setting | Single Sample | Fast Subset | Formal Subset | Full Set |
|---|---|---|---|---|
| Tasks | `libero_object_task / 1` | Five tasks below | Same five tasks | TBD |
| Seeds / initial states | **0** | **0** | **0, 1, 2** | TBD |
| Episodes | **1** | **5** | **15** | TBD |

**Time limit: 60 min per episode. Step budget: native +1,000**, plus 10 separate settling steps. Simulator seed, NumPy seed, initial-state index and rollout index all equal `s`.

| Suite / task ID | Task | Action steps |
|---|---|---:|
| `libero_object_task / 0` | Pick the cream cheese and place it in the basket | 1,280 |
| `libero_object_task / 1` | Pick the alphabet soup and place it in the basket | 1,280 |
| `libero_spatial_task / 7` | Pick the akita black bowl on top of the cabinet and place it on the plate | 1,220 |
| `libero_10_task / 2` | Turn on the stove and put the pan on it | 1,520 |
| `libero_10_task / 3` | Put the bottle in the bottom drawer of the cabinet and close it | 1,520 |

**Tools (13; [recipe](https://github.com/tmlr-group/AlphaApollo/blob/a7697092b32cbdef519597c76f1edda128c7b99e/examples/robotics/configs/agent_all_tools/liberopro.yaml))**

| Tool name | Tool description v1 |
|---|---|
| `view_env_state` | Read robot poses, joints, gripper state and steps used; no images or object positions. |
| `view_camera_meta` | Read camera intrinsics, extrinsics and image resolution. |
| `inspect_image` | View or crop an existing camera observation without moving the robot. |
| `review_history` | List or revisit retained observations and their preceding actions from this episode. |
| `segment` | Locate objects matching a text query; return image regions and pixel coordinates, plus 3D estimates when depth is available. |
| `detect_objects` | Find visible objects matching a query and return pixel bounding boxes and confidence scores. |
| `back_project` | Convert a pixel in the current full camera image to a world-frame 3D point using live depth and calibration. |
| `control_arm` | Move the arm toward an absolute end-effector pose and set its gripper, using the observation's coordinate frame. |
| `set_gripper` | Open or close the gripper in place; completion does not confirm a grasp. |
| `retreat` | Lift the end effector along the reported frame's +Z axis by a given distance; no collision avoidance. |
| `move_to` | Move the end effector toward an absolute position while maintaining orientation and gripper command; no collision avoidance. |
| `rotate_wrist` | Rotate the end effector around the reported frame's Z axis by a relative angle in radians. |
| `vla_act` | Run the learned policy on a language instruction for a bounded number of steps, using fresh observations between action chunks. |

Perception tools require **SAM3 and live depth**.

**VLA:** [Official OpenPI `pi05_libero`](https://console.cloud.google.com/storage/browser/openpi-assets/checkpoints/pi05_libero), with its matching preprocessing and normalization. Predict **10 actions**; execute **5** before the framework calls the VLA again; at most **100 steps per `vla_act`**. Pass the complete original task instruction verbatim. [VLA recipe](https://github.com/tmlr-group/AlphaApollo/blob/a7697092b32cbdef519597c76f1edda128c7b99e/examples/robotics/configs/agent_vla/liberopro.yaml)

## RoboCasa

| Setting | Single Sample | Fast Subset | Formal Subset | Full Set |
|---|---|---|---|---|
| Tasks | `atomic_seen / 5` | Five tasks below | Same five tasks | TBD |
| Seeds | **0** | **0** | **0, 1, 2** | TBD |
| Episodes | **1** | **5** | **15** | TBD |

**Time limit: 90 min per episode. Step budget: native +1,000**, with no extra 1.5× multiplier. Simulator and NumPy seeds equal `s`; create a fresh environment for each episode; rollout index = **0**.

| Suite / task ID | Task | Action steps |
|---|---|---:|
| `atomic_seen / 0` | CloseBlenderLid | 1,900 |
| `atomic_seen / 5` | OpenCabinet | 2,050 |
| `atomic_seen / 8` | PickPlaceCounterToCabinet | 1,750 |
| `atomic_seen / 10` | PickPlaceDrawerToCounter | 1,750 |
| `composite_seen / 15` | WashLettuce | 2,650 |

Task IDs and native horizons follow the [pinned RoboCasa registry](https://github.com/robocasa/robocasa/blob/921c9a5736a8d0ea5589657898aadcfa55a6a195/robocasa/utils/dataset_registry.py).

**Tools (10; [recipe](https://github.com/tmlr-group/AlphaApollo/blob/a7697092b32cbdef519597c76f1edda128c7b99e/examples/robotics/configs/runs/robocasa365_agent_all_tools.yaml))**

| Tool name | Tool description v1 |
|---|---|
| `view_env_state` | Read robot poses, joints, gripper state and steps used; no images or object positions. |
| `view_camera_meta` | Read camera intrinsics, extrinsics and image resolution. |
| `inspect_image` | View or crop an existing camera observation without moving the robot. |
| `review_history` | List or revisit retained observations and their preceding actions from this episode. |
| `segment` | Locate objects matching a text query; return image regions and pixel coordinates, plus 3D estimates when depth is available. |
| `detect_objects` | Find visible objects matching a query and return pixel bounding boxes and confidence scores. |
| `back_project` | Convert a pixel in the current full camera image to a world-frame 3D point using live depth and calibration. |
| `control_arm` | Move the arm toward an absolute end-effector pose and set its gripper, using the observation's coordinate frame. |
| `control_body` | Move the base with normalized local translation/yaw commands and adjust the torso by a per-step increment; the arm moves with the base. |
| `vla_act` | Run the learned policy on a language instruction for a bounded number of steps, using fresh observations between action chunks. |

Perception tools require **SAM3 and live depth**.

**VLA:** [`pi05_pretrain_human300/multitask_learning/75000`](https://huggingface.co/robocasa/robocasa365_checkpoints/tree/c484448aba1a9b60a04c9b0ca117241518ea69f3/pi05_pretrain_human300/multitask_learning/75000), with its matching preprocessing and normalization. Predict **50 actions**; execute **5** before the framework calls the VLA again; at most **200 steps per `vla_act`**. Pass the complete original task instruction verbatim. [Profile](https://github.com/tmlr-group/AlphaApollo/blob/a7697092b32cbdef519597c76f1edda128c7b99e/alphaapollo/configs/robotics/profiles/robocasa/robocasa365_v1.yaml) · [VLA recipe](https://github.com/tmlr-group/AlphaApollo/blob/a7697092b32cbdef519597c76f1edda128c7b99e/examples/robotics/configs/runs/robocasa365_agent_vla.yaml)

Sources: [RoboDojo settings](https://github.com/tmlr-group/AlphaApollo/issues/647#issuecomment-6813921828) · [LIBERO-Pro / RoboCasa settings](https://github.com/tmlr-group/AlphaApollo/issues/647#issuecomment-6814679776). This draft applies the shared Pi 0.85.1 settings above to all three datasets.
