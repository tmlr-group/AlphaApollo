#!/usr/bin/env python3
"""Fake ``rd-sim`` implementing the documented interface (RD_SIM_INTERFACE.md) without a GPU.

Deterministic outputs; knobs (environment):
  FAKE_RDSIM_SHIFT_MM    shift every rigid-body x position by this many mm (states and replay)
  FAKE_RDSIM_NOISE       per-pixel uniform noise amplitude added to frames (0 = identical frames)
  FAKE_RDSIM_BLACK       "1": captured frames are black
  FAKE_RDSIM_FLIP        probability that an eval episode's success is flipped (seeded by run id)
  FAKE_RDSIM_BIAS_TASK   task whose episodes always fail
  FAKE_RDSIM_LOG_EXTRA   text appended to every run log
  FAKE_RDSIM_NONRTX      "on" or "off" (default off)
"""

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np

BODIES = ["/robot0/base_link", "/robot0/link1", "/Objects/bottle_0", "/Objects/dustbin"]
CAMS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
NATIVE = {"_random": 25}


def _out():
    return os.environ["RD_OUT"]


def _record(run_id, argv, rc=0):
    os.makedirs(os.path.join(_out(), "manifests"), exist_ok=True)
    os.makedirs(os.path.join(_out(), "logs"), exist_ok=True)
    with open(os.path.join(_out(), "logs", f"{run_id}.log"), "w") as fh:
        fh.write("[fake] kit started\n" + os.environ.get("FAKE_RDSIM_LOG_EXTRA", ""))
        if os.environ.get("FAKE_RDSIM_NONRTX") == "on":
            fh.write('Inserted device layer "VK_LAYER_NONRTX_fake_ray_query"\n')
    with open(os.path.join(_out(), "manifests", f"{run_id}.json"), "w") as fh:
        json.dump(
            {
                "run_id": run_id,
                "argv": argv,
                "exit_code": rc,
                "nonrtx": os.environ.get("FAKE_RDSIM_NONRTX", "off"),
            },
            fh,
        )


def _seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _bodies(task, layout):
    shift = float(os.environ.get("FAKE_RDSIM_SHIFT_MM", "0")) / 1000.0
    out = {}
    for i, b in enumerate(BODIES):
        r = random.Random(_seed(task, layout, b))
        out[b] = {
            "pos": [r.uniform(-1, 1) + shift, r.uniform(-1, 1), 0.7 + 0.01 * i],
            "quat_xyzw": [0.0, 0.0, 0.7071068, 0.7071068],
        }
    return out


def selftest():
    print(
        json.dumps(
            {
                "schema": "rd-sim.selftest/v1",
                "launcher": {"version": "0.9.0-fake", "sha256": "f" * 64},
                "image": {"path": "/images/robodojo-fbfbbcb.sif", "sha256": "a" * 64},
                "runtime": {"name": "apptainer", "version": "1.4.0"},
                "container": {
                    "robodojo_commit": "fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f",
                    "isaacsim": "5.1.0",
                    "glibc": "2.35",
                    "probe_api": 1,
                },
                "settings": {
                    "nonrtx": os.environ.get("FAKE_RDSIM_NONRTX", "off"),
                    "num_envs": 10,
                    "jax_mem_fraction": "0.3",
                    "streams_per_gpu": 1,
                },
                "mounts": {},
                "gpus": [
                    {
                        "index": "0",
                        "name": os.environ.get("FAKE_RDSIM_GPU", "NVIDIA GeForce RTX 4090"),
                    }
                ],
            }
        )
    )


def capture(a, run_id, argv):
    os.makedirs(a.out, exist_ok=True)
    layouts = [int(x) for x in a.layouts.split(",")]
    noise = float(os.environ.get("FAKE_RDSIM_NOISE", "0"))
    states = {"task": a.task, "tag": a.tag, "layouts": layouts, "num_envs": a.num_envs, "envs": {}}
    for lay in layouts:
        rng = np.random.default_rng(_seed(a.task, lay))
        arrs = {}
        for cam in CAMS:
            img = rng.integers(40, 200, size=(48, 64, 3)).astype(np.float64)
            if noise:
                img += np.random.default_rng(_seed(run_id, cam, lay)).uniform(
                    -noise, noise, img.shape
                )
            if os.environ.get("FAKE_RDSIM_BLACK") == "1":
                img[:] = 0
            arrs[cam] = np.clip(img, 0, 255).astype(np.uint8)
        np.savez_compressed(os.path.join(a.out, f"{a.task}_L{lay}_{a.tag}.npz"), **arrs)
        states["envs"][str(lay)] = {"physx_rigid_bodies": _bodies(a.task, lay)}
    if a.states:
        with open(os.path.join(a.out, f"{a.task}_states_{a.tag}.json"), "w") as fh:
            json.dump(states, fh)
    _record(run_id, argv)


def replay(a, run_id, argv):
    sys.path.insert(0, a.tools)
    import rdverify_replay as rr

    script = json.load(open(a.actions))
    layouts = [int(x) for x in a.layouts.split(",")]
    rec = {
        "schema": "rdverify.replay/v1",
        "task": a.task,
        "seed": a.seed,
        "layouts": layouts,
        "num_envs": a.num_envs,
        "script_sha256": rr.script_sha256(script),
        "envs": {},
    }
    for lay in layouts:
        init = {
            "left_arm_joint_state": [0.0] * 6,
            "right_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [1.0],
        }
        plan = rr.expand(script, init)
        steps = []
        state = init
        for t in range(len(plan) + 1):
            if t:
                state = {k: list(v) for k, v in plan[t - 1].items()}
            cams = {c: {"mean": 100.0 + t, "grid": [float(t + i) for i in range(64)]} for c in CAMS}
            steps.append(
                {
                    "t": t,
                    "command": plan[t - 1] if t else None,
                    "state": state,
                    "bodies": _bodies(a.task, lay),
                    "cams": cams,
                    "end": False,
                }
            )
        rec["envs"][str(lay)] = {"steps": steps, "ended_at_step": None}
    with open(a.out, "w") as fh:
        json.dump(rec, fh)
    _record(run_id, argv)


def evaluate(task, n, seed, run_id, argv):
    n = (25 if task.endswith("_random") or task in GEN else 50) if n == "native" else int(n)
    d = os.path.join(
        _out(),
        "eval_result",
        "RoboDojo",
        task,
        "Pi_05",
        "arx_x5",
        f"{seed}_ckpt_name=RoboDojo-sim-arx_x5-joint-0,action_type=joint",
        run_id,
    )
    os.makedirs(d, exist_ok=True)
    flip = float(os.environ.get("FAKE_RDSIM_FLIP", "0"))
    # seed from the run id without its UTC stamp so outcomes are reproducible
    rng = random.Random(_seed(run_id.split("_rdv-", 1)[-1]))
    details = {}
    for i in range(n):
        base = random.Random(_seed(task, seed, i)).random()
        succ = base < 0.3
        if flip and rng.random() < flip:
            succ = not succ
        if os.environ.get("FAKE_RDSIM_BIAS_TASK") == task:
            succ = False
        details[str(i)] = {"layout_id": i, "success": succ, "score": 1.0 if succ else 0.25}
    with open(os.path.join(d, "_result.json"), "w") as fh:
        json.dump({"success_rate": 0, "eval_time": n, "score": 0, "details": details}, fh)
    _record(run_id, argv)


GEN = {
    "stack_bowls",
    "push_T",
    "pack_objects_into_box",
    "fold_clothes",
    "hang_mugs",
    "sweep_blocks",
    "pour_liquid_into_cup",
    "make_toast",
    "arrange_largest_number",
    "sort_nesting_dolls_by_size",
    "store_laptop_and_headphones",
    "stack_blocks",
}


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--gpus")
    p.add_argument("--run-id", default="fake-run")
    p.add_argument("cmd")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        return selftest() or 0
    if a.cmd == "eval":
        task, n, seed = a.rest[:3]
        return evaluate(task, n, int(seed), a.run_id, argv) or 0
    if a.cmd == "summarize":
        with open(os.path.join(a.rest[0], "_summary.md"), "w") as fh:
            fh.write("# RoboDojo Evaluation Summary\n")
        return 0
    q = argparse.ArgumentParser()
    for opt in ("--tools", "--task", "--layouts", "--out", "--tag", "--actions"):
        q.add_argument(opt)
    q.add_argument("--num-envs", type=int)
    q.add_argument("--seed", type=int)
    q.add_argument("--states", action="store_true")
    b = q.parse_args(a.rest)
    if a.cmd == "capture":
        return capture(b, a.run_id, argv) or 0
    if a.cmd == "replay":
        return replay(b, a.run_id, argv) or 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
