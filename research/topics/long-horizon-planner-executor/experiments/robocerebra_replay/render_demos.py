"""Render RoboCerebra benchmark demonstrations into replayable frame files, offline, once.

Each case's demo.hdf5 stores the simulator state of every control step (20 Hz) but no images. This script restores
every state in RoboCerebra's own LIBERO fork, renders the two cameras the executor uses, and runs the benchmark's own
sequential success monitor (`_check_success` with goal.json) on every step, so the replay on Thor needs no simulator.

Output per case, OUT_DIR/<type>_<case>.npz:
  agent, wrist   (N, 256, 256, 3) uint8, rotated 180 degrees (the openpi LIBERO convention); one frame every STRIDE steps
  state          (N, 8) float32: end-effector position (3), axis-angle (3), gripper joint positions (2)
  step           (N,) int32: the control step of each stored frame
and OUT_DIR/<type>_<case>.json (`CaseMeta`): task text, sub-task vocabulary in task order, the control step at which
each sub-task's goal predicates first all held, step count, control rate, stride.

usage (LIBERO venv, tmp/robocerebra_env.sh sourced): python render_demos.py BENCH_ROOT OUT_DIR STRIDE TYPE/CASE...
"""
from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import asdict, dataclass

import h5py
import numpy as np

import libero.libero.envs.bddl_utils as bddl_utils
from libero.libero.envs import TASK_MAPPING
from robosuite import load_controller_config
from robosuite.utils.transform_utils import quat2axisangle

CONTROL_HZ = 20
IMG = 256


@dataclass
class CaseMeta:
    case: str                          # "<type>/<case>", e.g. "Ideal/case1"
    task: str                          # the episode-level instruction (bddl language_instruction)
    vocab: list[str]                   # sub-task texts in task order (task_description.json, "Step: " removed)
    subtask_done_step: list[int | None]  # per sub-task: first control step at which its goal predicate held
    n_steps: int
    control_hz: int
    stride: int
    n_frames: int


def make_env(bddl: str) -> object:
    info = bddl_utils.get_problem_info(bddl)
    return TASK_MAPPING[info["problem_name"]](
        bddl_file_name=bddl, robots=["Panda"], controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False, has_offscreen_renderer=True, camera_names=["agentview", "robot0_eye_in_hand"],
        ignore_done=True, use_camera_obs=True, reward_shaping=True, camera_heights=IMG, camera_widths=IMG,
        control_freq=CONTROL_HZ)


def load_goal(path: str) -> tuple[dict[str, list[list[str]]], dict[str, list[int]]]:
    """goal.json -> (per-object predicate list, per-object task_step list), as RoboCerebra's load_actions_with_steps."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    goal: dict[str, list[list[str]]] = {}
    steps: dict[str, list[int]] = {}
    for obj, items in data.items():
        goal[obj] = [[it["state_pair"][0].lower(), *it["state_pair"][1:]] for it in items]
        steps[obj] = [int(it["task_step"]) for it in items]
    return goal, steps


def render_case(bench: str, case: str, out_dir: str, stride: int) -> CaseMeta:
    d = os.path.join(bench, case)
    bddl = glob.glob(os.path.join(d, "*.bddl"))[0]
    with h5py.File(os.path.join(d, "demo.hdf5"), "r") as f:
        states = f["data/demo_1/states"][()]
    with open(os.path.join(d, "task_description.json"), encoding="utf-8") as f:
        vocab = [s["step"].removeprefix("Step:").strip() for s in json.load(f)]
    goal, goal_steps = load_goal(os.path.join(d, "goal.json"))
    env = make_env(bddl)
    env.reset()
    done_step: list[int | None] = [None] * len(vocab)
    agent, wrist, state, step = [], [], [], []
    for i, s in enumerate(states):
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        env._update_observables(force=True)
        env._check_success(goal)
        for obj, idxs in goal_steps.items():
            for k, ts in enumerate(idxs):
                if k < env._state_progress[obj] and ts < len(done_step) and done_step[ts] is None:
                    done_step[ts] = i
        if i % stride == 0:
            o = env._get_observations()
            agent.append(o["agentview_image"][::-1, ::-1])
            wrist.append(o["robot0_eye_in_hand_image"][::-1, ::-1])
            state.append(np.concatenate([o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]),
                                         o["robot0_gripper_qpos"]]).astype(np.float32))
            step.append(i)
    env.close()
    name = case.replace("/", "_")
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), agent=np.stack(agent), wrist=np.stack(wrist),
                        state=np.stack(state), step=np.asarray(step, dtype=np.int32))
    task = bddl_utils.get_problem_info(bddl)["language_instruction"]
    meta = CaseMeta(case, str(task), vocab, done_step, len(states), CONTROL_HZ, stride, len(step))
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=1)
    return meta


def main() -> None:
    bench, out_dir, stride, cases = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    os.makedirs(out_dir, exist_ok=True)
    for case in cases:
        m = render_case(bench, case, out_dir, stride)
        print(f"[render] {m.case}: steps={m.n_steps} ({m.n_steps / m.control_hz:.0f} s) frames={m.n_frames} "
              f"subtasks={len(m.vocab)} done_step={m.subtask_done_step}", flush=True)


if __name__ == "__main__":
    main()
