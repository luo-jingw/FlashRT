"""One rendered RoboCerebra demonstration (render_demos.py output) replayed against the wall clock, and the start
barrier shared by the executor and planner processes.

Replay time t (seconds since the shared start) maps to control step round(t * control_hz) and to the latest stored
frame at or before that step. Both processes read the same files and the same start time, so they see the same frame
at the same moment without passing images between processes.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplayMeta:
    case: str
    task: str
    vocab: list[str]
    subtask_done_step: list[int | None]
    n_steps: int
    control_hz: int
    stride: int
    n_frames: int


class ReplayCase:
    def __init__(self, npz_path: str, json_path: str) -> None:
        with open(json_path, encoding="utf-8") as f:
            self.meta = ReplayMeta(**json.load(f))
        z = np.load(npz_path)
        self.agent: np.ndarray = z["agent"]
        self.wrist: np.ndarray = z["wrist"]
        self.state: np.ndarray = z["state"]
        self.step: np.ndarray = z["step"]
        self.duration_s = self.meta.n_steps / self.meta.control_hz

    def frame_at(self, t_s: float) -> int:
        """Index of the latest stored frame at or before replay time t_s."""
        step = int(t_s * self.meta.control_hz)
        return max(0, min(step // self.meta.stride, len(self.step) - 1))

    def frame_time(self, i: int) -> float:
        return float(self.step[i]) / self.meta.control_hz

    def subtask_bounds_s(self) -> list[float]:
        """End time of each sub-task for the oracle instruction schedule. A sub-task whose goal predicate never held
        in the demonstration (None) ends midway between the neighbouring known ends; the last one ends at the end."""
        done = self.meta.subtask_done_step
        n = len(done)
        known = [(k, d / self.meta.control_hz) for k, d in enumerate(done) if d is not None]
        out: list[float] = []
        for k in range(n):
            if done[k] is not None:
                out.append(done[k] / self.meta.control_hz)
                continue
            prev = max([t for j, t in known if j < k], default=0.0)
            nxt = min([t for j, t in known if j > k], default=self.duration_s)
            out.append(prev + (nxt - prev) / 2)
        for k in range(1, n):
            out[k] = max(out[k], out[k - 1])
        return out

    def oracle_subtask(self, t_s: float) -> int:
        bounds = self.subtask_bounds_s()
        for k, b in enumerate(bounds):
            if t_s < b:
                return k
        return len(bounds) - 1


class StartBarrier:
    """Files in RUN_DIR: `<role>.ready` written by each process after load and warm-up; `start` holds the shared
    start time (time.time() seconds), written by the launcher once every expected role is ready."""

    def __init__(self, run_dir: str, role: str) -> None:
        self.run_dir, self.role = run_dir, role

    def ready_and_wait(self, poll_s: float = 0.05) -> float:
        with open(os.path.join(self.run_dir, f"{self.role}.ready"), "w") as f:
            f.write(f"{time.time():.6f}\n")
        path = os.path.join(self.run_dir, "start")
        while not os.path.exists(path):
            time.sleep(poll_s)
        while True:
            with open(path) as f:
                txt = f.read().strip()
            if txt:
                t0 = float(txt)
                break
            time.sleep(poll_s)
        while time.time() < t0:
            time.sleep(min(poll_s, max(0.0, t0 - time.time())))
        return t0
