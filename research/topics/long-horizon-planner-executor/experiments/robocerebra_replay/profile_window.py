"""CUDA profiler range over a window of replay time, for nsys --capture-range=cudaProfilerApi in both the executor
and the planner process, so the two reports cover the same seconds of the same replay.

RCR_PROFILE_WINDOW=A:B (seconds after the shared start; empty: off). `at(t_rel)` is called before each tick / call:
the range opens at the first one with t_rel >= A and closes at the first one with t_rel >= B.
"""
from __future__ import annotations

import torch


class ProfileWindow:
    def __init__(self, spec: str) -> None:
        self.enabled = bool(spec)
        self.begin_s, self.end_s = (float(v) for v in spec.split(":")) if spec else (0.0, 0.0)
        self.state = "before"

    def at(self, t_rel: float) -> None:
        if not self.enabled:
            return
        if self.state == "before" and t_rel >= self.begin_s:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            self.state = "open"
        elif self.state == "open" and t_rel >= self.end_s:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            self.state = "closed"

    def close(self) -> None:
        if self.state == "open":
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            self.state = "closed"
