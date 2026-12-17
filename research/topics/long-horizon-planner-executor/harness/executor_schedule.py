"""The executor's release schedule as seen from the planner process.

The executor releases a tick every `period_s` from the shared start `t0` (replay_case.StartBarrier); each tick is
given the window [release, release + busy_s) in which the planner should not start bandwidth- or SM-heavy work.
The schedule is computed, not observed: both processes read the same t0 and the executor's period is fixed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutorSchedule:
    t0: float
    period_s: float
    busy_s: float

    def next_window(self, now: float) -> tuple[float, float]:
        """(start, end) of the window containing `now`, or of the next one if `now` is outside every window."""
        k = math.floor((now - self.t0) / self.period_s)
        start = self.t0 + k * self.period_s
        if now < start + self.busy_s:
            return start, start + self.busy_s
        return start + self.period_s, start + self.period_s + self.busy_s
