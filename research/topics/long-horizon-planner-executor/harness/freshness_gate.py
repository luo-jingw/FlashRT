"""EdgePace-style gate before each planner decode step: hold for the executor's busy window unless the output's
freshness budget is exhausted (re-implementation of EdgePace, arXiv 2610.37307, Algorithm 1, at decode-step
granularity).

Mapping to EdgePace:
- deadline urgency U: the step would overlap the executor's next busy window [release, release + W)
  (executor_schedule.ExecutorSchedule); EdgePace's CPU-PMU memory-pressure terms D and S have no counterpart for a GPU
  foreground and are left out, so rho = U and the thresholds reduce to HOLD (U = 1) or run (U = 0);
- freshness flag F: L_fresh = t_snapshot + window - now - remaining, remaining = estimated remaining steps x step
  duration; F = 1 when L_fresh <= 0, which forces the step to run (EdgePace forces ADMIT when F = 1);
- HOLD waits until the window ends (EdgePace re-checks every 1 ms; here the wait is computed in one go because the
  window end is known).
Estimates: step duration and steps per call are EWMAs kept across calls.
"""
from __future__ import annotations

import time

from executor_schedule import ExecutorSchedule
from step_gate import GateCounters


class FreshnessGate:
    def __init__(self, schedule: ExecutorSchedule, window_s: float, alpha: float = 0.3,
                 initial_step_s: float = 0.085, initial_steps: float = 6.0) -> None:
        self.schedule = schedule
        self.window_s = window_s
        self.alpha = alpha
        self.step_s = initial_step_s
        self.steps_per_call = initial_steps
        self.t_snapshot = 0.0
        self.call_steps = 0
        self.total = GateCounters()
        self.forced = 0

    def start_call(self, t_snapshot: float) -> None:
        self.t_snapshot = t_snapshot
        self.call_steps = 0

    def decide(self, now: float) -> float:
        """Seconds to wait before a step starting at `now` (0: start now)."""
        ws, we = self.schedule.next_window(now)
        if not (now < we and now + self.step_s > ws):
            return 0.0
        remaining = max(self.steps_per_call - self.call_steps, 1.0) * self.step_s
        if self.t_snapshot + self.window_s - now - remaining <= 0:
            self.forced += 1
            return 0.0
        return we - now

    def before_step(self) -> float:
        wait = self.decide(time.time())
        if wait > 0:
            time.sleep(wait)
            self.total.waits += 1
            self.total.wait_s += wait
        self.total.steps += 1
        self.call_steps += 1
        return wait

    def after_step(self, step_s: float) -> None:
        self.step_s = (1 - self.alpha) * self.step_s + self.alpha * step_s

    def end_call(self) -> None:
        self.steps_per_call = (1 - self.alpha) * self.steps_per_call + self.alpha * self.call_steps

    def counters(self) -> GateCounters:
        return GateCounters(self.total.steps, self.total.waits, self.total.wait_s, self.forced)
