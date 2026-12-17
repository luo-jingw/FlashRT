"""Gate before each planner decode step: do not start a step that would overlap the executor's next busy window.

Rule, with d the estimated step duration (EWMA of measured steps) and (ws, we) = schedule.next_window(now):
if now < we and now + d > ws, sleep until we; otherwise start now. A step that starts inside a window (because d did
not fit before it) waits for the window's end. The estimate is kept across calls.
"""
from __future__ import annotations

import time

from executor_schedule import ExecutorSchedule
from step_gate import GateCounters


class DecodeGate:
    def __init__(self, schedule: ExecutorSchedule, alpha: float = 0.3, initial_step_s: float = 0.08) -> None:
        self.schedule = schedule
        self.alpha = alpha
        self.step_s = initial_step_s
        self.total = GateCounters()

    def start_call(self, t_snapshot: float) -> None:
        """No per-call state: the rule depends only on the executor's schedule."""

    def end_call(self) -> None:
        """No per-call state."""

    def decide(self, now: float) -> float:
        """Seconds to wait before a step starting at `now` (0: start now)."""
        ws, we = self.schedule.next_window(now)
        if now < we and now + self.step_s > ws:
            return we - now
        return 0.0

    def before_step(self) -> float:
        wait = self.decide(time.time())
        if wait > 0:
            time.sleep(wait)
            self.total.waits += 1
            self.total.wait_s += wait
        self.total.steps += 1
        return wait

    def after_step(self, step_s: float) -> None:
        self.step_s = (1 - self.alpha) * self.step_s + self.alpha * step_s

    def counters(self) -> GateCounters:
        return GateCounters(self.total.steps, self.total.waits, self.total.wait_s)
