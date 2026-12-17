"""Interface of a gate consulted before each planner decode step (QwenVlBackend.decode_gate)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class GateCounters:
    steps: int = 0
    waits: int = 0
    wait_s: float = 0.0
    forced: int = 0      # steps run inside a busy window because the freshness budget was exhausted


class StepGate(Protocol):
    def start_call(self, t_snapshot: float) -> None:
        """A planner call whose input snapshot was taken at `t_snapshot` (time.time()) begins."""

    def before_step(self) -> float:
        """Block until the next decode step may start; return the seconds waited."""

    def after_step(self, step_s: float) -> None:
        """A decode step took `step_s` seconds."""

    def end_call(self) -> None:
        """The current call's decode finished."""

    def counters(self) -> GateCounters:
        """Totals over all calls so far."""
