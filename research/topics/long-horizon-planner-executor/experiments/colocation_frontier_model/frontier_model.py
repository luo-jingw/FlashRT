"""Offline model: executor period T against executor tick and planner L for three scheduler arms (Thor, pi0.5, n8).

Inputs are measured values (README, "Inputs"); the model only extrapolates them over T.
- green8: decode on an 8-SM green partition, no gate. Tick p99 = max(prefill-overlap 72, decode-overlap 74) ms,
  independent of T. L grows with the executor duty (tick / T): L = L_alone + K * duty, K fitted at T = 250.
- gate: green8 plus the decode gate (window W = 55 ms). Decode-overlap ticks fall to the alone tick; prefill-overlap
  ticks stay 72 ms. Decode makes progress only in free windows of T - W; steps of s ms are indivisible.
- gate+pf: gate plus prefill yielding at layer boundaries (quantum q_pf = 10 ms). All ticks are alone ticks.
A tick misses if it exceeds the deadline, taken equal to the period T.

usage: python frontier_model.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TICK_ALONE_P99 = 52.0     # ms, exec_alone (coloc_profile)
TICK_PF_OVL = 72.0        # ms, prefill-overlap p99, green8
TICK_DEC_OVL = 74.0       # ms, decode-overlap p99, green8
L_ALONE = 1.03            # s, planner alone L p50 at n8 (robocerebra_replay round 12)
L_GREEN8_T250 = 1.29      # s, green8 at T = 250 ms
PREFILL_MS = 670.0        # co-located prefill p50, n8
OTHER_MS = 60.0           # preprocess + ViT
STEPS = 4                 # decode steps per call, n8 trace
W = 55.0                  # gate window
Q_PF = 10.0               # prefill layer quantum, co-located


@dataclass(frozen=True)
class Point:
    arm: str
    period_ms: float
    tick_p99_ms: float
    misses: bool
    l_s: float            # inf when the planner cannot progress


def duty(t: float, tick: float) -> float:
    return min(tick / t, 1.0)


def gated_decode_ms(t: float, s: float) -> float:
    k = math.floor((t - W) / s)
    if k < 1:
        return math.inf
    periods = STEPS / k
    return (math.ceil(periods) - 1) * t + (STEPS - (math.ceil(periods) - 1) * k) * s + W / 2


def points(t: float, s: float) -> list[Point]:
    k_l = (L_GREEN8_T250 - L_ALONE) / duty(250.0, TICK_DEC_OVL)
    g8_tick = max(TICK_PF_OVL, TICK_DEC_OVL)
    l_g8 = L_ALONE + k_l * duty(t, g8_tick)
    dec = gated_decode_ms(t, s)
    pf_share = PREFILL_MS / 1e3 + OTHER_MS / 1e3
    l_gate = pf_share + dec / 1e3 + (k_l * duty(t, TICK_PF_OVL) * PREFILL_MS / (PREFILL_MS + STEPS * s))
    pf_free = (t - W) / t
    pf_gated = (PREFILL_MS / 1.2) / pf_free + (PREFILL_MS / 1.2) / (t - W) * Q_PF / 2 if pf_free > 0 else math.inf
    l_full = (pf_gated + OTHER_MS + dec) / 1e3
    return [Point("green8", t, g8_tick, g8_tick > t, round(l_g8, 2)),
            Point("gate", t, max(TICK_PF_OVL, TICK_ALONE_P99), max(TICK_PF_OVL, TICK_ALONE_P99) > t, round(l_gate, 2)),
            Point("gate+pf", t, TICK_ALONE_P99, TICK_ALONE_P99 > t, round(l_full, 2))]


def main() -> None:
    for s in (85.0, 93.0):
        print(f"\nstep s = {s} ms")
        print("T ms | green8 tick/miss/L | gate tick/miss/L | gate+pf tick/miss/L")
        for t in (80, 100, 125, 150, 175, 200, 250, 500):
            ps = points(float(t), s)
            print(f"{t:4d} | " + " | ".join(f"{p.tick_p99_ms:.0f}/{'MISS' if p.misses else 'ok'}/{p.l_s}" for p in ps))


if __name__ == "__main__":
    main()
