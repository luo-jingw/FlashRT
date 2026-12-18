"""Unified bytes model: calibrate co-location sensitivities on the matched co-runner control, validate on the replay
cells, and predict the three directions of the plan (gating, Spool, L2-sized chunks).

Usage: python3 fit_model.py OUT_JSON   (run from this directory)
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field

HERE_MATCHED = "../l2_corun_matched/data/matched.json"
REPLAY_ALONE = "../robocerebra_replay/analysis_grid1209r14_grid_n{n}.json"
REPLAY_COLOC = "data/ep_n{n}.json"
CASE = "Memory_Exploration_case1"
PERIOD_MS = 250.0
YIELD_W_MS = 55.0             # gate55 window, ../decode_gate/
FRAME_INTERVAL_S = 0.5        # recent frames aligned to a 0.5 s grid (replay default since round 14)
AFFINE_MAP_GB = 0.151         # per frame block, bf16, notes/line1_survey.md
COLD_MS_PER_GB = 14.0 / 7.9   # alone: +7.9 GB DRAM reads cost +14 ms (l2_hit_profile, P8c vs P8s)

# DRAM read bytes from single-pass ncu (l2_hit_profile/data, components.json and analyze_l2_hit.py)
PREFILL_GB = {8: 32.79, 32: 112.58}
PREFILL_TOKENS = {8: 1564.0, 32: 4465.0}
ACT_QUANT_GB = {8: 4.96, 32: 20.09}      # MLP activation quantization, the largest > L2 intermediate
DECODE_GB_PER_MS = 5.99 / 33.0           # D8s, first 420 decode kernels
EXEC_GB_PER_TICK = 6.31                  # E1s
COPY_READ_SHARE = 0.5                    # the copy co-runner counts read + write bytes equally


@dataclass
class Sensitivity:
    resid: float      # SM-residency term (planner: fraction of alone time; executor: ms per tick)
    per_gbps: float   # extra per GB/s of co-runner DRAM reads (same unit as resid)


@dataclass
class Cell:
    n: int
    arm: str
    tokens: float
    L_s: float
    vit_ms: float
    prefill_ms: float
    decode_ms: float
    staleness_p99_s: float
    tick_prefill_p50: float
    tick_decode_p50: float


@dataclass
class Validation:
    n: int
    arm: str
    prefill_ratio_meas: float
    prefill_ratio_model: float
    tick_prefill_meas: float
    tick_prefill_model: float
    tick_decode_meas: float
    tick_decode_model: float
    staleness_over_L: float


@dataclass
class Prediction:
    n: int
    direction: str
    L_s: float
    staleness_p99_s: float
    tick_prefill_p50: float
    note: str


@dataclass
class Result:
    planner: Sensitivity
    executor: Sensitivity
    exec_alone_tick_p50: float
    validation: list[Validation] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)


def p50(d: dict, key: str, q: str = "p50") -> float:
    return float((d.get(key) or {}).get(q) or 0.0)


def load_cell(path: str, arm: str, n: int) -> Cell:
    v = json.load(open(path))[f"{CASE}/{arm}"]
    ph = v.get("exec_total_ms_by_planner_phase", {})
    return Cell(n=n, arm=arm, tokens=p50(v, "planner_input_tokens"), L_s=p50(v, "planner_L_s"),
                vit_ms=p50(v, "planner_vit_ms"), prefill_ms=p50(v, "planner_prefill_ms"),
                decode_ms=p50(v, "planner_decode_ms"), staleness_p99_s=p50(v, "instruction_staleness_s", "p99"),
                tick_prefill_p50=float(ph.get("prefill", {}).get("p50", 0.0)),
                tick_decode_p50=float(ph.get("decode", {}).get("p50", 0.0)))


def prefill_gb(tokens: float) -> float:
    t8, t32 = PREFILL_TOKENS[8], PREFILL_TOKENS[32]
    return PREFILL_GB[8] + (PREFILL_GB[32] - PREFILL_GB[8]) * (tokens - t8) / (t32 - t8)


def calibrate(m: dict) -> tuple[Sensitivity, Sensitivity, float]:
    def wall(arm: str) -> float:
        w = m["planner"][arm]["wall_ms"]
        return sum(w) / len(w)
    none = (wall("none") + wall("none2")) / 2
    r_p = wall("sleep") / none - 1.0
    b_p = m["corunner"]["P_dram"]["median_gbps"] * COPY_READ_SHARE
    k_p = (wall("dram") / none - 1.0 - r_p) / b_p
    e = m["executor"]
    e_none = (e["none"]["tick_ms_median"] + e["none2"]["tick_ms_median"]) / 2
    r_e = e["sleep"]["tick_ms_median"] - e_none
    b_e = m["corunner"]["E_dram"]["median_gbps"] * COPY_READ_SHARE
    k_e = (e["dram"]["tick_ms_median"] - e_none - r_e) / b_e
    return Sensitivity(r_p, k_p), Sensitivity(r_e, k_e), e_none


def validate(alone: Cell, coloc: Cell, sp: Sensitivity, se: Sensitivity, e_none: float) -> Validation:
    b_exec = EXEC_GB_PER_TICK / coloc.tick_prefill_p50 * 1e3          # executor reads during its busy window
    phi = coloc.tick_prefill_p50 / PERIOD_MS
    ratio_model = 1.0 + phi * (sp.resid + sp.per_gbps * b_exec)
    b_prefill = prefill_gb(coloc.tokens) / coloc.prefill_ms * 1e3
    b_decode = DECODE_GB_PER_MS * 1e3 * alone.decode_ms / coloc.decode_ms
    return Validation(n=coloc.n, arm=coloc.arm, prefill_ratio_meas=coloc.prefill_ms / alone.prefill_ms,
                      prefill_ratio_model=ratio_model, tick_prefill_meas=coloc.tick_prefill_p50,
                      tick_prefill_model=e_none + se.resid + se.per_gbps * b_prefill,
                      tick_decode_meas=coloc.tick_decode_p50,
                      tick_decode_model=e_none + se.resid + se.per_gbps * b_decode,
                      staleness_over_L=coloc.staleness_p99_s / coloc.L_s)


def predict(n: int, alone: Cell, base: Cell, gate: Cell, se: Sensitivity, e_none: float) -> list[Prediction]:
    other_ms = base.L_s * 1e3 - base.vit_ms - base.prefill_ms - base.decode_ms
    out = [Prediction(n, "baseline (green8, measured)", base.L_s, base.staleness_p99_s, base.tick_prefill_p50, "")]
    # Phase 3: prefill and decode both yield a W window per period; prefill runs alone-speed outside it.
    pf_gated = alone.prefill_ms / (1.0 - YIELD_W_MS / PERIOD_MS)
    L3 = (gate.vit_ms + pf_gated + gate.decode_ms + (gate.L_s * 1e3 - gate.vit_ms - gate.prefill_ms - gate.decode_ms)) / 1e3
    out.append(Prediction(n, "P3 gate prefill+decode", L3, 2 * L3, e_none,
                          f"prefill {pf_gated:.0f} ms vs {base.prefill_ms:.0f}; decode from gate55 arm"))
    # Phase 4: Spool, only frames that arrived during the previous call are prefilled (fixed point in L).
    ms_per_gb = base.prefill_ms / prefill_gb(base.tokens)
    for c_name, c in (("two-stack", 1.0), ("segment tree", math.log2(n))):
        L = base.L_s
        for _ in range(50):
            f_new = min(1.0, L / (FRAME_INTERVAL_S * n))
            maps_ms = c * AFFINE_MAP_GB * f_new * n * 3 * ms_per_gb   # read two maps, write one, per composition
            L = (base.vit_ms + base.prefill_ms * f_new + maps_ms + base.decode_ms + other_ms) / 1e3
        out.append(Prediction(n, f"P4 Spool ({c_name})", L, 2 * L, base.tick_prefill_p50,
                              f"new-frame fraction {f_new:.2f}, map traffic {maps_ms:.0f} ms; optimistic: "
                              "attention over surviving frames not counted"))
    # Phase 3 + 4: Spool prefill also yields (alone speed outside the window), decode from the gate55 arm.
    gate_other = gate.L_s * 1e3 - gate.vit_ms - gate.prefill_ms - gate.decode_ms
    ms_per_gb_alone = alone.prefill_ms / prefill_gb(alone.tokens)
    L = gate.L_s
    for _ in range(50):
        f_new = min(1.0, L / (FRAME_INTERVAL_S * n))
        maps_ms = AFFINE_MAP_GB * f_new * n * 3 * ms_per_gb_alone
        pf = (alone.prefill_ms * f_new + maps_ms) / (1.0 - YIELD_W_MS / PERIOD_MS)
        L = (gate.vit_ms + pf + gate.decode_ms + gate_other) / 1e3
    out.append(Prediction(n, "P3+P4 Spool (two-stack), gated", L, 2 * L, e_none,
                          f"new-frame fraction {f_new:.2f}, prefill {pf:.0f} ms, decode {gate.decode_ms:.0f} ms"))
    # Phase 5: chunks keep the MLP activation in L2; its DRAM reads disappear.
    gb = ACT_QUANT_GB[8] + (ACT_QUANT_GB[32] - ACT_QUANT_GB[8]) * (base.tokens - PREFILL_TOKENS[8]) / (
        PREFILL_TOKENS[32] - PREFILL_TOKENS[8])
    saved_ms = gb * COLD_MS_PER_GB
    L5 = base.L_s - saved_ms / 1e3
    d_tick = se.per_gbps * gb / base.prefill_ms * 1e3
    out.append(Prediction(n, "P5 L2-sized chunks", L5, 2 * L5, base.tick_prefill_p50 - d_tick,
                          f"-{gb:.1f} GB per call, -{saved_ms:.0f} ms prefill, -{d_tick:.1f} ms tick"))
    return out


def main() -> None:
    m = json.load(open(HERE_MATCHED))
    sp, se, e_none = calibrate(m)
    res = Result(planner=sp, executor=se, exec_alone_tick_p50=e_none)
    for n in (8, 12, 32):
        alone = load_cell(REPLAY_ALONE.format(n=n), "planner_alone", n)
        base = load_cell(REPLAY_COLOC.format(n=n), "coloc_mps_prio", n)
        g8 = load_cell(REPLAY_COLOC.format(n=n), "coloc_mps_prio_green8", n)
        gate = load_cell(REPLAY_COLOC.format(n=n), "coloc_mps_prio_green8_gate55", n)
        res.validation.append(validate(alone, base, sp, se, e_none))
        v = validate(alone, g8, sp, se, e_none)
        v.tick_decode_model = float("nan")   # decode limited to 8 SMs: residency differs from the calibration
        res.validation.append(v)
        v = validate(alone, gate, sp, se, e_none)
        v.tick_decode_model = float("nan")
        res.validation.append(v)
        res.predictions += predict(n, alone, g8, gate, se, e_none)
    v8 = res.validation[0]
    scale = (v8.prefill_ratio_meas - 1.0) / (v8.prefill_ratio_model - 1.0)
    print(f"planner sensitivity scale from the 8-frame baseline cell: {scale:.3f}")
    for v in res.validation:
        print(f"  n={v.n} {v.arm}: prefill ratio scaled model {1.0 + scale * (v.prefill_ratio_model - 1.0):.3f}"
              f" vs measured {v.prefill_ratio_meas:.3f}")
    print(f"planner  resid {sp.resid:.3f}  per GB/s {sp.per_gbps:.5f}")
    print(f"executor resid {se.resid:.1f} ms  per GB/s {se.per_gbps:.3f} ms  alone {e_none:.1f} ms")
    print("n  arm                               pf ratio meas/model   tick@pf meas/model   tick@dec meas/model  stale/L")
    for v in res.validation:
        print(f"{v.n:<3}{v.arm:<34}{v.prefill_ratio_meas:6.3f} / {v.prefill_ratio_model:6.3f}    "
              f"{v.tick_prefill_meas:6.1f} / {v.tick_prefill_model:6.1f}     "
              f"{v.tick_decode_meas:6.1f} / {v.tick_decode_model:6.1f}      {v.staleness_over_L:5.2f}")
    print()
    for p in res.predictions:
        print(f"{p.n:<3}{p.direction:<30} L {p.L_s:5.2f} s  stale99 {p.staleness_p99_s:5.2f} s  "
              f"tick@pf {p.tick_prefill_p50:5.1f}  {p.note}")
    json.dump(asdict(res), open(sys.argv[1], "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
