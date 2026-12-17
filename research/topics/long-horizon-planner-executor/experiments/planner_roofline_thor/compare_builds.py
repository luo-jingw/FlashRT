"""Before / after comparison of two kernel builds on the same planner replay.

From nsys (the profiled call): kernel time per stage and per category, and the rows of the kernels an option targets.
From the replay log (all calls): prefill / decode / L medians and p99 over the timed calls.

usage: PYTHONPATH=../robocerebra_replay python compare_builds.py OUT.json LABEL:BASE.sqlite:BASE.jsonl:OPT.sqlite:OPT.jsonl ...
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from kernel_table import nsys_times

# Kernels each option replaces, by short name (kernel_table.short).
TARGETS: dict[str, list[str]] = {
    "A: FP4 GEMM": ["device_kernel"],
    "E: causal conv": ["causal_conv1d_update_chunk_parallel_gqa_kernel"],
}


@dataclass(frozen=True)
class StageRow:
    scenario: str
    stage: str
    base_ms: float
    opt_ms: float


@dataclass(frozen=True)
class TargetRow:
    scenario: str
    stage: str
    option: str
    base_ms: float
    opt_ms: float
    base_launches: int
    opt_launches: int


@dataclass(frozen=True)
class ReplayStats:
    scenario: str
    build: str
    calls: int
    prefill_p50: float
    decode_p50: float
    L_p50: float
    L_p99: float
    output_tokens_mean: float


def stage_kernel_ms(path: Path) -> tuple[dict[str, float], dict[tuple[str, str], tuple[int, float]]]:
    t = nsys_times(path)
    stages: dict[str, float] = defaultdict(float)
    names: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    for (stage, name, _grid), (n, ms, _cat) in t.items():
        stages[stage] += ms
        names[(stage, name)][0] += n
        names[(stage, name)][1] += ms
    return dict(stages), {k: (int(v[0]), v[1]) for k, v in names.items()}


def replay_stats(scenario: str, build: str, path: Path) -> ReplayStats:
    calls = [json.loads(l) for l in path.open() if '"kind": "call"' in l]
    calls = calls[1:]  # first timed call reads cold caches
    L = sorted(c["L_s"] * 1e3 for c in calls)
    p99 = L[min(len(L) - 1, int(round(0.99 * (len(L) - 1))))]
    return ReplayStats(scenario, build, len(calls), statistics.median(c["prefill_ms"] for c in calls),
                       statistics.median(c["decode_ms"] for c in calls), statistics.median(L), p99,
                       statistics.mean(c["output_tokens"] for c in calls))


def main() -> None:
    out = Path(sys.argv[1])
    stage_rows: list[StageRow] = []
    target_rows: list[TargetRow] = []
    replay: list[ReplayStats] = []
    for spec in sys.argv[2:]:
        label, bs, bj, os_, oj = spec.split(":")
        sb, nb = stage_kernel_ms(Path(bs))
        so, no = stage_kernel_ms(Path(os_))
        for stage in sorted(set(sb) | set(so)):
            stage_rows.append(StageRow(label, stage, sb.get(stage, 0.0), so.get(stage, 0.0)))
            for opt, names in TARGETS.items():
                b = [nb[(stage, n)] for n in names if (stage, n) in nb]
                o = [no[(stage, n)] for n in names if (stage, n) in no]
                target_rows.append(TargetRow(label, stage, opt, sum(x[1] for x in b), sum(x[1] for x in o),
                                             sum(x[0] for x in b), sum(x[0] for x in o)))
        replay.append(replay_stats(label, "base", Path(bj)))
        replay.append(replay_stats(label, "opt", Path(oj)))
    for r in stage_rows:
        print(f"{r.scenario:10s} {r.stage:10s} kernels {r.base_ms:8.1f} -> {r.opt_ms:8.1f} ms ({r.opt_ms - r.base_ms:+.1f})")
    for r in target_rows:
        if r.base_ms or r.opt_ms:
            print(f"{r.scenario:10s} {r.stage:10s} {r.option:16s} {r.base_ms:8.1f} -> {r.opt_ms:8.1f} ms "
                  f"({r.opt_ms - r.base_ms:+.1f}), launches {r.base_launches} / {r.opt_launches}")
    for r in replay:
        print(f"{r.scenario:10s} {r.build:5s} calls {r.calls:3d} prefill p50 {r.prefill_p50:7.1f} decode p50 "
              f"{r.decode_p50:7.1f} L p50 {r.L_p50:7.1f} p99 {r.L_p99:7.1f} out tok {r.output_tokens_mean:.1f}")
    out.write_text(json.dumps({"stages": [asdict(r) for r in stage_rows], "targets": [asdict(r) for r in target_rows],
                               "replay": [asdict(r) for r in replay]}, indent=1))


if __name__ == "__main__":
    main()
