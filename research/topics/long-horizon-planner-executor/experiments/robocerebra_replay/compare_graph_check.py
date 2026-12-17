"""Summarise check_graph_fix.py runs: per run and pass, graphs recorded per call, prefill / decode / L medians over
calls that recorded no graph, and replies against a reference run (same pass and t).

usage: python compare_graph_check.py REF_JSONL RUN_JSONL [RUN_JSONL ...]
"""
from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Call:
    pass_name: str
    t: float
    input_tokens: int
    output_tokens: int
    prefill_ms: float
    decode_ms: float
    L_ms: float
    graphs: dict[str, int]
    answer: str


def load(path: str) -> list[Call]:
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] != "call":
            continue
        out.append(Call(r["pass"], r["t"], r["input_tokens"], r["output_tokens"], r["prefill_ms"], r["decode_ms"],
                        r["L_ms"], r["graphs"], r["answer"]))
    return out


def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def main() -> None:
    ref = {(c.pass_name, c.t): c for c in load(sys.argv[1])}
    for path in sys.argv[1:]:
        calls = load(path)
        print(f"== {path}")
        for p in ("A", "B", "C"):
            cs = [c for c in calls if c.pass_name == p]
            if not cs:
                print(f"  pass {p}: no calls")
                continue
            rec = [sum(c.graphs.values()) for c in cs]
            clean = [c for c in cs if not c.graphs]
            same = [c for c in cs if (p, c.t) in ref]
            match = sum(1 for c in same if ref[(p, c.t)].answer == c.answer)
            print(f"  pass {p}: calls {len(cs)}, graphs recorded total {sum(rec)}, calls recording {sum(1 for r in rec if r)}, "
                  f"max per call {max(rec)}; no-recording calls {len(clean)}: prefill {med([c.prefill_ms for c in clean]):.0f} "
                  f"decode {med([c.decode_ms for c in clean]):.0f} L {med([c.L_ms for c in clean]):.0f} ms, "
                  f"out tok {med([c.output_tokens for c in clean]):.0f}, decode ms/tok "
                  f"{med([c.decode_ms / max(1, c.output_tokens) for c in clean]):.1f}; "
                  f"all calls L max {max(c.L_ms for c in cs):.0f} ms; replies equal to ref {match}/{len(same)}")


if __name__ == "__main__":
    main()
