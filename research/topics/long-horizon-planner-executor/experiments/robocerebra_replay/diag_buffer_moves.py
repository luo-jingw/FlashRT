"""Which frontend buffers move while MemER prompts grow, and which graph caches each call records into.

Runs the planner's unpaced pass over one case (a call every DT seconds of replay time) with no sizing call. Before
the pass and after every call it records the device address of every tensor held by the language-model frontend and
its attention backend (attributes, and tensors inside dict / list attributes). An address that changes is a buffer
reallocated during the pass; graphs recorded before the change and replayed after it read freed memory. Per call it
also prints the growth of each `_captured_*` graph cache. After the pass it replays the first call of the case again,
the step that failed with an illegal address in the replay experiment.

usage: python diag_buffer_moves.py thor CASE_NPZ CASE_JSON DT_S
"""
from __future__ import annotations

import os
import sys

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness")
sys.path.insert(0, HARNESS)

from memer_planner import MemerPlanner  # noqa: E402
from qwen_backend import QwenVlBackend  # noqa: E402
from planner_process import CAMERAS, LEAD_S, MAX_NEW_TOKENS, N_RECENT, RECENT_STRIDE_S, snapshot  # noqa: E402
from replay_case import ReplayCase  # noqa: E402


def tensor_addresses(obj: object, prefix: str) -> dict[str, tuple[int, tuple[int, ...]]]:
    import torch

    out: dict[str, tuple[int, tuple[int, ...]]] = {}
    for name, val in vars(obj).items():
        if name.startswith("_captured"):
            continue
        key = f"{prefix}.{name}"
        if isinstance(val, torch.Tensor) and val.is_cuda:
            out[key] = (val.data_ptr(), tuple(val.shape))
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    out[f"{key}[{k!r}]"] = (v.data_ptr(), tuple(v.shape))
        elif isinstance(val, (list, tuple)):
            for i, v in enumerate(val):
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    out[f"{key}[{i}]"] = (v.data_ptr(), tuple(v.shape))
    return out


def all_addresses(llm: object) -> dict[str, tuple[int, tuple[int, ...]]]:
    out = tensor_addresses(llm, "llm")
    attn = vars(llm).get("_attn")
    if attn is not None:
        out.update(tensor_addresses(attn, "attn"))
    return out


def graph_counts(llm: object) -> dict[str, int]:
    return {k: len(v) for k, v in vars(llm).items() if k.startswith("_captured") and isinstance(v, dict)}


def main() -> None:
    frontend, npz, js, dt_s = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    case = ReplayCase(npz, js)
    backend = QwenVlBackend(frontend)
    planner = MemerPlanner(backend, lambda _task: list(case.meta.vocab), CAMERAS, n_recent=N_RECENT,
                           recent_stride_s=RECENT_STRIDE_S, lead_s=LEAD_S, thinking=False,
                           max_new_tokens=MAX_NEW_TOKENS)
    llm = backend.llm
    planner.reset(case.meta.task)
    addr = all_addresses(llm)
    graphs = graph_counts(llm)
    print(f"[diag] tensors tracked {len(addr)}", flush=True)
    t = dt_s
    i = 0
    while t <= case.duration_s:
        planner.decide(snapshot(case, t))
        g = planner.last_generation
        assert g is not None
        now = all_addresses(llm)
        moved = [(k, addr[k][1], v[1]) for k, v in now.items() if k in addr and addr[k][0] != v[0]]
        new = [k for k in now if k not in addr]
        now_graphs = graph_counts(llm)
        grown = {k: now_graphs[k] - graphs.get(k, 0) for k in now_graphs if now_graphs[k] != graphs.get(k, 0)}
        print(f"[diag] call {i} t={t:.1f} in={g.input_tokens} out={g.output_tokens} graphs+{grown} "
              f"moved={moved} new={new}", flush=True)
        addr, graphs = now, now_graphs
        t += dt_s
        i += 1
    planner.reset(case.meta.task)
    print("[diag] replaying the first call", flush=True)
    planner.decide(snapshot(case, dt_s))
    g = planner.last_generation
    assert g is not None
    print(f"[diag] first call again ok in={g.input_tokens} out={g.output_tokens}", flush=True)


if __name__ == "__main__":
    main()
