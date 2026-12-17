"""Executor process: a FlashRT executor model (`executor_models.py`, chosen by RCR_EXECUTOR = pi05 | imagewam) on a
replayed RoboCerebra demonstration, paced by the wall clock.

A tick is released every `tick_steps` control steps of the model (Pi0.5: 5 steps = 0.25 s at 20 Hz, openpi's LIBERO
replan_steps; ImageWAM: 10 steps = 0.5 s, ImageWAM's LIBERO replan_steps). At each tick the executor takes the
replayed frame of that moment (agent view + wrist, resized to 224), the robot state of that frame, and the current
instruction, and runs one `predict`. The actions are not executed: the replay drives the scene. Pi0.5 encodes the
state in its prompt, so every call re-sets the prompt; with FLASHRT_PI05_STATE_PROMPT_MODE=fixed that is one padded
graph, no recapture. ImageWAM re-encodes the instruction (Qwen3-4B) only when it changes; the warm-up sets every
sub-task of the vocabulary once, so each prompt length's graph is captured before the start.

Instruction source:
  oracle            the demonstration's own sub-task schedule (ReplayCase.oracle_subtask)
  planner:PATH      the latest decision line the planner process has appended to PATH (its `subtask` field); before
                    the first decision, the first sub-task of the vocabulary

Output, one JSON line per tick: release / start / end (time.time() seconds), late_ms (start - release), pre_ms (resize),
infer_ms (predict), total_ms, frame, instruction index, whether the instruction changed. The last line is a summary
(load and warm-up times, CUDA memory).

RCR_PROFILE_WINDOW=A:B opens the CUDA profiler range over replay seconds A..B (profile_window.py); each tick is an
NVTX range "tick".

usage: RCR_EXECUTOR=pi05|imagewam python executor_process.py CASE_NPZ CASE_JSON OUT_JSONL RUN_DIR SOURCE [WARMUP]
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from executor_models import load_executor
from profile_window import ProfileWindow
from replay_case import ReplayCase, StartBarrier

IMG = 224


@dataclass
class Tick:
    k: int
    release: float
    start: float
    end: float
    late_ms: float
    pre_ms: float
    infer_ms: float
    total_ms: float
    frame: int
    instruction: int
    changed: bool


class PlannerDecisions:
    """Tails the planner's JSONL: complete lines only; the latest decodable sub-task wins."""

    def __init__(self, path: str, vocab: list[str]) -> None:
        self.path, self.vocab = path, vocab
        self.buf = ""
        self.f = None
        self.current = 0

    def poll(self) -> int:
        if self.f is None:
            if not os.path.exists(self.path):
                return self.current
            self.f = open(self.path, encoding="utf-8")
        self.buf += self.f.read()
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            rec = json.loads(line)
            sub = rec.get("subtask")
            if rec.get("kind") in ("call", "decision") and sub in self.vocab:
                self.current = self.vocab.index(sub)
        return self.current


def to_input(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((IMG, IMG), Image.BILINEAR))


def main() -> None:
    npz, js, out_path, run_dir, source = sys.argv[1:6]
    warmup = int(sys.argv[6]) if len(sys.argv) > 6 else 300
    case = ReplayCase(npz, js)
    vocab = case.meta.vocab
    import torch  # noqa: E402  (after argument parsing; loads CUDA)

    t_load = time.perf_counter()
    model = load_executor(os.environ["RCR_EXECUTOR"])
    load_s = time.perf_counter() - t_load
    t_w = time.perf_counter()
    for i in range(warmup):
        f = (i * 37) % case.meta.n_frames
        model.predict([to_input(case.agent[f]), to_input(case.wrist[f])], vocab[i % len(vocab)], case.state[f])
    warm_s = time.perf_counter() - t_w
    torch.cuda.reset_peak_memory_stats()
    decisions = PlannerDecisions(source.split(":", 1)[1], vocab) if source.startswith("planner:") else None
    print(f"[executor] load {load_s:.1f}s warmup {warmup} calls {warm_s:.1f}s; waiting for start", flush=True)

    window = ProfileWindow(os.environ.get("RCR_PROFILE_WINDOW", ""))
    t0 = StartBarrier(run_dir, "executor").ready_and_wait()
    period = model.tick_steps / case.meta.control_hz
    prev_instr = -1
    k = 0
    with open(out_path, "w", encoding="utf-8") as out:
        while True:
            release = t0 + k * period
            if release - t0 > case.duration_s:
                break
            delay = release - time.time()
            if delay > 0:
                time.sleep(delay)
            start = time.time()
            t_rel = start - t0
            window.at(t_rel)
            instr = decisions.poll() if decisions is not None else case.oracle_subtask(t_rel)
            f = case.frame_at(t_rel)
            a = time.perf_counter()
            imgs = [to_input(case.agent[f]), to_input(case.wrist[f])]
            b = time.perf_counter()
            torch.cuda.nvtx.range_push("tick")
            model.predict(imgs, vocab[instr], case.state[f])
            torch.cuda.nvtx.range_pop()
            c = time.perf_counter()
            end = time.time()
            rec = Tick(k, release, start, end, (start - release) * 1e3, (b - a) * 1e3, (c - b) * 1e3, (c - a) * 1e3,
                       f, instr, instr != prev_instr)
            out.write(json.dumps({"kind": "tick", **asdict(rec)}) + "\n")
            prev_instr = instr
            k += 1
        window.close()
        summary = {"kind": "summary", "executor": model.name, "load_s": load_s, "warmup_calls": warmup, "warmup_s": warm_s, "ticks": k,
                   "period_s": period, "t0": t0, "cuda_max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "cuda_max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                   "state_prompt_mode": os.environ.get("FLASHRT_PI05_STATE_PROMPT_MODE", "")}
        out.write(json.dumps(summary) + "\n")
    print(f"[executor] done {k} ticks", flush=True)


if __name__ == "__main__":
    main()
