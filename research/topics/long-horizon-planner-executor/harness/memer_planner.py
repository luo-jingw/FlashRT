"""MemER high level as a `Planner`: each call sees the latest RECENT frames (sampled every `recent_stride_s`) and the
keyframe memory, names the current sub-task, and nominates keyframes that join the memory. A reply that cannot be
parsed, or names a sub-task outside the vocabulary, keeps the current instruction (status "keep")."""
from __future__ import annotations

import math
from collections.abc import Callable

from memer_memory import KeyframeMemory
from memer_prompt import ANSWER_PREFIX, build_messages, parse_reply, partial_subtask, stack_cameras
from qwen_backend import Generation, QwenVlBackend
from records import PlannerResult, PlannerSnapshot


class MemerPlanner:
    def __init__(self, backend: QwenVlBackend, vocab_for_task: Callable[[str], list[str]], cameras: list[str],
                 n_recent: int = 8, recent_stride_s: float = 0.5, lead_s: float = 0.5, thinking: bool = False,
                 max_new_tokens: int = 256, memory: KeyframeMemory | None = None,
                 enforce_format: bool = False, reuse_prefix: bool = False) -> None:
        self.backend, self.vocab_for_task, self.cameras = backend, vocab_for_task, cameras
        self.n_recent, self.stride, self.lead_s = n_recent, recent_stride_s, lead_s
        self.thinking, self.max_new_tokens = thinking, max_new_tokens
        self.answer_prefix = ANSWER_PREFIX if enforce_format else ""   # reply starts inside the JSON object
        # The prompt up to the last MEMORY image (system prompt, task, memory) repeats until the memory changes; with
        # reuse_prefix the backend restores its state instead of prefilling it.
        self.reuse_prefix = reuse_prefix
        self.memory = memory or KeyframeMemory()
        self.task, self.vocab = "", []
        self.last_generation: Generation | None = None   # the latest call's full timing record
        self.last_memory_frames = 0                       # MEMORY images in the latest call

    def reset(self, task: str) -> None:
        self.task, self.vocab = task, self.vocab_for_task(task)
        self.memory.reset()

    def _recent(self, snapshot: PlannerSnapshot) -> list[int]:
        """History indices of the RECENT frames: the latest frame, then the frames at the multiples of `stride` seconds
        below it (an absolute time grid), newest first in time order. Consecutive calls share every grid frame that is
        still in the window, so the backend's ViT cache encodes only the latest frame and the grid frames that entered;
        the gap between the latest frame and the first grid frame is between 0 and `stride`."""
        hist = snapshot.history
        t_last = hist[-1].t
        grid = math.floor(t_last / self.stride + 1e-9) * self.stride
        targets = [t_last] + [grid - k * self.stride for k in range(self.n_recent) if grid - k * self.stride < t_last - 1e-9]
        targets = [t for t in targets if t >= -1e-9][:self.n_recent]
        picked: list[int] = []
        i = len(hist) - 1
        for target in targets:
            while i >= 0 and hist[i].t > target + 1e-9:
                i -= 1
            if i < 0:
                break
            if not picked or picked[-1] != i:
                picked.append(i)
        return picked[::-1]

    def decide(self, snapshot: PlannerSnapshot, on_subtask: Callable[[str], None] | None = None) -> PlannerResult:
        """on_subtask: called once, during decoding, as soon as the reply's sub-task string has closed (the decision is
        then known; the keyframe positions follow)."""
        hist = snapshot.history
        recent = self._recent(snapshot)
        mem = self.memory.frames(exclude_from_t=hist[recent[0]].t)
        img = lambda i: (hist[i].t, stack_cameras(hist[i].images, self.cameras))  # noqa: E731
        msgs = build_messages(self.task, self.vocab, self.lead_s, [img(i) for i in mem], [img(i) for i in recent])
        on_text = None
        if on_subtask is not None:
            sent: list[str] = []

            def on_text(text: str) -> None:
                if not sent:
                    sub = partial_subtask(text, self.vocab)
                    if sub is not None:
                        sent.append(sub)
                        on_subtask(sub)
        g = self.backend.generate(msgs, thinking=self.thinking, max_new_tokens=self.max_new_tokens,
                                  answer_prefix=self.answer_prefix,
                                  prefix_images=len(mem) if self.reuse_prefix else 0, on_text=on_text)
        self.last_generation, self.last_memory_frames = g, len(mem)
        parsed = parse_reply(g.answer, self.vocab, len(recent))
        self.memory.add([(hist[recent[p - 1]].t, recent[p - 1]) for p in parsed.keyframe_positions])
        return PlannerResult(parsed.subtask, "subtask" if parsed.subtask else "keep", g.answer, parsed.parse_ok,
                             g.prefill_ms + g.vit_ms + g.preprocess_ms, g.decode_ms, g.input_tokens, g.output_tokens)
