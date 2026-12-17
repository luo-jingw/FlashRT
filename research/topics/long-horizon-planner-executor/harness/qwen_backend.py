"""The planner model behind every harness: HF official Qwen3.8-27B (NVFP4) on the FlashRT image frontend.

HPE and MemER planners build their own chat messages and parse their own replies; this class runs one chat request
and reports what it cost. Generation is greedy on the long-context agent path with MTP, and decoding stops at the
first end-of-sequence token (the frontend's `generate` decodes the whole token budget before truncating, so its decode
time follows the budget, not the reply).

Environment (set before import, as in experiments/monitor_call/monitor_call_bench.py):
  PLANNER_CKPT      NVFP4 checkpoint directory (with model.visual)
  PLANNER_MTP_DIR   MTP head directory
On Thor also prepend the transformers 5.x overlay to PYTHONPATH and set FLASHRT_QWEN36_THOR_LIN_PREFILL=parent,
FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND=wy_lt (see experiments/thor_bringup/run_bringup.sh).

Prefill runs eagerly (the frontend default; one chunk of 1-2k tokens is compute-bound, and replayed prefill graphs
measured no faster on Thor, experiments/robocerebra_replay/README.md). Decode graphs are recorded once per 256-row length bucket on Thor
and per position on RTX, so runs that use measured latency need a warm-up pass that reaches the same lengths.
Each stage of `generate` (preprocess, vit, prefill, decode) is an NVTX range for nsys.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

os.environ.setdefault("FLASHRT_QWEN36_MTP_CKPT_DIR", os.environ.get("PLANNER_MTP_DIR", ""))
os.environ.setdefault("FLASHRT_QWEN36_LONG_CTX_THRESHOLD", "4096")
os.environ.setdefault("FLASHRT_QWEN36_LONG_KV_CACHE", "fp8")
os.environ.setdefault("FLASHRT_QWEN36_LONG_CTX_ROUTE_MIN_SEQ", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402

from step_gate import StepGate  # noqa: E402
from sm_partition import SmPartition  # noqa: E402

from flash_rt.frontends.torch import _qwen3_vl_geometry as geo  # noqa: E402
from flash_rt.frontends.torch.qwen36_vl_rtx import Qwen36VlTorchFrontendRtx  # noqa: E402
from flash_rt.frontends.torch.qwen36_vl_thor import Qwen36VlTorchFrontendThor  # noqa: E402

FRONTENDS = {"rtx": Qwen36VlTorchFrontendRtx, "thor": Qwen36VlTorchFrontendThor}
THINK_END = "</think>"
SPEC_K = 6                 # the frontend's prompt-length table, as in monitor_call_bench.py
LOOKAHEAD_ROWS = 32        # qwen36_vl_rtx._SPEC_LOOKAHEAD_ROWS
MIN_MAX_SEQ = 8448         # below this a short prompt does not take the long-context route


@dataclass(frozen=True)
class Generation:
    answer: str                    # text after </think> (the whole reply when thinking is off)
    thinking: str                  # text before </think>; empty when thinking is off
    input_tokens: int
    output_tokens: int
    image_tokens: int
    preprocess_ms: float           # chat template and image preprocessing
    vit_ms: float
    vit_images: int                # images encoded by the ViT (the others reused the previous call's features)
    prefill_ms: float              # image-row injection and language-model prefill (with prefix reuse: restore or
                                   # prefix prefill + snapshot, then the rest of the prompt)
    prefix_tokens: int             # reusable prefix length of this prompt (0 without prefix reuse)
    prefix_hit: bool               # the prefix state was restored from the previous call's capsule
    capsule_ms: float              # restore on a hit; snapshot on a miss
    decode_ms: float               # until the end-of-sequence token
    decode_chunks: tuple[tuple[int, float], ...]  # per committed chunk: tokens, ms since decode start (host clock;
                                                  # each chunk reaches the host before the next is scheduled)
    hit_budget: bool               # stopped at max_new_tokens without an end-of-sequence token
    gate_waits: int                # decode steps held back by the decode gate (0 without a gate)
    gate_wait_ms: float            # total time those steps waited


def _ms(t0: float) -> float:
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


class QwenVlBackend:
    def __init__(self, frontend: str, max_seq: int = 16384, max_image_tokens: int = 8192) -> None:
        self.fe = FRONTENDS[frontend](os.environ["PLANNER_CKPT"], max_seq=max(MIN_MAX_SEQ, max_seq),
                                      max_image_tokens=max_image_tokens)
        self.llm = self.fe.llm
        self.tok = self.fe.processor.tokenizer
        self.stop_ids = sorted(self.fe._eos_token_ids)
        # ViT features of the previous call's images, keyed by pixel content: the ViT encodes each image on its own,
        # so an image met again has the same features. Holds one call's images.
        self._vit_cache: dict[bytes, torch.Tensor] = {}
        self._vision_end_id = int(self.tok.convert_tokens_to_ids("<|vision_end|>"))
        # Model state after the reusable prompt prefix of the latest call that had one, and that prefix's key (its
        # token ids and the content keys of its images).
        self._prefix_key: bytes | None = None
        self._prefix_cap: dict | None = None
        # Prefill / decode on an SM partition (sm_partition.SmPartition); None: that phase on all SMs.
        self.prefill_partition: SmPartition | None = None
        self.decode_partition: SmPartition | None = None
        # Gate before each decode step against the executor's release windows (decode_gate.DecodeGate); None: off.
        self.decode_gate: StepGate | None = None

    @staticmethod
    def _image_keys(messages: list[dict[str, object]]) -> list[bytes]:
        """Content keys of the images in prompt order (the order of the image segments in the token ids)."""
        keys = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                continue
            for c in content:
                if c.get("type") == "image":
                    img = c["image"]
                    h = hashlib.blake2b(img.tobytes(), digest_size=16)
                    h.update(repr((img.size, img.mode)).encode())
                    keys.append(h.digest())
        return keys

    def _prefix_boundary(self, ids: torch.Tensor, prefix_images: int) -> int:
        """Token index just after the vision-end token of image number `prefix_images` (1-based)."""
        ends = (ids == self._vision_end_id).nonzero().flatten()
        return int(ends[prefix_images - 1]) + 1

    def _encode(self, ids: torch.Tensor, pixel_values: torch.Tensor, grid: torch.Tensor,
                keys: list[bytes]) -> tuple[torch.Tensor, int]:
        """Image features for the prompt and the number of images run through the ViT."""
        segs = geo.vision_segments(ids.cpu(), grid.cpu(), None, image_token_id=self.fe._image_token_id,
                                   video_token_id=self.fe._video_token_id, spatial_merge_size=self.fe._merge)
        assert len(segs) == len(keys), (len(segs), len(keys))
        feats, off, encoded = [], 0, 0
        cache: dict[bytes, torch.Tensor] = {}
        for sg, key in zip(segs, keys):
            n = sg["patches"]
            emb = cache.get(key)
            if emb is None:
                emb = self._vit_cache.get(key)
            if emb is None:
                g = torch.tensor([sg["grid"]], dtype=torch.long)
                vcos, vsin = geo.vision_rope_cos_sin_cached(g, self.fe._vcos_cache, self.fe._vsin_cache,
                                                            spatial_merge_size=self.fe._merge)
                pos = geo.vision_pos_embeds(g, self.fe.vision.pos_embed, num_grid_per_side=self.fe._num_grid_per_side,
                                            spatial_merge_size=self.fe._merge, device=self.fe.device)
                emb, _ = self.fe.vision.forward(pixel_values[off:off + n], pos, vcos, vsin)
                emb = emb.to(torch.bfloat16)
                encoded += 1
            cache[key] = emb
            feats.append(emb)
            off += n
        self._vit_cache = cache
        return torch.cat(feats, dim=0), encoded

    @torch.inference_mode()
    def generate(self, messages: list[dict[str, object]], *, thinking: bool, max_new_tokens: int,
                 answer_prefix: str = "", prefix_images: int = 0,
                 on_text: Callable[[str], None] | None = None) -> Generation:
        """messages: chat messages in the Qwen-VL format; images as {"type": "image", "image": PIL.Image}.

        answer_prefix: text placed at the start of the assistant turn, after the generation prompt; the model
        continues it, and the returned answer starts with it. Only with thinking off.
        prefix_images: the prompt up to the end of its first `prefix_images` images is a prefix that later calls may
        repeat; its state is kept in a capsule and restored when the next call's prefix has the same tokens and
        images (0: prefill the whole prompt, no capsule).
        on_text: called after every committed decode chunk with the reply so far (answer_prefix included), so a
        caller can act on a decision before the reply ends."""
        assert not (thinking and answer_prefix), "answer_prefix needs thinking off"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.cuda.nvtx.range_push("preprocess")
        inputs = self.fe.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"device": self.fe.device}, enable_thinking=thinking).to(self.fe.device)
        ids = inputs["input_ids"][0]
        if answer_prefix:
            prefix_ids = self.tok(answer_prefix, add_special_tokens=False, return_tensors="pt").input_ids[0]
            ids = torch.cat([ids, prefix_ids.to(ids.device)])
        pre = _ms(t0)
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("vit")
        S = int(ids.shape[0])
        n_img = int((ids == self.fe._image_token_id).sum())
        t1 = time.perf_counter()
        img_keys = self._image_keys(messages)
        feats, n_vit = ((self._encode(ids, inputs["pixel_values"].to(torch.bfloat16), inputs["image_grid_thw"],
                                      img_keys))
                        if n_img else (None, 0))
        vit = _ms(t1)
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("prefill")
        t2 = time.perf_counter()
        lm_ids = ids.clone()
        if n_img:
            mask = ids == self.fe._image_token_id
            slot = self.llm.embedding_slot_base
            self.llm.write_embedding_rows(slot, feats)
            lm_ids[mask] = slot + torch.arange(n_img, device=ids.device)
            cos, sin = self.fe._rope_rows(ids, inputs["image_grid_thw"], S + max_new_tokens + LOOKAHEAD_ROWS)
            self.llm.set_rope_rows(0, cos, sin)
        B, hit, capsule_ms = 0, False, 0.0
        try:
            with (self.prefill_partition.active() if self.prefill_partition is not None else nullcontext()):
                if prefix_images:
                    B = self._prefix_boundary(ids, prefix_images)
                    h = hashlib.blake2b(ids[:B].cpu().numpy().tobytes(), digest_size=16)
                    for k in img_keys[:prefix_images]:
                        h.update(k)
                    key = h.digest()
                    hit = key == self._prefix_key
                    tc = time.perf_counter()
                    if hit:
                        self.llm.restore_capsule(self._prefix_cap)
                        capsule_ms = _ms(tc)
                    else:
                        self.llm.prefill_long_ctx_nvfp4_agent(lm_ids[:B].view(1, -1), max_new_tokens=max_new_tokens,
                                                              K=SPEC_K)
                        tc = time.perf_counter()
                        self._prefix_cap, self._prefix_key = self.llm.snapshot_capsule(), key
                        capsule_ms = _ms(tc)
                    self.llm.append_long_ctx_nvfp4_agent(lm_ids.view(1, -1), start_pos=B, max_new_tokens=max_new_tokens,
                                                         K=SPEC_K)
                else:
                    self.llm.prefill_long_ctx_nvfp4_agent(lm_ids.view(1, -1), max_new_tokens=max_new_tokens, K=SPEC_K)
            prefill = _ms(t2)
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("decode")
            t3 = time.perf_counter()
            toks: list[int] = []
            chunks: list[tuple[int, float]] = []
            waits, wait_s = 0, 0.0
            with (self.decode_partition.active() if self.decode_partition is not None else nullcontext()):
                steps = iter(self.llm.decode_long_ctx_nvfp4_committed_stream(max_new_tokens=max_new_tokens, K=SPEC_K,
                                                                               stop_token_ids=self.stop_ids))
                while True:
                    if self.decode_gate is not None:
                        w = self.decode_gate.before_step()
                        waits, wait_s = waits + (w > 0), wait_s + w
                    ts = time.perf_counter()
                    chunk = next(steps, None)
                    if chunk is None:
                        break
                    if self.decode_gate is not None:
                        self.decode_gate.after_step(time.perf_counter() - ts)
                    toks.extend(chunk)
                    chunks.append((len(chunk), (time.perf_counter() - t3) * 1e3))
                    if on_text is not None:
                        on_text(answer_prefix + self.tok.decode(toks, skip_special_tokens=True))
                    if any(t in self.stop_ids for t in chunk):
                        break
            if self.decode_gate is not None:
                self.decode_gate.end_call()
            decode = _ms(t3)
            torch.cuda.nvtx.range_pop()
        finally:
            if n_img:
                self.llm.reset_rope_rows()
        stop = next((i for i, t in enumerate(toks) if t in self.stop_ids), None)
        gen = toks if stop is None else toks[:stop]
        text = answer_prefix + self.tok.decode(gen, skip_special_tokens=True)
        if THINK_END in text:
            thinking_text, answer = text.split(THINK_END, 1)
        else:
            thinking_text, answer = ("", text) if not thinking else (text, "")
        return Generation(answer.strip(), thinking_text.strip(), S, len(gen), n_img, pre, vit, n_vit, prefill, B, hit,
                          capsule_ms, decode, tuple(chunks), stop is None, waits, wait_s * 1e3)
