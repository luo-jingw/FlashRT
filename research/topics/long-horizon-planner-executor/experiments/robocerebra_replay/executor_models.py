"""The executor models the replay can drive, behind one interface.

  pi05      FlashRT Pi0.5, LIBERO checkpoint (`PI05_CKPT`), two 224x224 views, prompt and state per call; a tick every
            5 control steps (openpi's LIBERO replan_steps)
  imagewam  FlashRT ImageWAM-FLUX.2-4B-LIBERO through `load_imagewam(profile="default")` (NVFP4, text_trim, FA4 where
            available, native VAE in the graph), two 224x224 views, 8-dim proprio, horizon 64, 10 denoising steps;
            the instruction is encoded by the live Qwen3-4B text encoder when it changes; a tick every 10 control
            steps (ImageWAM's LIBERO replan_steps, configs/sim_libero.yaml)

ImageWAM env: IMAGEWAM_CKPT (model.pt; dataset_stats.json beside it), FLUX2_SRC, FLUX2_AE_MODEL_PATH, QWEN3_MODEL_SPEC.
"""
from __future__ import annotations

import os
from typing import Protocol

import numpy as np


class ExecutorModel(Protocol):
    name: str
    tick_steps: int

    def predict(self, images: list[np.ndarray], prompt: str, state: np.ndarray) -> None:
        """One synchronous inference on two 224x224 RGB views; returns when the actions are on the host."""
        ...


class Pi05Executor:
    name = "pi05"
    tick_steps = 5

    def __init__(self) -> None:
        import flash_rt
        self._model = flash_rt.load_model(checkpoint=os.environ["PI05_CKPT"], framework="torch", num_views=2,
                                          config="pi05")

    def predict(self, images: list[np.ndarray], prompt: str, state: np.ndarray) -> None:
        self._model.predict(images=images, prompt=prompt, state=state)


class ImageWAMExecutor:
    name = "imagewam"
    tick_steps = 10

    def __init__(self) -> None:
        import torch
        from flash_rt.frontends.torch.imagewam_thor import load_imagewam
        from flash_rt.models.imagewam.workload import ImageWAMWorkload
        self._torch = torch
        ckpt = os.environ["IMAGEWAM_CKPT"]
        self._fe = load_imagewam(
            ckpt, ImageWAMWorkload.libero(), profile="default",
            ae_model_path=os.environ["FLUX2_AE_MODEL_PATH"], flux2_src=os.environ["FLUX2_SRC"],
            qwen3_model_spec=os.environ["QWEN3_MODEL_SPEC"],
            dataset_stats_path=os.path.join(os.path.dirname(ckpt), "dataset_stats.json"))

    def predict(self, images: list[np.ndarray], prompt: str, state: np.ndarray) -> None:
        self._fe.set_prompt(prompt)
        t = self._torch
        self._fe.infer({"view1": t.from_numpy(images[0]), "view2": t.from_numpy(images[1]),
                        "proprio": state.astype(np.float32)})


def load_executor(name: str) -> ExecutorModel:
    if name == "pi05":
        return Pi05Executor()
    if name == "imagewam":
        return ImageWAMExecutor()
    raise ValueError(f"unknown executor {name!r} (pi05 | imagewam)")
