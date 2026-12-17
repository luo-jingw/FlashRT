# PROJECT.md

Project-specific context that supplements `AGENTS.md`.

`AGENTS.md` is fixed across projects.
`PROJECT.md` accumulates what is specific to this one.

Update this file when a new project-specific constraint, environment
detail, or convention is discovered during work.

Do not duplicate:
- verified architecture → `docs/`;
- current work → `plan.md`;
- unresolved problems → `issues.md`.

## Template

- Initialized from (source, version, or commit): explicit-agent 0.1.0 (7ff7fe0b562c)
- Last synced to (source, version, or commit): explicit-agent 0.1.0 (7ff7fe0b562c)
- Last applied migration id (see the template's `migrations.json`): 0

## Purpose

A fork of FlashRT for extending inference support to ImageWAM. Two
people split the work by target hardware: Orin is handled elsewhere;
this fork covers Jetson AGX Thor (sm_110).

## Environment

- Platform / hardware: local development machine, 8GB VRAM (`nvidia-smi`
  reported) / 23GB RAM, WSL2 (`Linux 5.15.167.4-microsoft-standard-WSL2+`);
  target deployment hardware is Jetson AGX Thor (sm_110), accessed
  separately, not on this machine.
- Shared with (other users or projects on the same account or machine):
  none known.
- Constraints imposed by the environment: ImageWAM's FLUX.2-4B variant
  needs roughly 18GB of weights alone (FLUX.2-4B backbone + Qwen3-4B
  text encoder + VAE, bf16) / ~8.9GB for just the transformer weights
  this project's own pipeline actually loads (fp16, no VAE/text
  encoder) — either way, more than the local machine's 8GB VRAM.
  **Refined 2026-09-15 (OPT-001)**: this is a SOFT limit, not a hard
  one, on this specific WSL2 environment — `torch.cuda.max_memory_allocated()`
  reached ~9.86GB during a real end-to-end construct/capture/infer run
  without raising `OutOfMemoryError`, because this environment's CUDA
  driver pages beyond the reported dedicated VRAM into host RAM rather
  than failing. It technically completes, but at a catastrophic cost
  (~13.6s per `infer()` call, vs. the same math's own per-layer-bench
  timing which sums to well under 1s) — for any correctness check that
  doesn't care about latency, the full real-weight pipeline CAN now run
  here; for anything timing-sensitive, still use the per-layer-isolated
  benchmarks (`imagewam_thor_bench.py`, one layer type resident at a
  time) or hand off to Thor.
- Local FlashRT build: usable for kernel-correctness testing on this
  machine's Ada (sm_89) GPU, not for Thor-specific performance
  (correctness only — new kernels here are not FP8-specific, so this
  is not the same class of Ada/Thor portability problem the sibling
  pi0.5_ggml project's ISSUE-018 found for native FP8 PTX, but Thor
  timing still needs the real target either way).
  Build steps: `git clone --depth 1 --branch v4.4.2
  https://github.com/NVIDIA/cutlass.git third_party/cutlass`, `uv pip
  install -e ".[torch]"` into a venv with a working torch+CUDA (the
  `third_party/openpi/.venv` venv from the sibling pi0.5 project
  worked), then configure with the slim recipe below +
  `cmake --build build -j4 --target flash_rt_kernels`. The system
  pybind11 (2.9.1, `/usr/include`) is too old for this venv's Python
  3.11.13 (`PyFrameObject` is an incomplete type in newer CPython
  headers; pybind11 2.9.x's error-formatting code needs it complete) —
  install pybind11>=2.13 into the same venv and pass
  `-Dpybind11_DIR=$(python3 -c "import pybind11;
  print(pybind11.get_cmake_dir())")` to cmake to force it to use the
  venv's newer copy instead of falling back to the system one.
- Slim build (recommended default for this project): this fork only
  ever needs `flash_rt_kernels` — never `flash_rt_fa2`'s separate
  vendored-kernel build, and never the Motus/Qwen3.6/NVFP4-specific
  kernel groups meant for other models on other hardware. `CMakeLists.txt`
  forces `ENABLE_FA2` on unconditionally for `GPU_ARCH=89`
  (`flash_rt_kernels` hard-links `$<TARGET_OBJECTS:fa2_vendor_obj>`, so
  FA2 itself cannot be skipped on this arch), but its instantiation
  matrix can be shrunk, and `FLASHRT_SLIM_BUILD` drops the unrelated
  model-specific kernel groups entirely. Configure with:
  ```
  cmake -B build -S . -DGPU_ARCH=89 \
    -DFA2_ARCH_NATIVE_ONLY=ON -DFA2_HDIMS="64" -DFA2_DTYPES="fp16" \
    -DFLASHRT_SLIM_BUILD=ON \
    -DPython3_EXECUTABLE=<venv python> -Dpybind11_DIR=<venv pybind11 cmake dir>
  ```
  Confirmed this still builds `flash_rt_kernels` correctly and produces
  a `.so` that passes `tests/test_imagewam_mot_joint_kernel.py`
  unchanged (`cosine=1.000000, rel_l2=0.000441`) — the slim flags only
  drop unrelated kernel groups and shrink FA2's instantiation count,
  they never touch kernel math.
- INT4/INT8 exploration build: add `-DENABLE_SM80_INT8_CUTLASS=ON
  -DFLASHRT_ENABLE_CHAMELEON=ON` to the slim-build command above to
  additionally build the SM80-family CUTLASS INT8/INT4 rowwise GEMM
  kernels (`cutlass_int4_rowwise_fp16out`, `cutlass_int8_rowwise_fp16out`
  etc.) — these are gated only by these two flags, not by `GPU_ARCH`,
  and confirmed to build and run correctly on this machine's Ada
  (sm_89) despite being written for Jetson Orin SM87 (see
  `opportunities.md` OPT-007 and `plan.md`'s GEMM-only comparison).
  Not needed for this project's own pipeline (`pipeline_thor.py` uses
  none of these); kept as a documented option for future INT4
  exploration, not part of the default recommended build above.
  The current local `build/` directory has these two flags ON (from
  the INT4 exploration) — additive only, so it is still a valid
  superset of the default recommended build (`tests/test_imagewam_mot_joint_kernel.py`
  still passes unchanged); rebuild without them only if the extra
  compile time/kernels are unwanted.
- Memory is a real constraint on this machine (23GB total RAM,
  already had 635MB in swap before any build started) — a full
  `cmake --build build -j$(nproc)` (nproc=20) OOM-killed partway
  through the unrelated `fa2_vendor_obj`/`flash_rt_fa2` target (large
  FA2 attention kernel instantiations) even though the actually-needed
  `flash_rt_kernels` target (everything this plan's own kernel work
  lives in) finished and linked successfully first. Do not re-run a
  full `-j$(nproc)` build without a real reason — a much lower `-j`
  (e.g. 4) is safer, and this plan's own pipeline/frontend files
  (Phases 3-5) are pure Python, needing no C++/CUDA rebuild at all
  once `flash_rt_kernels` itself is built once. Clean up scratch build
  logs and any redundant build directories promptly; disk itself has
  headroom (729GB free) but is not a reason to be careless about it.
- The LTO link of `flash_rt_kernels` and `flash_rt_fa2` fails under a
  parallel `cmake --build ... -jN` with `make: internal error: invalid
  --jobserver-auth string 'fifo:...'` (lto-wrapper). Compile with
  `-jN`, then relink the failed target with `-j1`. A failed link
  leaves no `.so` in `flash_rt/`, so after any rebuild check that both
  `flash_rt/flash_rt_kernels*.so` and `flash_rt/flash_rt_fa2*.so`
  exist: `pi05_rtx.py`'s `RtxFlashAttnBackend` (used by the UR3 π0.5
  server through the editable install) needs `flash_rt_fa2` and raises
  at frontend construction without it.
- CPU-only work on this WSL2 machine (confirmed 2026-09-18): the GPU is
  not reachable from a session here — `nvidia-smi` reports "Failed to
  initialize NVML: GPU access blocked by the operating system" and
  `torch.cuda.is_available()` is `False`. Pure-Python work, the
  configuration resolver, the workload/structure derivation and the
  frontend's construction path can be developed and tested here; anything
  that constructs a frontend (it allocates CUDA tensors), captures a graph
  or measures latency cannot.
  The CPU-only test set for that work (green at
  `244718e`: 322 passed, 40 skipped; the skips are the CUDA guards and the
  rows needing the real flux2 clone / AE checkpoint):
  ```
  .venv/bin/python -m pytest tests/test_imagewam_workload.py tests/test_imagewam_structure.py \
    tests/test_imagewam_config_resolver.py tests/test_imagewam_precision_table.py \
    tests/test_imagewam_thor_precision_routing.py tests/test_imagewam_text_trim_consumer_guards.py \
    tests/test_imagewam_frontend_from_config.py tests/test_imagewam_public_entry.py \
    tests/test_imagewam_text_trim.py tests/test_imagewam_text_trim_cache.py \
    tests/test_imagewam_regression_gate.py tests/test_imagewam_native_pipeline.py \
    tests/test_imagewam_native_runtime.py tests/test_imagewam_native_layout_agreement.py -q
  ```
  `pytest tests/test_imagewam_*.py --collect-only -q` collects 652 without
  errors; the rest of the ImageWAM test modules need a CUDA device and fail
  here regardless of the change under test (102 failures across 33 modules,
  429 passed and 125 skipped in the same run: 26 of the failures report
  `RuntimeError: cuBLAS error` from `csrc/gemm/gemm_runner.cu`, the rest the
  absence of a CUDA driver or runtime).
- `pandas` is not installed in `FlashRT/.venv`, so
  `benchmarks/imagewam_e2e_official_compare.py`,
  `imagewam_e0m3_accuracy_study.py` and
  `imagewam_e0m3_hadamard_thor_check.py` (and anything importing
  `benchmarks/_imagewam_libero_frames.py`) can be byte-compiled here but
  not imported or run. On Thor the bundle's environment has it.
- **Precision-testing division of labor (user's explicit standing
  instruction, given this machine's limited memory/VRAM)**: this local
  machine (Ada sm_89) does INT4/INT8 (SM80 CUTLASS) inference speed
  work only — that's the precision tier this hardware can actually
  execute. FP4 (NVFP4) testing belongs on Thor, not here: FP4 needs
  Blackwell hardware this machine does not have at all (`nvfp4_sim`
  emulates its numerics for accuracy work). FP8 cuBLASLt runs on sm_89
  and sm_90 through the TN layout (`issues.md` ISSUE-001, resolved);
  FP8 speed still belongs on Thor. Do not ask Thor to test INT4/INT8
  (SM80) either — that path is a confirmed, measured dead end there
  (~8.6x slower than FP16, see `opportunities.md` OPT-007) precisely
  because it doesn't use Thor's own native tensor cores.

### Shared H100 server (current dev machine since 2026-09-17)

- Hardware: 8x NVIDIA H100 NVL (sm_90, 94GB each), 755GB RAM, driver
  580.159.03 (CUDA 13.0). Another user's long-running training job keeps
  about 40GB of each GPU in use at about 100% utilization. Latency
  measured on this machine is contaminated by that job and is not a
  performance number. Use this machine for correctness checks and Thor
  for speed.
- Environment script: `/home/user1/workspace/jingwu/imagewam_env.sh`,
  outside the repository. It sets the CUDA 12.6 toolkit (`nvcc`), the
  `.venv` (Python 3.11.13, torch 2.14.0+cu126, transformers 4.56.1,
  diffusers 0.39.0, pybind11 3.1.0), `IMAGEWAM_SRC`, `FLUX2_SRC`,
  `CKPT_PATH`, `FLUX2_MODEL_PATH`, `FLUX2_AE_MODEL_PATH`/`AE_MODEL_PATH`,
  `QWEN3_MODEL_SPEC`, and `DATA_ROOT`.
- Assets:
  - `/home/user1/workspace/jingwu/models/imagewam_flux2_4b_libero/`: HF
    `yuyangalin/ImageWAM-FLUX.2-4B-LIBERO`, with `model.pt`,
    `config.yaml`, and `dataset_stats.json`.
  - `/home/user1/workspace/jingwu/models/flux2_klein_4b/`:
    `flux-2-klein-base-4b.safetensors` and `ae.safetensors` (from the
    gated `FLUX.2-dev`).
  - Qwen3-4B from the HF cache.
  - ImageWAM upstream at `/home/user1/workspace/jingwu/ImageWAM`.
  - LIBERO (`yuanty/LIBERO-fastwam`, all four suites, extracted) at
    `/home/user1/workspace/jingwu/data/libero_mujoco3.3.2`.
- Build: `cmake -B build -S . -G Ninja -DGPU_ARCH=90
  -DFLASHRT_SLIM_BUILD=ON -DPython3_EXECUTABLE=<.venv python>
  -Dpybind11_DIR=<.venv pybind11 cmake dir>`, then `cmake --build build
  -j32 --target flash_rt_kernels`. This takes about 45 seconds. On
  sm_90, FA2, SM100 CUTLASS, and NVFP4 are all disabled. ImageWAM's
  attention uses the cuBLAS attention kernels, so the FP16 pipeline
  still runs.
- Thor (sm_110) compile check: a CUDA 13.0.88 toolkit is installed at
  `/home/user1/workspace/jingwu/cuda13` (conda, `nvidia` and
  `conda-forge` channels). `/home/user1/workspace/jingwu/sm110_check.sh
  <src_dir> <name>` mirrors a source tree to
  `/home/user1/workspace/jingwu/sm110_mirror/<name>` and builds
  `flash_rt_kernels` and `flash_rt_fp4` there with `GPU_ARCH=110`. The
  mirror keeps the source tree's own sm_90 `.so` from being overwritten.
  The first build takes about 10-15 minutes at `-j24`; later builds are
  incremental. A passing build shows only that the code compiles and
  links. Correctness and speed still have to be checked on Thor.
- Nsight Compute on Thor (checked 2026-12-10): `ncu` 2025.3 at
  `/usr/local/cuda/bin/ncu` reads hardware counters as user `jingwu`
  without root (chip `gb10b`, CC 11.0); run it through the GPU lock. The
  `dram__*` metrics return `n/a` on this integrated GPU, and the Speed Of
  Light "Memory Throughput" is relative to L2, not to LPDDR5X. DRAM traffic
  is read from the L2 system-memory counters
  (`lts__t_sectors_aperture_sysmem*`, `lts__d_sectors_fill_sysmem`), and
  the DRAM ceiling is a measured copy bandwidth (252–255 GB/s,
  `docs/groot_n16_thor_sm110.md` §6.1). ncu warns that clocks are not
  fixed; clocks are not locked on the shared Thor.
- Baseline on this machine, at commit 72b8c1d on `roadmap/integration`:
  `pytest tests/test_imagewam_*.py tests/test_jetson_clock_state.py` gives
  412 passed and 36 skipped.
  - The count requires three extra builds: the `flashrt_imagewam_native`
    target, `exec/build`, and `runtime/build`. Without them the native and
    model-runtime test modules skip.
  - Every skip needs Thor, FA4, or the FP8 NN-vs-TN comparison, which needs
    a GPU that supports both layouts.
  - FP8 cuBLASLt runs here through the TN layout (ISSUE-001).
- Real activation-calibration files (`docs/imagewam_calibration.md`)
  live outside the repository, under
  `/home/user1/workspace/jingwu/artifacts/calibration/`.
- End-to-end check against the official model:
  `benchmarks/imagewam_e2e_official_compare.py`. On fp16 over 20
  LIBERO frames, the median action cosine is 0.9984 when both sides use
  the same noise. The numbers are recorded in `issues.md` ISSUE-002.
- The real-checkpoint tests read `CKPT_PATH`, `AE_MODEL_PATH`, and
  `IMAGEWAM_SRC`. When these are unset, they fall back to the original
  `/home/ljw/...` paths.
- The block-scaled 4-bit quantizers (NVFP4 and E0M3, not the tcgen05
  GEMMs) use no Blackwell instructions and run on H100 when compiled for
  sm_90a. `tools/check_blockscaled_quantizers_sm90.py` builds them with
  the `fp4_kernels_obj` flags and compares their bytes with
  `flash_rt/models/imagewam/blockscaled_ref.py`. 4-bit accuracy work can
  be simulated here with that reference: per GEMM
  (`benchmarks/imagewam_e0m3_accuracy_study.py`,
  `benchmarks/imagewam_nvfp4_awq_study.py`) or through the whole served
  pipeline with `precision="nvfp4_sim"` (NVFP4 numerics, fp16 GEMMs;
  `tests/test_imagewam_nvfp4_sim.py`).

### RTX 5090 workstation (`/home/jingwu/workspace/FlashRT`)

- Hardware: NVIDIA GeForce RTX 5090 (sm_120, 32GB), driver 595.91.07,
  62GB RAM. The machine is shared with the owner's other work (robot
  teleoperation processes run alongside), so host-side `infer()` time
  has occasional ~33 ms outliers at P90.
- The GPU is also shared with another user's long-running ImageWAM
  serving process (`serve_imagewam_g1_multitask.py`, observed
  2026-10-07 holding ~27.8 GB while idle). Check
  `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before a
  benchmark: one ImageWAM frontend needs ~9-10 GB, and latency measured
  while another process uses the GPU is not a performance number. Do not
  stop another user's process.
- SM clock is not locked (locking needs root and is not done here);
  2.40-2.87 GHz was observed during runs, which moves a Pi0.5 `infer()`
  P50 by about 1-2 ms between processes. Compare precisions only within
  one process, interleaved (`benchmark_results/pi05_flashrt_rtx5090_nvfp4.json`
  records how).
- Python: conda env `~/anaconda3/envs/flashrt` (Python 3.12.14, torch
  2.14.0+cu130); there is no `python` on `PATH`, call
  `~/anaconda3/envs/flashrt/bin/python`. `pytest` was installed into that
  env on 2026-10-02.
- cuBLAS in that env: pip `nvidia-cublas` 13.6.1.10 and
  `nvidia-cuda-nvrtc` 13.3.33 (`site-packages/nvidia/cu13/lib`), loaded
  ahead of conda's `libcublas{,Lt}.so.13.4.1.3` (`targets/x86_64-linux/lib`).
  torch's `cuda-toolkit==13.0.3` pins 13.1.1.3 / 13.0.88, so a `pip install`
  that re-resolves torch's dependencies replaces both wheels; install other
  packages with `--no-deps` or with `nvidia-cublas==13.6.1.10` and
  `nvidia-cuda-nvrtc==13.3.33` as constraints, and run `pip list | grep
  nvidia-cublas` afterwards. GEMM time depends on the build: the ImageWAM fp8
  tick is 24.2 ms with 13.6.1.10 and 28.0-28.2 ms with 13.4.1.3 (issues.md
  ISSUE-103). Check `grep cublas /proc/<pid>/maps` before comparing
  GEMM-bound timings across sessions.
- Build: `build/` configured with `GPU_ARCH=120`; the in-tree
  `flash_rt/flash_rt_kernels.cpython-312-x86_64-linux-gnu.so` exports the
  SM120 NVFP4 GEMMs (`fp4_w4a16_gemm_sm120_bf16out{,_widen,_pingpong}`),
  quantizers and fused norm -> NVFP4 kernels.
- `tmp/` and `benchmark_results/` are untracked local directories: the
  cross-hardware harness scripts (`tmp/bench_5090/bench_pi05_synthetic_rtx5090.py`
  and siblings) and their JSON results.
- The Pi0.5 synthetic checkpoint (`scripts/gen_synthetic_pi05_checkpoint.py`,
  3 views / chunk 30) is not kept on disk; regenerating it takes about
  11 seconds (6.3 GiB).
- ImageWAM LIBERO assets are local under `tmp/checkpoints` (set by
  `tmp/env_5090.sh`):
  - `imagewam_release/libero/flux2_klein_4b/{model.pt,config.yaml,dataset_stats.json}`;
  - FLUX.2 klein base and AE;
  - Qwen3-4B;
  - `libero_fastwam` (LeRobot datasets).
- LIBERO simulator: `tmp/libero_venv`, a venv created with
  `--system-site-packages` on the flashrt conda env, so the flashrt env
  keeps its own mujoco 3.8.1.
  - The venv adds the ImageWAM setup script's pins: mujoco 3.3.2,
    robosuite 1.4.0, bddl 1.0.1, gym 0.25.2, plus easydict, thop, future,
    cloudpickle, opencv-python-headless and matplotlib.
  - LIBERO itself is installed editable, `--no-deps`, from
    `tmp/ImageWAM/third_party/LIBERO` (`8f1084e`, with the `torch.load(...,
    weights_only=False)` patch).
  - The LIBERO config lives in `tmp/libero_config/config.yaml` through
    `LIBERO_CONFIG_PATH`, not `~/.libero`. Rendering uses EGL: no apt
    packages, and no osmesa or glfw on this machine.
  - Usage: `source tmp/env_5090.sh; source tmp/libero_env.sh`, then run
    `$LIBERO_PY`.
- The pip installs into that venv pulled `nvidia-cublas` 13.1.1.3 and
  `nvidia-cuda-nvrtc` 13.0.88, which shadow the flashrt env's 13.6.1.10 /
  13.3.33. With the shadowing cuBLAS, `set_prompt` of a 47-row text
  context failed in the fp8 GEMM: `cublasLtMatmulAlgoGetHeuristic` returned
  status 15 for `[47,3072,9216]`. Both wheels were removed from the venv,
  and the base cuBLAS loads there now. Check
  `ls tmp/libero_venv/lib/python3.12/site-packages | grep nvidia` after
  any further pip install into it.
- ImageWAM RoboTwin checkpoint: `tmp/checkpoints/imagewam_release/robotwin/flux2_klein_4b/{model.pt,config.yaml,dataset_stats.json}`
  (`yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin`). FlashRT has no RoboTwin
  workload (3 cameras, `compact_288x256`, 14-dim joint action), so RoboTwin
  runs use the official torch ImageWAM policy
  (`tmp/ImageWAM/experiments/robotwin/imagewam_policy`).
- RoboTwin 2.0 simulator: `tmp/robotwin_venv`, a venv with
  `--system-site-packages` on the flashrt conda env (torch 2.14 cu130; the
  official setup's torch 2.7.1 cu118 has no sm_120).
  - Added: sapien 3.0.0b1, mplib 0.2.1, open3d 0.19.0 (0.18 has no cp312
    wheel), transforms3d, gymnasium 0.29.1, trimesh 4.4.3, warp-lang 1.12.0,
    hydra-core 1.3.2, gitpython, boto3, and accelerate / peft / timm /
    torchdiffeq installed `--no-deps`.
  - numpy 1.26.4 inside the venv (over the base env's 2.5.3): the mplib
    0.2.1 wheel segfaults in `convert_physx_component` under numpy 2. The
    venv is used for the simulator and the official torch policy; FlashRT
    frontends have not been run from it.
  - curobo v0.7.8 built from `tmp/ImageWAM/third_party/RoboTwin/envs/curobo`
    for sm_120 (`TORCH_CUDA_ARCH_LIST=12.0`, conda compilers on PATH,
    `CPATH=$CONDA_PREFIX/targets/x86_64-linux/include`), with the scalar
    `lerp(float, float, float)` in `helper_math.h` removed (conflicts with
    C++20 `std::lerp`). The aloha-agilex embodiment plans with curobo.
  - pip resolution against torch's metadata asks for `cuda-toolkit`
    13.0.3 / `nvidia-cublas` 13.1.1.3; installs into this venv use a
    constraints file pinning torch / torchvision / triton / nvidia-* to the
    base env's versions, or `--no-deps`.
  - RoboTwin assets (`TianxingChen/RoboTwin2.0`: background_texture,
    embodiments, objects, 16 GB extracted) are under
    `tmp/ImageWAM/third_party/RoboTwin/assets`; `script/update_embodiment_config_path.py`
    was run; the sapien `urdf_loader.py` and mplib `planner.py` patches of
    RoboTwin's `_install_uv.sh` are applied in the venv.
  - Local changes in `tmp/ImageWAM`: `policy/imagewam_policy` symlink
    re-pointed to the local `experiments/robotwin/imagewam_policy`;
    `task_config/demo_clean.yml` has `eval_video_log: false` (no ffmpeg
    binary on this machine); `deploy_policy.py` reads
    `IMAGEWAM_ACTION_STEP_SUBSET` (grid indices of the action expert's
    evaluations; unset = unchanged schedule).
  - Usage: `source tmp/env_5090.sh; source tmp/robotwin_env.sh`, then
    `experiments/robotwin/eval_robotwin_single.py` with `$ROBOTWIN_PY` from
    `tmp/ImageWAM`, overrides as in `scripts/flux2/run_eval_flux2_robotwin.sh`.

## Credentials

Services that require a scoped identity in this project (git remotes,
package registries, model hubs, cloud APIs).

| Service | Scope | Source | Notes |
|---|---|---|---|
| SSH to a Jetson AGX Thor | user `jingwu` on host `thortwo` (L4T R38.2.2, 14 CPU cores, 122 GiB RAM visible), reached from this machine | `~/.ssh/config` entry `Host thor`, reached over Tailscale (tailnet of the user's own account, Thor at 100.89.44.11, port 25864; `HostKeyAlias [129.10.46.129]:25864` keeps the original host key) since 2026-12-16. The campus address is DHCP-assigned and changed on reboot (129.10.46.129 → 10.72.46.29); key `~/.ssh/id_rsa_B200-75` (outside the repository, mode 600), the user's own key; first connected 2026-11-18 | shared with user `thor3` (the co-location rounds; the lock file `/tmp/lingbot_va_gpu_exclusive.lock` exists there); the Thor rules below (pull-only, no global state changes, GPU lock) apply to it |
| git remote `origin` | `luo-jingw/FlashRT` (personal fork, public) | global git identity for authorship; push through the `gh` CLI credential helper of the user's own account `luo-jingw` (keyring login; approved by the user on 2026-12-16 after the `github_token` at the repository root stopped authenticating) | not `flashrt-project/FlashRT` upstream; no upstream PR is planned for this work; `github_token` is excluded through `.git/info/exclude` (local, not committed) and must never be added to the index |

Do not assume a global or default identity applies.
See `AGENTS.md` → Credentials and Environment Isolation.

Do not record token values or other secrets here.

## Project-Specific Constraints

- Every experiment, survey, Thor round and collaborator task starts with a
  six-field brief (why and the link to the main question; measured
  quantities and pre-stated readings; prior work; setup with the source of
  every fixed value; cost and stop conditions; result against the readings),
  as defined in `.claude/skills/brief/SKILL.md`. Reports, including a
  collaborator's, open with the brief they were run under.
- The Thor used for validation has **no GitHub credentials**: it is pull-only.
  Nothing is committed or pushed there, and a local commit on that machine is
  a backup, not a route into the repository. Anything the repository must
  track that is produced on Thor (today: a gate fixture manifest) is carried
  back by hand — the file's contents plus its `sha256sum` — and committed from
  a machine that has credentials. `THOR_CHECKLIST.md`'s 用法 section states the
  same rule for the operator.
- The Thor used for validation is shared. Scripts, tests and
  benchmarks must not change its global state:
  - no `sudo`;
  - no `nvpmodel -m`;
  - no `jetson_clocks`;
  - no writes to sysfs.

  Everything runs in the existing power mode (MAXN) with DVFS-managed
  clocks. `flash_rt/hardware/jetson_clock_state.py` only reads and
  records that state, and latency baselines are measured in it.
- Planner weights on the Thor: `~/thor_val/ckpt/qwen38-27b-nvfp4-official-5090`, the HF official
  `Qwen/Qwen3.8-27B-FP8` converted to compressed-tensors NVFP4 on the RTX 5090 host and copied over;
  tensor-identical to the 5090 copy (hash-list sha256 `7c01884414cd…`, 2026-11-18). MTP head from
  `~/thor_val/ckpt/qwen38-27b-fp8-official`. The planner needs `~/thor_val/pydeps_tf5` (transformers 5.17)
  prepended to `PYTHONPATH`; see `research/topics/long-horizon-planner-executor/experiments/thor_bringup/`.
- GPU jobs on the Thor run under the board's shared exclusive lock
  `/tmp/lingbot_va_gpu_exclusive.lock` (agreed with the co-location
  measurement on 2026-11-11): the file is opened read-only and held with
  `flock(LOCK_EX)` for the job's lifetime; this project never creates it.
  `research/topics/long-horizon-planner-executor/experiments/colocation_thor/with_gpu_lock.sh`
  wraps one command this way and prints wait / acquire / release times;
  every GPU row of `THOR_CHECKLIST.md` runs through it. The lock does
  not cover other users' processes; a row that needs an idle GPU still
  checks `nvidia-smi`.
- Thor reports state, beside the commit, the L4T release, driver, CUDA,
  cuBLAS, torch and transformers versions and the power mode (the
  `P0_versions.log` and `P0_clock.log` pre-steps).
- This fork does not send pull requests to `flashrt-project/FlashRT`
  upstream. `CONTRIBUTING.md`'s upstream PR workflow does not apply to
  work done here.
- The `AGENTS.md` this project ships with is the generic
  `explicit-agent` template. FlashRT's own prior `AGENTS.md` (deleted
  from this repository when the structures layer moved to the sibling
  `FlashRT-Structures` repository) is not adopted here: it is scoped to
  that now-external structures/kernel-hub layer, and several of its
  rules (real calibration data only, kernels sourced only from an
  external kernel hub, additive-only changes to existing code) are
  incompatible with this project's current stage, which requires
  writing new kernels from scratch and testing with randomly
  initialized weights before any real checkpoint or calibration data
  is involved.
- **Superseded 2026-09-15**: the note that used to stand here ("current
  work uses randomly initialized weights... explicitly excludes FP8
  quantization, calibration") is no longer accurate. Real checkpoint
  loading is DONE (`plan.md`'s own "OPT-001" plan, Phases 1-3 completed,
  verified end-to-end on this machine). FP8/NVFP4 quantized GEMM (dynamic,
  static-scale, and static-scale+CUTLASS) is DONE with real Thor numbers,
  and the calibration itself is the real one: `_calibrate_fp8` reads a
  calibration file built from real LIBERO observations through the real
  `fp16` pipeline (`benchmarks/imagewam_build_calibration.py`,
  `docs/imagewam_calibration.md`), and rule R1 refuses a static-FP8
  precision without one unless `allow_placeholder_calibration` is passed.
  Without a file the scale is a placeholder calibrated on `N(0, 0.1)`
  noise of the site's shape, which on Thor collapsed `backbone_hidden`
  cosine against `fp16` to about 0.46 — that path is a diagnostic, not a
  served configuration.
  What is genuinely still deferred: nothing about the served static-FP8
  path; `docs/calibration.md`'s generic multi-sample house mechanism is
  the framework this project's builder replaced with its own recorder.
- **Confirmed end goal (2026-09-14, explicit user direction): this
  targets real Thor deployment, not an indefinitely-scoped structural
  dry run.** `pipeline_thor.py`/`_imagewam_thor_spec.py`/
  `flash_rt/frontends/torch/imagewam_thor.py` should converge toward
  the SAME standard implementation framework FlashRT's other real
  Thor deployments already use (Pi0.5's own `pipeline_thor.py` +
  frontend is the reference pattern to align with: pointer-owned
  steady-state buffers, one CUDA Graph capture/replay, the
  `AttentionBackendBase` protocol, real checkpoint loading) — not kept
  as a permanent parallel/throwaway "correctness only" path. The
  `real_*.py`/`pipeline_real.py` modules under
  `flash_rt/models/imagewam/` (opportunities.md OPT-002) are the
  verified real-math building blocks for that convergence, not a
  separate destination in themselves.
- **Real checkpoint testing happens ONLY on Thor, never on this
  machine — this has been stated multiple times, stop re-asking.**
  **Correction (2026-09-15): the claim "this dev machine has no
  checkpoint... and never will" is FALSE, discovered while planning
  OPT-001.** The actual checkpoint FILES are present locally
  (`/home/ljw/projects/pi0.5/models/flux2_klein_4b/` — base FLUX.2
  safetensors + AE, 7.7GB; `/home/ljw/projects/pi0.5/models/imagewam_flux2_4b_libero/model.pt`
  — the real ImageWAM-LIBERO fine-tune, 9GB, plus `config.yaml`), and
  the `imagewam` Python package IS importable here
  (`PYTHONPATH=/home/ljw/projects/pi0.5/tmp/ImageWAM/src`). What is
  STILL true and still blocks a real forward pass on this machine: (a)
  `flux2` (the actual FLUX.2 model-definition code from
  `black-forest-labs/flux2`) is NOT cloned anywhere on this machine —
  `imagewam`'s own `ImageWAM.from_flux2_klein_pretrained` hard-depends
  on it; (b) the full model needs ~18-23GB resident, this machine has
  8GB VRAM (`nvidia-smi` confirmed). So: checkpoint files can be
  inspected directly (state_dict keys/shapes via `torch.load(...,
  map_location='cpu', mmap=True)` — confirmed working, no `flux2`/`imagewam`
  needed, ~9GB fits in this machine's 20GB free RAM without moving
  anything to GPU) but a real forward pass still needs Thor. Any
  real-checkpoint-dependent verification is written here (dev machine)
  as a script/test with clear instructions, then handed to the user to
  run on Thor and report back — see `benchmarks/imagewam_real_checkpoint_validation.py`
  for the established pattern. Confirmed real environment details from
  that first real run (2026-09-14, cosine=0.999927 backbone /
  0.999963 ActionDiT): checkpoint file is `model.pt` (not
  `checkpoint.pt`), sibling config is `config.yaml` (not
  `train_config.yaml`), `action_dim=7` (LIBERO 7-DoF), `imagewam`
  installed via `PYTHONPATH=<repo>/src` (NOT `pip install -e .` --
  that downgrades Thor's `torch==2.9.1+cu130` to `2.7.1` via the
  package's own pinned deps), `FLUX2_SRC` points at `flux2` cloned at
  pinned commit `50fe5162777813d869182b139e83b10743caef15`,
  `model.load_checkpoint` reported `missing_keys=0 unexpected_keys=0`
  (the LoRA-merge branch flagged as a possible complication was a
  non-issue for this release).
- **Correction (2026-09-15): `black-forest-labs/flux2` IS clonable
  from THIS dev machine too** — `git clone https://github.com/black-forest-labs/flux2.git`
  succeeds directly and pins to the exact commit above without ever
  having had a local checkout before. Cloned at
  `FlashRT/third_party/flux2` (gitignored, matching `third_party/cutlass`'s
  own convention). This unlocked a real VAE encoder locally — see
  `opportunities.md`'s own "Real VAE encoder + text-context wiring"
  entry (OPT-008) for what that found (the real
  `flux2.autoencoder.AutoEncoder` class is NOT the same as
  `diffusers.AutoencoderKLFlux2`, despite `model_index.json` naming the
  latter) and `plan.md`'s matching plan for what got built.
- **New isolated venv, `FlashRT/.venv`** (gitignored, separate from the
  shared `third_party/openpi/.venv` every prior session used): needed
  because that shared venv's `lerobot==0.4.4` pins `diffusers<0.36.0`,
  incompatible with what the real VAE work needed. Built via `uv venv
  --python 3.11.13 .venv` + `uv pip install -e ".[torch]" diffusers
  transformers pybind11 einops av opencv-python-headless
  huggingface_hub` (torch resolved to `2.14.0+cu130`, pybind11 to
  `3.1.0` — both confirmed working here and ABI-compatible with the
  existing `flash_rt_kernels.so`, same Python 3.11.13). Rebuild
  `flash_rt_kernels` against this venv with the same slim-build cmake
  recipe below, pointing `-DPython3_EXECUTABLE`/`-Dpybind11_DIR` at
  `.venv`'s own copies — verified the rebuilt `.so` still works from
  BOTH venvs afterward (same output path, same CUDA arch/build flags).
  Use THIS venv (not the shared one) for any work touching
  `diffusers`/`transformers`/the real VAE.

## Onboarding

- ImageWAM upstream source, read-only reference:
  `https://github.com/yuyangalin/ImageWAM`, cloned at
  `/home/ljw/projects/pi0.5/tmp/ImageWAM`.
- FlashRT's own new-model workflow:
  `docs/adding_new_model.md`, `flash_rt/frontends/torch/_template/`.
- Closest existing structural precedent in this codebase:
  `flash_rt/models/cosmos3_edge/` (a diffusion-transformer denoise
  engine already on Thor: encode-once, then a denoise loop captured as
  one CUDA Graph and replayed — the same shape ImageWAM's own
  backbone-prefill + action-expert-denoise split needs).
- See `plan.md` for the current implementation plan.
