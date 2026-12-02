# D13.1 Reproducibility Audit

## Seeding
- `src/training/reproducibility.py::seed_everything` seeds Python random, NumPy, Torch CPU/CUDA, sets `PYTHONHASHSEED`. Supports optional deterministic/benchmark flags (default false/false in D9.1).
- D9.1 used `seed_everything(cfg['seed'])` before dataloader/model build; also DataLoader generator seeded with same seed.

## Gaps
1. **No RNG state in checkpoints**: `save_checkpoint` stores model/optimizer/scheduler/epoch/best/config/metadata only. No python/numpy/torch/cuda RNG state, no DataLoader sampler/generator state.
2. **Resume reproducibility limited**: resuming a run after interruption cannot restore exact sample order/RNG stream. D9A interruption is a known example; D9.1 was clean uninterrupted.
3. **Determinism not guaranteed**: CUDA/cuDNN nondeterminism possible with `deterministic=false, benchmark=false` defaults; acceptable for pilot but should be documented.
4. **Worker seeding helper exists** (`seed_worker`) but dataloader factory does not wire `worker_init_fn` and uses `num_workers=0` in D9.1.

## Recommendations for D13
- For new experiments, save RNG states (python, numpy, torch, cuda, dataloader generator state where feasible) in checkpoints.
- Record full config, git HEAD dirty status, package versions, hardware, and command.
- Use fixed seed and same hardware/GPU where possible; report single-seed limitation.
- Keep D9.1 baseline as historical reference; do not claim bitwise reproducibility across reruns unless RNG state restoration is added and verified.