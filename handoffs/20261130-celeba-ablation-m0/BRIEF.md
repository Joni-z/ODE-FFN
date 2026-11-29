# CelebA128 ablation M0: four FFN arms, checks and a staged launcher

30 Nov 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md](../../refine-logs/EXPERIMENT_PLAN.md), revision 3

## Goal

Four new FFN arms (R1, R4, R2, R5) can be launched from a committed source on Torch, each from scratch to epoch 160, with FID50k every 20 epochs in separate allocations. The native path is proven unchanged. The new evaluator is proven to reproduce two historical FIDs (E0). Nothing is trained yet.

## Context

Read first:
- `refine-logs/EXPERIMENT_PLAN.md`: the runs, the recipe and the decision rule. The plan is fixed. Do not change it.
- `AGENTS.md`: project conventions.
- `ffn.py`, `model_jit.py` (`SwiGLUFFN`, `initialize_weights`) and `main_jit.py` (`--ffn`, `--ode_hidden_dim`, resume checks).
- The existing detached machinery for the midpoint run:
  - `scripts/celeba_midpoint_stage.py`, `slurm/celeba_midpoint_stage.slurm`
  - `scripts/submit_celeba_detached.py`, `scripts/monitor_slurm.py`
  - `util/midpoint_eval.py`, which holds the single-branch Heun50 sampler
- `docs/report4/celeba128-midpoint/README.md`: the sampler-equality check and timings.
- `tests/check_wide_ffn.py`, `tests/check_unconditional_sampler.py`, `tests/check_periodic_eval.py`.
- `docs/celeba128-wide-20261114/` and `continuation-160/`: the baseline and K1 runs, checkpoints and the FID reference.
- Torch: `ssh torch`. Everything lives under `/scratch/zz5070/ODE_FFN/`.

## Scope

You may change, in your worktree only:
- `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`
- new files under `docs/celeba128-ablation-20261130/` (README, readiness records, timing)

Do not touch:
- `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`
- the existing midpoint and wide-run scripts' behaviour, the frozen runtimes, and any existing run directory or checkpoint on Torch. Read them; never write to them.

## Requirements

### FFN arms

Add the arms to `ffn.py` and `--ffn` in `main_jit.py`.

| `--ffn` | Run | Definition |
|---|---|---|
| `linear_shell` | R1 | `TwoFlowFFN(dim, 1200, LinearLayer)`. `LinearLayer.forward(y) = y + proj(y)`, with `proj = nn.Linear(1200, 1200, bias=False)` built exactly as in `ISRU_DLayer`. This is ISRU-D K1 with the ISRU diagonal fixed at 1. |
| `swiglu_narrow` | R4 | JiT's `SwiGLUFFN` with inner width 1200: `w12` is 768→2400 with bias, `w3` is 1200→768 with bias, same dropout. Initialize it the way `initialize_weights` initializes the native FFN: Xavier-uniform weights and zero biases. |
| `swiglu_fb` | R2 | Native SwiGLU plus a per-block vector `a ∈ ℝ^2048`, initialized to zeros. With `g, v = w12(x).chunk(2)`, `w = silu(g) * v / 2` and `q(w) = w * rsqrt(1 + w²)`, the output is `w3(dropout(silu(g + a·q(w)) * v))`. |
| `swiglu_gate` | R5 | The same as R2, with `q(v / 2)` in place of `q(w)`. |

- Width:
  - `linear_shell` and `swiglu_narrow` take the inner width from the existing `--ode_hidden_dim`, which must be 1200. Document the flag as "internal width".
  - `swiglu_fb` and `swiglu_gate` require `--ode_hidden_dim 0`.
- `swiglu_fb` and `swiglu_gate` must keep the native block's own `w12`, `w3` and dropout objects with their tensors unchanged, so they use no RNG.
  - `a` is an FP32 parameter, cast to `g`'s dtype in the forward pass.
- All candidate construction stays inside `torch.random.fork_rng`, like the existing arms. The backbone and the training RNG stream must not move.
- `--ffn swiglu` must stay byte-for-byte the native path.
- Resume must refuse a checkpoint whose `ffn` or internal width differs.

Parameter counts must be exact:

| Arm | Total params |
|---|---:|
| R1 | 130,402,560 |
| R4 | 106,939,776 |
| R2 | 130,430,208 |
| R5 | 130,430,208 |
| Native | 130,405,632 |

### Checks (CPU, in `tests/`)

1. **Native path.** `--ffn swiglu` builds initial tensors identical to the source commit recorded in the baseline run directory (`/scratch/zz5070/ODE_FFN/runs/celeba/20261114-b16-swiglu-s0-to160/source-commit.txt`). It also gives the same loss and gradients on a fixed small batch. Use `git show <commit>:<file>` or a temporary `git worktree`; do not check out over your worktree.
2. **R1 vs K1.** Every initial tensor in all 12 blocks of `linear_shell` equals the one built by `--ffn isru_d --ode_order 1 --ode_hidden_dim 1200`. The backbone and the post-construction RNG state are equal too. On a random input, `LinearLayer` matches `ISRU_DLayer(orders=1)` with the diagonal replaced by ones.
3. **R4.** The backbone tensors and RNG state equal native's. The FFN weights follow the Xavier/zero-bias rule, and the parameter count is exact.
4. **R2 and R5 at a = 0.** The forward pass and the gradients of every shared weight equal native SwiGLU bit for bit, with a nonzero upstream gradient. The gradient with respect to `a` is nonzero.
5. **R2 and R5 at random nonzero a.** The output matches an independent straight-line computation of the formula.
6. **Resume.** Resume refuses a mismatched `ffn` or width for each new arm.

### CUDA preflight and timing (Torch)

Run from a copy of your worktree at `/scratch/zz5070/ODE_FFN/operations/celeba-ablation-20261130/src/`, never in the frozen runtime. Each Slurm job uses one GPU for at most 30 minutes and takes at most 50 optimizer steps; no checkpoint is kept.

- Repeat checks 4 and 5 on the compiled CUDA/BF16 path that training uses.
- For each of the five arms (native, R1, R4, R2, R5):
  - measure steady seconds per optimizer step and peak memory at batch 256;
  - measure the single-branch Heun50 seconds per batch of 256;
  - record the GPU type.

Write `docs/celeba128-ablation-20261130/readiness.json` and `timing.json`. Give a projected GPU-h per arm for the full 160 epochs with eight FIDs.

### E0 evaluator check (Torch)

Score the existing **baseline** and **K1** epoch-160 EMA checkpoints with the new FID job, each in its own allocation:

- single-branch Heun50, 50k images, the same seed and latents, torch-fidelity and the same reference as the historical evaluations;
- passes if each lands within 0.3 of its record: 24.304 for baseline, 27.789 for K1.

Find the checkpoints and the reference from the docs. Write the results to `docs/celeba128-ablation-20261130/E0.json` with job IDs, GPU type, wall time and full-precision FIDs.

### Staged launcher (written, not submitted)

Generalize the midpoint detached machinery into one launcher for the four arms. It must not change the existing midpoint scripts.

- One run directory per arm, outside Git: `/scratch/zz5070/ODE_FFN/runs/celeba/20261201-<arm>-s0/`, where `<arm>` is `linear-w1200`, `swiglu-w1200`, `swiglu-fb` or `swiglu-gate`.
- The recipe is the plan's, identical to the existing trajectories. Take the flags from `slurm/celeba.slurm`'s celeba128 branch.
- Training runs in stages of 20 epochs, each in its own allocation, chained by dependency.
  - Each stage restores the full state (model, both EMAs, optimizer, RNG and progress).
  - At every multiple of 20 it leaves an immutable full checkpoint.
- Each milestone gets its own FID50k allocation, scored on the milestone's EMA 0.9999 with the E0 evaluator.
- The launcher refuses to submit unless:
  - the source is a clean, committed tree;
  - `readiness.json` passes, and every source file it exercised matches the SHA256 that `readiness.json` records for it;
  - E0 passed.
- Hashes stand in for a commit ID because the preflight runs before Claude commits your changes.
- It records every job in a `launch.json` and starts the existing login-node monitor.
- Time limits come from `timing.json` with a 50% margin.
- Use the priority account and GPU constraint that the existing wrappers use.

Write `docs/celeba128-ablation-20261130/README.md`. It should give the arms, the exact commands to launch (for Claude, after the user approves), the run directories and where each FID lands.

## Acceptance checks

- All six CPU checks pass. Report the exact commands and their output.
- The CUDA preflight passes for R2 and R5 at a = 0 with bit equality, and `readiness.json` reports PASS for all five arms.
- E0: both rescored FIDs are within 0.3 of their records.
- The existing tests (`tests/check_*.py`) still pass.
- The launcher dry-run prints the 4 × 8 training stages and the 32 FID jobs it would submit, with their dependencies, and submits nothing.
- `git status` in your worktree shows only files inside the scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if:
- E0 misses by more than 0.3, or the native-path check fails. Diagnose the cause first, and report what you found.
- A bit-equality check fails on CUDA and the cause is not an obvious bug in your code.
- Any requirement here conflicts with the code or the docs.
- The projected cost exceeds 15 GPU-h per arm.
- The queue blocks the preflight or E0 for more than 3 hours.

## Approvals

- CUDA preflight jobs (each ≤ 30 min, 1 GPU, ≤ 50 optimizer steps, nothing kept) and the two E0 FID jobs are approved.
- **No formal training is approved.** Do not submit the launcher, and do not start any 160-epoch run.
- Do not cancel or touch any other job, including the EEG jobs 20544240 and 20544243.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
