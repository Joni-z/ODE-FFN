# CelebA128 width M0: three restricted-operator arms (W1–W3), checks and launcher

30 Nov 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md, Addendum 1](../../refine-logs/EXPERIMENT_PLAN.md#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3)

## Goal

Three new FFN arms (W1, W2, W3) can be launched from a committed source on Torch, each from scratch to epoch 160 with FID50k every 20 epochs, using the staged machinery that ran R1 and R4. Every existing arm is proven unchanged. E0 passes again with the new source. Nothing is trained yet.

## Context

Read first:
- The plan's Addendum 1. It fixes the operators, sizes, initialization, controls and decision rule. Do not change it.
- `AGENTS.md`.
- `ffn.py` (`TwoFlowFFN`, `ISRU_DLayer`, `LinearLayer`, `replace_ffn`) and `main_jit.py` (`--ffn`, `--ode_hidden_dim`, `check_resume_ffn`).
- The R1/R4 machinery you wrote: `util/celeba_ablation.py`, `util/ablation_proof.py`, `scripts/celeba_ablation_stage.py`, `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py`, `slurm/celeba_ablation.slurm`, `tests/check_celeba_ablation.py`, `tests/check_celeba_ablation_schedule.py`.
- Its records and review: `docs/celeba128-ablation-20261130/` and `handoffs/20261130-celeba-ablation-m0/`.
- Torch: `ssh torch`. Everything lives under `/scratch/zz5070/ODE_FFN/`.

Another task's evaluation queue is running on this Mac mini (three CPU workers under `local-archive/workspace/sharing-trajectory-20261130/`, started detached). Leave it alone: do not stop it, slow it, wait on it or touch its files or its worktree. Keep your CPU checks to at most two threads.

## Scope

You may change, in your worktree only:
- `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`
- new files under `docs/celeba128-width-20261130/` (README, readiness, timing, E0)

Do not touch:
- `docs/celeba128-ablation-20261130/` (the completed R1/R4 evidence), `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, `studies/`
- on Torch: any existing run directory, checkpoint, frozen runtime or `operations/celeba-ablation-20261130/`. Read them; never write to them.

## Requirements

### FFN arms

All three keep K1's shell and K1's flow. Only the operator class of P changes.

- Shell: `output_proj(F2(silu(F1(input_proj(x)))))`, no biases, as `TwoFlowFFN`.
- Flow: `F(y) = y + P(y * rsqrt(1 + 1.2 * y²))`, the arithmetic of `ISRU_DLayer(orders=1)`.

| `--ffn` | Run | P | `--ode_hidden_dim` | Total params |
|---|---|---|---:|---:|
| `shared_flow` | W1 | One dense `nn.Linear(w, w, bias=False)` used by both flows | 1536 | 130,347,264 |
| `lowrank_flow` | W2 | Per flow, `U(Vᵀ ·)`: `V = nn.Linear(w, 192, bias=False)`, then `U = nn.Linear(192, w, bias=False)` | 2048 | 130,347,264 |
| `diag_flow` | W3 | Per flow, a vector `p ∈ ℝ^w`: `P y = p * y` | 3071 | 130,402,536 |

- Each arm requires exactly the width in the table and refuses any other. W2's rank 192 is fixed by the arm, with no new flag.
- **Initialization:**
  - `input_proj` and `output_proj` are Xavier-uniform, as now.
  - W1's P and W2's U and V keep PyTorch's default `nn.Linear` initialization.
  - W3's `p` is uniform on (−1/√w, 1/√w).
- All construction stays inside `torch.random.fork_rng`. The backbone tensors and the training RNG stream must equal native's.
- **W1 tying must be real everywhere:**
  - the operator is counted once and seen once by the optimizer;
  - each EMA updates it once;
  - after a checkpoint save and load, both flows still use the same tensor.
- W2's response acts on the full-width state: the drift is `U(Vᵀ q(y))`. Do not use the earlier reduced-state form `U q(V y)`.
- `--ffn swiglu` stays byte-for-byte native. `isru_d`, `midpoint`, `linear_shell` and `swiglu_narrow` keep their behaviour.
- Resume refuses a checkpoint whose `ffn` or internal width differs.
- Keep the code small. No per-epoch operator logging is added.

### Checks (CPU, in `tests/`)

1. **Counts.** The three totals above are exact. FFN parameters per block are 4,718,592 (W1), 4,718,592 (W2) and 4,723,198 (W3).
2. **Each arm is a restriction of K1.** In float64, on a random input, each new FFN matches K1's `ISRU_D(dim, orders=1, hidden_dim=w)` after copying the projections and setting K1's dense operators as below. The largest absolute difference is ≤ 1e-12.
   - W1: both operators set to P.
   - W2: operator i set to `U_i V_iᵀ`.
   - W3: operator i set to `diag(p_i)`.
3. **Initialization.**
   - The backbone tensors and the post-construction RNG state equal native's for each arm.
   - Every W3 `p` lies inside its bound.
   - The W1 operator and the W2 factors have the default `nn.Linear` bounds.
4. **Tying.** The four W1 properties above hold, with gradients from both uses reaching the one operator.
5. **Existing arms unchanged.** For `swiglu`, `isru_d` (orders 1 and 8, width 1200), `midpoint` (width 1200), `linear_shell` and `swiglu_narrow`, compare against the commit your worktree was cut from: the initial-state fingerprint, the fixed-batch loss and the gradients are identical.
6. **Resume.** Resume refuses a mismatched `ffn` or width for each new arm.
7. The existing `tests/check_*.py` still pass.

### CUDA preflight, timing and E0 (Torch)

Run from a copy of your worktree at `/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130/src/`.

- **Preflight**, for each of W1, W2 and W3, as you did for R1 and R4:
  - one GPU, at most 30 minutes and 50 optimizer steps, with nothing kept;
  - measure steady seconds per update and peak memory at batch 256, and the single-branch Heun50 seconds per batch of 256;
  - record the GPU type.
- **E0 again with the new source.** Rescore the baseline and K1 epoch-160 EMA checkpoints. Each must land within 0.3 of its record (24.304 and 27.789).
- Write `docs/celeba128-width-20261130/readiness.json`, `timing.json` and `E0.json`. Give the projected GPU-h per arm for 160 epochs with eight FIDs.

### Staged launcher (written, not submitted)

Extend the R1/R4 launcher to this second study with the smallest change that keeps the same gates.

- Operations directory: `/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130/`.
- Run directories: `/scratch/zz5070/ODE_FFN/runs/celeba/20261201-<slug>-s0/`, with slugs `shared-w1536`, `lowrank-w2048-r192` and `diag-w3071`.
- Same recipe, 20-epoch stages, immutable milestone checkpoints, separate FID allocations, submission gates, ledger and monitor as R1/R4. Time limits come from the new `timing.json` plus 50%.
- The first training stage of each arm also writes `operators-0000.pt` in the run directory: the arm's operator tensors for all 12 blocks before the first update.
- The new study must never resubmit, overwrite or re-collect R1 or R4.
- R1/R4's collection is finished and bound to commit `9bb73f5`. If one of your edits would make an old-study phase fail on source hashes, leave that phase as it is and say so in the report. Do not weaken a gate for the new study.

Write `docs/celeba128-width-20261130/README.md`: the arms, the exact launch commands (for Claude), the run directories and where each FID lands.

## Acceptance checks

- All seven CPU checks pass. Report the exact commands and output.
- `readiness.json` reports PASS for W1, W2 and W3 with the exact parameter counts.
- E0: both FIDs are within 0.3 of their records.
- The launcher dry run prints 3 × 8 training stages and 24 FID jobs with their dependencies, and submits nothing.
- `git status` shows only files in scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if:
- a parameter count differs from the table, or a restriction check fails for a reason that is not a bug in your code;
- an existing arm's check 5 differs;
- E0 misses by more than 0.3 (diagnose first and report what you found);
- an arm's projected cost exceeds 15 GPU-h;
- the queue blocks the preflight or E0 for more than 3 hours;
- any requirement conflicts with the code or the plan.

## Approvals

- On 30 November the user asked for three candidates to be implemented by Codex and launched on Torch. The CUDA preflights and the two E0 jobs above are approved.
- **Claude submits the 160-epoch runs after reviewing your diff.** Do not submit the launcher or start any 160-epoch run.
- Do not cancel or touch any other job, including the EEG jobs 20544240 and 20544243.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
