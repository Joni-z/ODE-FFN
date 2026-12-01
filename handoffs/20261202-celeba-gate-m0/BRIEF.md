# CelebA128 gate M0: SwiGLU's gate integrated as an ODE (G2 and Gexp)

2 Dec 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md, Addendum 5](../../refine-logs/EXPERIMENT_PLAN.md#addendum-5-2-december-swiglus-gate-integrated-as-an-ode-epoch-100-screen)

## Goal

Two arms, `swiglu_ode2` (G2) and `swiglu_exp` (Gexp), are implemented and checked; their CUDA preflights and E0 pass on Torch; the launcher's dry run prints both chains. Claude submits the training after review. Follow the twin M0s (`handoffs/20261201-celeba-twin-m0/`, `handoffs/20261201-celeba-twin2-m0/`) as the template.

## Context

- Addendum 5 fixes the arms, the derivation and the screen. Do not change it.
- JiT's `SwiGLUFFN` is in `model_jit.py` (`w12`, `w3`, biases, `x1, x2 = w12(x).chunk(2)`, `hidden = silu(x1) * x2`). Do not edit `model_jit.py`; it is pinned author code. Put the arms in `ffn.py` / `replace_ffn`.
- The user removed the approval step for Torch training on 1 December (`AGENTS.md`). Preflight and E0 in this task need no further approval.

## Scope

In your worktree only: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-gate-20261202/`. Do not touch the evidence folders of earlier studies, `model_jit.py`, `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md` or `studies/`.

## Requirements

### Arms

- With g = silu(x1) and v = x2 as in native SwiGLU:
  - `swiglu_ode2`: hidden = ((g + 1) / 2)² · v
  - `swiglu_exp`: hidden = exp(g − 1) · v
- **Exactly native otherwise:** the same `SwiGLUFFN` parameters, names, shapes, biases, dropout and initialization, and no new parameters. The state dict at initialization must equal native's name for name and tensor for tensor, and the post-construction RNG state must equal native's. A subclass of `SwiGLUFFN` that only overrides `forward`, assigned without drawing random numbers, is one way; choose the smallest correct one.
- Compute the gate in the same dtype path as native's `silu` (follow the existing autocast). Do not add clamps, rescaling or any other change to the formula.
- `--ffn swiglu` stays byte-for-byte native. Resume refuses a mismatched `ffn`.
- A new `Study`, `gate`, with both arms: operations `/scratch/zz5070/ODE_FFN/operations/celeba-gate-20261202/`, wrapper `slurm/celeba_gate.slurm` (account `torch_pr_637_tandon_advanced`), docs `docs/celeba128-gate-20261202/`, slugs `swiglu-ode2` and `swiglu-exp`, registered counts equal to native's 130,405,632.
- Collector: `status` prints each arm's FIDs and X − native where the reference exists; `results` applies X − native with the existing `verdict`. `COMMITS['gate'] = None` until Claude registers the launch. Earlier studies' `results` phases still reproduce their committed files byte for byte.

### CPU checks (at most two threads)

1. Counts equal native's for both arms.
2. In float64 on a random input, each arm's FFN output equals the formula above computed directly from the module's own `w12` and `w3` (≤ 1e−12), and K = 1 (plain SwiGLU formula) reproduces native's output exactly.
3. Initial state dict and post-construction RNG equal native's.
4. Every existing arm unchanged against the commit your worktree was cut from (initial state, fixed-batch loss, gradients), including `diag_linear` and `lowrank_linear`.
5. Resume refuses a mismatched `ffn`.
6. Collector fixtures for `gate`, including the refusal while unregistered.
7. All existing `tests/check_*.py` pass. Record the proof in `docs/celeba128-gate-20261202/cpu.json`.

### Torch

- Copy the worktree to `/scratch/zz5070/ODE_FFN/operations/celeba-gate-20261202/src/` and check the hashes.
- Preflight both arms (one GPU, ≤ 30 minutes, ≤ 50 steps). **Also record, per arm, whether every step's loss is finite and the largest absolute value of the hidden vector h over the preflight steps**, so that Claude can see Gexp's scale.
- E0: native and K1 epoch-160 checkpoints within 0.3 of 24.304 and 27.789.
- Submit with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Write `readiness.json`, `timing.json`, `E0.json` and the README with the launch commands. The dry run prints 2 × 8 training and 2 × 8 FID allocations. **Do not submit the training chain.**

## Stop conditions

`STATUS: BLOCKED` with numbered questions if check 2, 3 or 4 fails for a reason other than a bug in your code, a preflight loss is non-finite, E0 misses by more than 0.3 after diagnosis, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Approvals

Preflight and E0 on Torch are approved. Touch no other job. Do not commit, push or merge.
