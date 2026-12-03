# K1-4x M0

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Plan: [EXPERIMENT_PLAN.md, Addendum 9](../../refine-logs/EXPERIMENT_PLAN.md#addendum-9-3-december-k1-at-the-larger-ffn-learning-rate-epoch-100-screen)

## Goal

The arm `isru_d_4x` (K1-4x) is implemented, checked, preflighted on Torch and ready to launch. Claude submits the training after review.

## Context

Follow the learning-rate controls M0 (`handoffs/20261203-lr-controls-m0/`): it already defines `LR_CONTROL_PARENTS`, the group helper, the screen and the continuation. Addendum 9 fixes the arm, the screen and the readings. Do not change it.

## Requirements

1. K1 with `--ode_order 1` and width 1200, unchanged module, names and initialization. `lr_scale` 4 on every FFN parameter. The initial state and RNG equal K1's. 130,402,560 parameters.
2. A new Study `k14x`: operations `/scratch/zz5070/ODE_FFN/operations/celeba-k1-4x-20261203/`, launch commit `None` until Claude registers it, epoch-100 screen by default, screen decision `K1-4x - (N1i-4x) <= -1.0` with the pinned N1i-4x reference of the controls study. `status` also prints K1-4x - K1 and K1-4x - R1 where a reference exists, and the GPU-hours allocated so far. Operators are saved as for K1, so that norms and folds can be measured.
3. Every existing arm is unchanged against `main`, including the running studies `overparam` and `lrcontrols`. Their collector phases still read their ledgers.
4. CPU checks (at most two threads), all `tests/check_*.py` pass before and after a launch commit is registered.
5. Torch: preflight (at most 50 steps, 30 minutes) and E0 within 0.3 of 24.304 and 27.789. Empirical projection to epoch 100 at most 4.5 GPU-hours. Write the same files as the controls M0 in `docs/celeba128-k1-4x-20261203/`. **Do not submit the training chain.**

## Scope

In your worktree: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and `docs/celeba128-k1-4x-20261203/`. Do not edit `model_jit.py`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, `reports/`, `studies/` or earlier evidence.

## Limits

Preflight and E0 are approved. If `ssh torch` fails, stop and report it: do not retry logins and do not change SSH settings or keys. Touch no other job. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a check fails for a reason other than your own bug, a preflight loss is non-finite, E0 misses, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
