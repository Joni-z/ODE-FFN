# Learning-rate controls M0: S4 and R1-4x

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Plan: [EXPERIMENT_PLAN.md, Addendum 8](../../refine-logs/EXPERIMENT_PLAN.md#addendum-8-3-december-the-same-learning-rate-factor-on-the-gated-baseline-and-on-r1)

## Goal

Two arms are implemented, checked, preflighted on Torch and ready to launch. Claude submits the training after review.

## Context

Follow the overparameterization M0 (`handoffs/20261203-overparam-m0/`) as the template: the same Study mechanism, the `ffn_param_groups` helper, the empirical budget gate, the per-arm continuation and the checks. Addendum 8 fixes the arms, the screens and the readings. Do not change it.

## Arms

1. `swiglu_4x` (S4): native SwiGLU, unchanged module, names and initialization. `lr_scale` 4 on every FFN parameter of every block: `w12` and `w3`, weights and biases.
2. `linear_shell_4x` (R1-4x): R1, unchanged module and initialization, width 1200. `lr_scale` 4 on all four FFN matrices of every block: `input_proj`, `output_proj`, `ode1.proj`, `ode2.proj`.

Weight decay stays 0. Every non-FFN parameter keeps `lr_scale` 1.

## Scope

In your worktree: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-lr-controls-20261203/`. Do not edit `model_jit.py`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, `reports/`, `studies/` or earlier evidence.

## Requirements

1. The initial state dict and the post-construction RNG of S4 equal native's, and those of R1-4x equal R1's, tensor for tensor. Counts: 130,405,632 and 130,402,560.
2. Report the optimizer groups of both arms after warmup (tensor counts and learning rates). A 2-step CPU run with fixed gradients changes only the FFN updates, by the factor 4.
3. Every existing arm is unchanged against `main` (initial state, fixed-batch loss, gradients, optimizer groups). Resume refuses a mismatched `ffn`.
4. New Study `lrcontrols`: operations `/scratch/zz5070/ODE_FFN/operations/celeba-lr-controls-20261203/`, account `torch_pr_637_tandon_advanced`, epoch-100 screens by default, `COMMITS['lrcontrols'] = None` until Claude registers the launch. `status` prints S4 - native, R1-4x - R1 and R1-4x - (N1i-4x) where a reference exists, the registered screen decision of each arm, and the GPU-hours allocated so far. The N1i-4x reference is the epoch-100 value 35.624 in `docs/celeba128-overparam-20261203/README.md`; take the full-precision value from its FID receipt on Torch and store it in the new docs folder with the receipt's path and hash.
5. **Continuation.** The continuation of one arm must work when the epoch-100 training job has already been purged by the Slurm controller: if the parent is COMPLETED 0:0 in `sacct`, its checkpoint exists and the controller no longer knows it, the first stage is submitted without `afterok`. Test this with a stub. This happened on 3 December (see the overparam README).
6. CPU checks (at most two threads) in `docs/celeba128-lr-controls-20261203/cpu.json`. All `tests/check_*.py` pass, also after a launch commit is registered.
7. Torch: preflight both arms (at most 50 steps, 30 minutes) and E0 within 0.3 of 24.304 (native) and 27.789 (K1). Write `readiness.json`, `timing.json`, `E0.json` and a README with the launch commands. The empirical projection of both screens is at most 9 GPU-hours. The dry run prints the epoch-100 schedule. **Do not submit the training chains.**

## Limits

Preflight and E0 are approved. If `ssh torch` fails, stop and report it: do not retry logins and do not change SSH settings or keys. No other job is touched, in particular not the running `mlp_init_4x` jobs. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a check fails for a reason other than your own bug, a preflight loss is non-finite, E0 misses by more than 0.3, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
