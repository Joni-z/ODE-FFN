# N1 M0: the width-1200 shell without its operator

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Plan: [EXPERIMENT_PLAN.md, Addendum 6](../../refine-logs/EXPERIMENT_PLAN.md#addendum-6-2-december-the-shell-without-its-operator-n1-and-a-conditional-swiglu-arm-n2)

## Goal

The arm `--ffn mlp --ode_hidden_dim 1200` (N1) is implemented, checked, preflighted on Torch, and the launcher's dry run prints its chain. Claude submits the training after review. Do not implement N2.

## Context

- Follow the gate M0 (`handoffs/20261202-celeba-gate-m0/`) as the template: same Study mechanism, scripts, wrapper, collector and checks.
- N1 is `W_out SiLU(W_in x)`, no biases. Do not edit `model_jit.py`. Put the arm in `ffn.py` and `replace_ffn`.

## Scope

In your worktree: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-n1-20261202/`. Do not touch `refine-logs/`, `STATUS.md`, `task_plan.md`, `reports/`, `studies/` or earlier evidence.

## Requirements

1. Per block: 1,843,200 FFN parameters. Total 95,842,560. State any mismatch with the plan before you continue.
2. W_in and W_out initial tensors equal R1's tensor for tensor (seed 0), and the post-construction RNG state equals R1's.
3. Every existing arm is unchanged against `main` (initial state, fixed-batch loss, gradients). Resume refuses a mismatched `ffn`.
4. New Study `n1`: operations `/scratch/zz5070/ODE_FFN/operations/celeba-n1-20261202/`, account `torch_pr_637_tandon_advanced`, staging and evaluation of R1. `COMMITS['n1'] = None` until Claude registers the launch. The collector's `results` phase applies `verdict` to N1 − R1 and N1 − K1.
5. CPU checks (at most two threads) with the result in `docs/celeba128-n1-20261202/cpu.json`, and all `tests/check_*.py` pass.
6. Torch: copy the worktree and check hashes; preflight at most 50 steps and 30 minutes; E0 within 0.3 of 24.304 (native) and 27.789 (K1). Write `readiness.json`, `timing.json`, `E0.json` and a README with the launch commands. The dry run prints 8 training and 8 FID allocations. **Do not submit the training chain.**

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a check fails for a reason other than your own bug, a preflight loss is non-finite, E0 misses by more than 0.3, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Limits

Preflight and E0 are approved. No other job is touched. Do not commit, push or merge. Report in the format of `handoffs/README.md`, as `round-1-report.md` in this folder.
