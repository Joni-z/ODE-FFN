# Overparameterization M0: N1i, N1i-2x, N1i-4x and N2

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Plan: [EXPERIMENT_PLAN.md, Addenda 6 and 7](../../refine-logs/EXPERIMENT_PLAN.md#addendum-7-3-december-why-does-the-linear-operator-help-controls-for-n1-and-n2)

## Goal

Four arms are implemented, checked, preflighted on Torch and ready to launch. Claude submits the training after review.

## Context

- Follow the N1 M0 (`handoffs/20261202-odeprop-n1-m0/`) as the template: same Study mechanism, wrapper, collector, launcher and checks. `lr_sched` already honours a parameter-group key `lr_scale`.
- Addenda 6 and 7 fix the operators, the screens and the readings. Do not change them.

## Arms

1. `mlp_init` (N1i): the ungated MLP of width 1200 of N1, with `W_in` replaced by `(I + P1) W_in` and `W_out` by `W_out (I + P2)` of R1's seed-0 initialization. Form the products in float64 and store them in float32. The parameters are the two projections only. The construction must not shift the training RNG stream, as in N1.
2. `mlp_init_2x` and 3. `mlp_init_4x`: the same model. Only the two projection matrices of every block go into a parameter group with `lr_scale` 2 or 4. Every other parameter keeps `lr_scale` 1. Weight decay stays 0.
4. `swiglu_linear` (N2): native SwiGLU, with `hidden = P_flow(silu(x1) * x2)` where `P_flow(h) = h + P h`, P of size 2048 x 2048, no bias, PyTorch default `nn.Linear` initialization, drawn inside `fork_rng` so that native's parameters and the training RNG stay native's. `W3` follows unchanged. Native parameters, names and initialization are kept. Add a method or helper that collapses P into `W3` exactly (`W3 (I + P)`, the bias unchanged).

## Scope

In your worktree: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-overparam-20261203/`. Do not edit `model_jit.py`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `reports/`, `studies/` or earlier evidence.

## Requirements

1. Counts: 1,843,200 FFN parameters per block and 95,842,560 in total for the three MLP arms. N2: 8,917,760 per block and 180,737,280 in total. State any mismatch with the plan before you continue.
2. **N1i computes R1's initial function.** Compare the FFN outputs of N1i and R1 at initialization on a fixed batch, and the velocity of the two models with their shared non-FFN tensors equal. Report the largest relative difference in float64 and float32.
3. N2: the collapsed module reproduces the uncollapsed forward in float64 (maximum error at most 1e-12) and in float32 (report the value). Native parameters at initialization equal native SwiGLU's tensor for tensor, and the post-construction RNG state equals native's.
4. The optimizer groups: report the learning rate that each group receives after the warmup for the three MLP arms, and check that N1i equals N1's grouping. A 2-step CPU run with the scale changes only the projections' updates.
5. Every existing arm is unchanged against `main` (initial state, fixed-batch loss, gradients, optimizer groups). Resume refuses a mismatched `ffn`.
6. New Study `overparam` with the four arms: operations `/scratch/zz5070/ODE_FFN/operations/celeba-overparam-20261203/`, staging and evaluation of N1, account `torch_pr_637_tandon_advanced`, `COMMITS['overparam'] = None` until Claude registers the launch. The launcher submits only the stages up to **epoch 100** for every arm, with the option to add later stages per arm: provide a clean way to continue one arm to 160 (the G2 case in Addendum 5 shows why). The collector's `status` prints, for the MLP arms, X - R1 and X - N1 at every epoch where a reference exists, and N2 - native at epoch 100, with the registered screen decision.
7. CPU checks (at most two threads) in `docs/celeba128-overparam-20261203/cpu.json`. All `tests/check_*.py` pass.
8. Torch: preflight each arm (at most 50 steps, 30 minutes), E0 within 0.3 of 24.304 (native) and 27.789 (K1). Write `readiness.json`, `timing.json`, `E0.json` and a README with the launch commands. The dry run prints the schedule for the epoch-100 screens. **Do not submit the training chains.**

## Limits

Projected total for all four screens at most 18 GPU-hours. Preflight and E0 are approved. No other job is touched. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if requirement 2 or 3 fails for a reason other than your own bug, a preflight loss is non-finite, E0 misses by more than 0.3, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
