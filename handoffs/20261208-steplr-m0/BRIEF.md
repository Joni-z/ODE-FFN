# Step-rate controls M0: N1i-3x and N1i-12x

8 Dec 2026 · Implementer: Claude worker · Reviewer: Claude · Plan: [EXPERIMENT_PLAN.md, Addendum 11](../../refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates)

## Goal
Two new arms are implemented, checked and preflighted on Torch, and ready to launch. Claude submits the training after review. The user wants this quickly: keep it minimal and reuse the overparam study wherever possible.

## Context
Use the overparameterization M0 as the template (`handoffs/20261203-overparam-m0/`, `docs/celeba128-overparam-20261203/README.md`), together with the lr-controls M0 (`handoffs/20261203-lr-controls-m0/`). The arms are the overparam arm `mlp_init_4x` (N1i-4x) with a different multiplier:
- `mlp_init_3x` (N1i-3x): `lr_scale` 3 on the two projection matrices of every block.
- `mlp_init_12x` (N1i-12x): `lr_scale` 12 on the same matrices.

The model, initialization (R1's effective projections), counts (95,842,560) and recipe are N1i-4x's. Addendum 11 fixes the arms and the readings; do not change it.

## Scope
Your worktree: `ffn.py` (`MLP_INIT_ARMS`), `util/misc.py` (`ffn_param_groups` scales), `util/celeba_ablation.py` (a new `Study('steplr', ROOT/'operations/celeba-steplr-20261208', ..., run_date='20261208')` with **no screen gate**, so the schedule runs epochs 20 to 160), `slurm/celeba_steplr.slurm` (copy of the overparam wrapper with the new ops path), `scripts/collect_celeba_ablation.py` (names N1i-3x and N1i-12x), `tests/`, and new files under `docs/celeba128-steplr-20261208/`. Keep the existing arms and studies byte-for-byte unchanged in behaviour.

Do not edit `model_jit.py`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, `reports/` (Report4 is final), `presentations/` or earlier evidence.

## Requirements
1. The initial state dict and post-construction RNG of both arms equal `mlp_init`'s, tensor for tensor. The optimizer groups after warmup show the projections at 1.5e-4 and 6e-4 and every other parameter at 5e-5. A 2-step CPU fixed-gradient check confirms that only the projection updates change, by the factor 3 or 12.
2. Every existing arm is unchanged against `main`: run the existing `tests/check_*.py`. All of them pass, with at most two CPU threads. Write `docs/celeba128-steplr-20261208/cpu.json`.
3. Torch: preflight both arms (at most 50 steps, 30 minutes, H200 if available). The loss must be finite at both rates; 6e-4 is the highest FFN rate the project has used, so report the loss trace. E0: if `eval_hashes` for `steplr` equals the overparam study's, reuse its passed `E0.json` and record that you did. Otherwise run E0 as in the template. Write `readiness.json`, `timing.json` (N1i-4x's measured stage seconds may be reused for both arms if the preflight step time agrees within 10 %), `E0.json`, and a README with the launch commands.
4. `python -B scripts/submit_celeba_ablation.py --study steplr --dry-run` prints 8 training and 8 FID stages per arm (epochs 20 to 160). **Do not submit the training chains.**

## Limits
Preflight and, if needed, E0 are approved on Torch with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. If `ssh torch` fails, stop and report it: do not retry logins and do not change SSH settings or keys. Do not touch any other job. Do not commit, push or merge.

## Stop conditions
Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a check fails for a reason other than your own bug, a preflight loss is non-finite, a job waits more than 1 hour, or a requirement conflicts with the code or Addendum 11.

## Report
Use the format in `handoffs/README.md`, written to `round-1-report.md` in this folder.
