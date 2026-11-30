# CelebA128 twin2 M0: W2 with its ISRU response removed

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md, Addendum 4](../../refine-logs/EXPERIMENT_PLAN.md#addendum-4-1-december-w2s-response-removed-twin-epoch-100-screen)

## Goal

The arm T2 is implemented and checked, its CUDA preflight and E0 pass on Torch, and the launcher's dry run prints its chain. Claude submits the training chain after review. This repeats the twin M0 (`handoffs/20261201-celeba-twin-m0/`) for W2.

## Context

- The plan's Addendum 4 fixes the operator and the screen. Do not change it.
- Reuse the twin M0 as the template: `ffn.py` (`lowrank_layer`, `LinearLayer(operator=...)`, `WIDTHS`), `util/celeba_ablation.py` (`Study`, `TWIN`), `util/ablation_proof.py`, `util/misc.py`, `scripts/celeba_ablation_stage.py`, `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py`, `slurm/celeba_twin.slurm`, and the tests `tests/check_celeba_twin.py` and `tests/check_celeba_twin_results.py`.
- The user removed the approval step for Torch training on 1 December (see `AGENTS.md`). Preflight and E0 in this task need no further approval.

## Scope

In your worktree only: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-twin2-20261201/`. Do not touch the evidence folders of earlier studies, `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md` or `studies/`.

## Requirements

### Arm and study

- `--ffn lowrank_linear`, width 2048 only. Exactly W2's shell, factors and construction order, with each flow `y + U(Vᵀ y)` instead of `y + U(Vᵀ q(y))`. Slug `lowrank-linear-w2048-r192`.
- A fourth `Study`, `twin2`: operations `/scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201/`, wrapper `slurm/celeba_twin2.slurm` (account `torch_pr_637_tandon_advanced`), docs `docs/celeba128-twin2-20261201/`, count 130,347,264.
- Collector `results` for `twin2`: the receipt checks of the other studies, then J2 = T2 − W2 (W2 from `docs/celeba128-width-20261130/results.csv`) and G2 = T2 − native, with the existing `verdict`. `COMMITS['twin2'] = None` until Claude registers the launch. `status` prints T2 − W2 at every available epoch and T2 − native where the reference exists.
- The R1/R4, W1–W3 and twin `results` phases still reproduce their committed files byte for byte (prove it with the local fixtures).

### CPU checks (at most two threads)

1. Counts: 4,718,592 per block, 130,347,264 in total.
2. In float64, T2 equals W2 with q replaced by the identity (≤ 1e−12).
3. In float64, T2 equals an ungated SiLU MLP with `W_in' = (I + U_1 V_1ᵀ) W_in` and `W_out' = W_out (I + U_2 V_2ᵀ)` (≤ 1e−12).
4. T2's initial tensors equal W2's name for name; backbone and post-construction RNG equal native's.
5. Every existing arm unchanged against the commit your worktree was cut from, including `diag_linear`.
6. Resume refuses a mismatched `ffn` or width.
7. Collector fixtures for `twin2`, including the refusal while unregistered.
8. All existing `tests/check_*.py` pass. Record the proof in `docs/celeba128-twin2-20261201/cpu.json`.

### Torch

- Copy the worktree to `/scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201/src/` and check the source hashes.
- Preflight `lowrank_linear` (one GPU, ≤ 30 minutes, ≤ 50 steps) and E0 (native and K1 epoch-160 checkpoints within 0.3 of 24.304 and 27.789). Submit with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`.
- Write `readiness.json`, `timing.json` and `E0.json` with the collector's `--study twin2 preflight` and `e0` phases, and the README with the launch commands.
- `python -B scripts/submit_celeba_ablation.py --study twin2 --dry-run` prints 8 training and 8 FID allocations. **Do not submit the training chain.**

## Stop conditions

Stop with `STATUS: BLOCKED` if a count differs, check 2, 3 or 5 fails for a reason other than a bug in your code, E0 misses by more than 0.3 after diagnosis, a job waits more than 2 hours, or a requirement conflicts with the code or the plan.

## Approvals

Preflight and E0 on Torch are approved. Touch no other job. Do not commit, push or merge.
