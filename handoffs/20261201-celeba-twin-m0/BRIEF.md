# CelebA128 twin M0, CPU only: W3 with its ISRU response removed

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md, Addendum 2](../../refine-logs/EXPERIMENT_PLAN.md#addendum-2-1-december-w3s-response-removed-twin-proposed-not-approved)

## Goal

The twin arm T exists in the code, every CPU check passes, and the launcher and collector know a third study, `twin`. **Nothing runs on Torch in this task.** The user has not approved the run yet. Preflight, E0 and training follow only after approval, in a later round.

## Context

- Read the plan's Addendum 2. It fixes the operator, the controls and the decision rule. Do not change it.
- Read `AGENTS.md`, `ffn.py` (`TwoFlowFFN`, `ISRU_DLayer`, `DiagonalOperator`, `LinearLayer`, `replace_ffn`, `WIDTHS`), `main_jit.py`, `util/celeba_ablation.py`, `util/ablation_proof.py`, `util/misc.py` (`save_operators`, `save_width_operators`), `scripts/celeba_ablation_stage.py`, `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py`, `slurm/celeba_width.slurm`, and the tests `tests/check_celeba_width.py` and `tests/check_celeba_width_results.py`.
- Records of the earlier rounds: `handoffs/20261130-celeba-width-m0/` and `handoffs/20261201-celeba-width-results/`.

## Scope

You may change, in your worktree only: `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/`, `tests/`, and new files under `docs/celeba128-twin-20261201/` (README and `cpu.json`).

Do not touch `docs/celeba128-ablation-20261130/`, `docs/celeba128-width-20261130/`, `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md` or `studies/`. Do not run SSH to Torch at all.

## Requirements

### The arm

- `--ffn diag_linear`, width 3071 only (refuse any other width). Run slug `diag-linear-w3071`.
- Shell and operator exactly W3's (`diag_flow`), with each flow `y + p_i ⊙ y` instead of `y + p_i ⊙ q(y)`. Reuse `DiagonalOperator`; keep the code small.
- Construction inside `fork_rng`, in the same order as W3, so the initial tensors equal W3's name for name and the post-construction RNG state equals native's.
- `operators-0000.pt` is written before the first update, as for W1–W3.
- Existing arms keep their behaviour.

### Study `twin`

- A third `Study` in `util/celeba_ablation.py`: operations directory `/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201/`, one arm, the registered count, its own wrapper `slurm/celeba_twin.slurm` and docs folder `docs/celeba128-twin-20261201/`.
- The launcher, stage script and collector accept `--study twin` with the gates W1–W3 used. The dry run prints 8 training stages and 8 FID jobs.
- Collector `results` for `twin`: the same receipt checks as the width study, then the two registered contrasts J = T − W3 (W3 from `docs/celeba128-width-20261130/results.csv`) and G = T − native (from `matched-FID.csv`), with the existing `verdict`. Write no interpretation.
- The twin's launch commit is not known yet. Keep `COMMITS['twin']` as `None`; `status` and `results` refuse with a clear message until Claude sets it after launch.
- The R1/R4 and W1–W3 `results` phases still reproduce their committed files byte for byte. They read Git and are read-only on Torch; for this task, prove it with the existing local fixtures instead of SSH.

### CPU checks (in `tests/`, at most two threads)

1. **Counts.** 4,723,198 FFN parameters per block and 130,402,536 in total.
2. **Restriction of W3.** In float64, T equals W3 with q replaced by the identity, after copying all tensors. Largest absolute difference ≤ 1e−12.
3. **Function class.** In float64, T equals an ungated SiLU MLP with `W_in' = diag(1 + p_1) W_in` and `W_out' = W_out diag(1 + p_2)`. Largest absolute difference ≤ 1e−12.
4. **Initialization.** T's initial tensors equal W3's name for name; backbone tensors and the post-construction RNG state equal native's.
5. **Existing arms unchanged** against the commit your worktree was cut from: `swiglu`, `isru_d` (orders 1 and 8), `midpoint`, `linear_shell`, `swiglu_narrow`, `shared_flow`, `lowrank_flow` and `diag_flow`. Initial-state fingerprint, fixed-batch loss and gradients identical.
6. **Resume** refuses a mismatched `ffn` or width for `diag_linear`.
7. **Collector fixtures** for `twin`: expected verdicts on a fake complete run, refusals on a missing epoch, a wrong job id or wrong source hashes, and refusal while `COMMITS['twin']` is `None`.
8. The existing `tests/check_*.py` still pass. Record the twin's CPU proof in `docs/celeba128-twin-20261201/cpu.json`.

## Acceptance checks

- All eight checks pass. Report the exact commands and output.
- `python -B scripts/submit_celeba_ablation.py --study twin --dry-run` prints 8 training and 8 FID allocations and submits nothing.
- `git status` shows only files in scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if a count differs from the plan, check 2, 3 or 5 fails for a reason other than a bug in your code, or any requirement conflicts with the code or the plan.

## Approvals

- CPU work on the Mac mini only, at most two threads. No SSH, no Slurm, no GPU.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
