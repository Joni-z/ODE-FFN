# E7: effective step size of the CelebA models

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [protocol.md, E7](../../docs/report4/ode-properties/protocol.md) · Theory: [derivations.md, P9](../../docs/report4/ode-properties/derivations.md)

## Goal

E7a and E7b are measured and tabulated with every input of their readings. Claude applies the readings.

## Context

- Full checkpoints (`model`, `optimizer`, `model_ema1`, `rng_state`) are in `/scratch/zz5070/ODE_FFN/runs/celeba/`. The run folders and FIDs are in the evidence folders under `docs/`. `util/celeba_ablation.py` lists the studies.
- Reuse the model loading, hooks and collapse of `studies/ode_properties_20261202/function/` and the training step of `engine_jit.py`. Take the recipe and the parameter groups from `main_jit.py` (`ffn_param_groups`), so N1i-2x and N1i-4x keep their scaled groups.

## Scope

New files in `studies/ode_properties_20261202/stepsize/` and `docs/report4/ode-properties/`: `stepsize.csv`, `stepsize.json`, `stepsize-execution.md`. Raw output under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize/`. Run folders and checkpoints are read only. Do not edit the protocol, the derivations or anything else.

## Requirements

1. The restored training state is exact: model, optimizer state and parameter groups are loaded as a resume would load them, and the learning rate is the one the recipe has at that epoch. Show for one model that one restored update equals the update of the real training code on the same batch.
2. The fixed stream of batches, times and noise is identical for all models and is recorded with hashes.
3. E7a: check κ on a small random example against the first-order loss change of a sign step, and report `‖AᵀG‖₁ / ‖G‖₁` and `‖G Wᵀ‖₁ / ‖G‖₁` separately.
4. E7b: the inputs x are the FFN inputs of the model before the updates. Report u after 1 and 8 updates, per block. All updates are discarded and no checkpoint is written.
5. A verifier recomputes every median, ratio and correlation from the raw rows.

## Limits

`SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`, one GPU type for all E7b cells. Probe first. Stop if the projected total exceeds 4 GPU-hours. If `ssh torch` fails, stop and report it. Touch no other job. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if requirement 1 fails, a checkpoint is missing, or the protocol leaves a decision open.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
