# ODE insight controls (Amendment 3)

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [docs/report4/ode-insight/protocol.md](../../docs/report4/ode-insight/protocol.md), Amendment 3

## Goal

The three controls of Amendment 3 are measured and tabulated, with every input of their readings. Claude applies the readings; you do not interpret.

## Context

- Amendment 3 fixes the measurements and readings. The reasons are in the two blind reviews under `handoffs/20261202-ode-insight-review/`.
- Reuse `studies/ode_insight_20261202/` (input bank, EMA loading, precision handling, `m4_paths.py`, export checks) and the records in `docs/report4/ode-insight/`, including the checkpoint hashes in `results.json`.
- The epoch-0 models are rebuilt from the recipe with seed 0, as in Part 1. Verify them against the recorded epoch-0 operators.

## Scope

- New files in `studies/ode_insight_20261202/`; change `verify_export.py` only to extend its checks.
- `docs/report4/ode-insight/`: `controls.csv`, plus extensions of `results.json` and `execution.md`.
- Do not edit `README.md`, `protocol.md`, any trainer file, or anything else. Raw output goes under `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls/`. Checkpoints are read only.

## Requirements

1. First, a read-only check that you can reach Torch (`ssh torch hostname`). If it fails, stop with `STATUS: BLOCKED`. Do not work around your sandbox.
2. The instrumented forward pass reproduces each stored model exactly before anything is measured.
3. Control 3: compute the log-determinant in float64 from the Jacobian of the discrete map the model uses. Check it on a small random P against a finite-difference Jacobian.
4. Recompute every reported median from the raw rows in `verify_export.py`.

## Limits

- Any GPU type, `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Probe first; stop and report if the projected total exceeds 2 GPU-hours.
- No training, no FID, no other job touched. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if an identity check fails, a measurement is not defined well enough to implement, or a requirement conflicts with the code or the records.

## Report

The format in `handoffs/README.md`.
