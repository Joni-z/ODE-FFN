# ODE properties: E3 folds, E4 diagonal interventions, E5 solver order

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [docs/report4/ode-properties/protocol.md](../../docs/report4/ode-properties/protocol.md) (E3, E4, E5) · Theory: [derivations.md](../../docs/report4/ode-properties/derivations.md) (P3 to P5)

## Goal

The three measurements are made and tabulated with every input of their readings. Claude applies the readings.

## Context

- Reuse `studies/ode_insight_20261202/` (`control_maps.py` for token positions, Jacobians and determinants, the K1 and M4 solver code) and the checkpoint records in `docs/report4/ode-insight/results.json`.
- Amendment 3 control 3 already found folds in K1 at epoch 160. E3 extends it over epochs and models.

## Scope

New files in `studies/ode_properties_20261202/geometry/` and `docs/report4/ode-properties/`: `geometry.csv`, `geometry.json`, `geometry-execution.md`. Raw output under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry/`. Do not edit the protocol, the derivations, the earlier studies or anything else.

## Requirements

1. Reproduce the Amendment 3 control 3 values at epochs 0 and 160 for K1 and M4 from your own code before any new cell.
2. E3 uses the same 256 tokens per flow and the same seed. For W2 use `det(I + U Vᵀ D) = det(I_r + Vᵀ D U)` and check it against the full determinant on one flow.
3. Check the corollary of P3: no flow with `h‖P‖ < 1` (Euler) has a negative determinant. A violation is a bug. Stop and report it.
4. E4 replaces the operators at inference only. Report the velocity change and FID10k as in the ODE insight study, same noise stream.
5. E5 is float64, on the flow inputs of the bank's first 256 images. Report the fitted orders and slopes with the raw errors.
6. A verifier recomputes every tabulated median and slope from the raw rows.

## Limits

Any GPU with fast float64 (A100 or H100) for E3 and E5, `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Probe first, and stop if the projected total exceeds 8 GPU-hours. No training. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if an identity check fails, the corollary is violated, or a requirement conflicts with the code or the records.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
