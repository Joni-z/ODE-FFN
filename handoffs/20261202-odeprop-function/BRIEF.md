# ODE properties: E1 collapse, E2 linear replacement, E6 FID10k noise

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [docs/report4/ode-properties/protocol.md](../../docs/report4/ode-properties/protocol.md) (E1, E2, E6) · Theory: [derivations.md](../../docs/report4/ode-properties/derivations.md) (P1, P2)

## Goal

The three measurements are made and tabulated with every input of their readings. Claude applies the readings.

## Context

- Reuse `studies/ode_insight_20261202/` (input bank, EMA loading, sampler, FID code, Torch job pattern) and the FID10k setup of that study, including its noise stream check.
- R1, T and T2 have linear flows `y + P y`. P1 gives the collapsed weights exactly.

## Scope

New files in `studies/ode_properties_20261202/function/` and `docs/report4/ode-properties/`: `function.csv`, `function.json`, `function-execution.md`. Raw output under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function/`. Do not edit the protocol, the derivations or anything else.

## Requirements

1. The instrumented native models reproduce the recorded outputs before anything is replaced.
2. Collapse is done in float64 and the collapsed module is checked in float32 and bf16. For E1 the collapsed forward must match the original to rounding; if it does not, stop and say why.
3. E2 fits on images 0 to 1023 and tests on 1024 to 2047. The least-squares system uses all tokens of the fit half. Report the conditioning.
4. E6 uses the existing sampling seed only, with one 50,000-sample stream cut into five disjoint blocks of 10,000. No new seed. Check that the first block's FID10k is consistent with the stream used elsewhere.
5. A verifier recomputes every tabulated median and difference from the raw rows.

## Limits

Any GPU type, `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Probe first, and stop if the projected total exceeds 6 GPU-hours. No training. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if an identity check fails or a requirement conflicts with the code or the records.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
