# ODE insight, Part 2: M4's hidden flow and the generative flow

2 Dec 2026 · Implementer: Codex · Reviewer: Claude · Protocol: [docs/report4/ode-insight/protocol.md](../../docs/report4/ode-insight/protocol.md), Amendment 2

## Goal

Every measurement of Amendment 2 (2A and 2B) exists in tables that hold all inputs of its readings. Claude applies the readings; you do not interpret.

## Context

- Amendment 2 fixes the models, measurements and readings. Do not change it.
- Reuse your Part 1 code in `studies/ode_insight_20261202/` (input bank, EMA loading, FID, precision handling, export checks) and its records in `docs/report4/ode-insight/`.
- Checkpoints at epoch 160 under `/scratch/zz5070/ODE_FFN/runs/celeba/`: native `20261114-b16-swiglu-s0-to160`, K1 `20261114-b16-isrud-w1200-k1-s0`, W3 `20261201-diag-w3071-s0`, W3 twin `20261201-diag-linear-w3071-s0`, G2 `20261202-swiglu-ode2-s0`. M4 is the checkpoint you verified in Part 1, round 6.

## Scope

Create or change only:
- `studies/ode_insight_20261202/` (new files; change existing ones only to extend checks);
- `docs/report4/ode-insight/`: `m4-flow.csv`, `generative-fid.csv`, `generative-trajectory.csv`, extensions of `results.json` and `execution.md`, and at most two figures.

Do not edit `README.md`, `protocol.md`, or any trainer file. Raw output goes under `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/part2/`. Existing checkpoints are read only.

## Requirements

1. **Identity.** Verify each checkpoint's SHA256 against the records and use EMA 0.9999. The stored model must be reproduced exactly by your instrumented forward pass before anything is measured.
2. **2A.** Choose the 256 round-trip tokens with a fixed seed, spread over blocks' inputs and all five t values, and record the choice. If a saved milestone for M4 is missing, list it and continue.
3. **2B, FID10k.** Six models × four step counts, all on one GPU type, same initial noise. Check that the 50-step sampler call is the one used in Part 1 and that M4 at 50 steps reproduces its Part 1 FID10k (28.788) within 0.1. K1 must reproduce 29.174 within 0.1 (that run used an A100; report both cards if they differ).
4. **2B, trajectories.** 512 fixed samples. State the exact formulas for straightness, turning and the Hutchinson estimate (number of probes, noise seed) in `execution.md`.
5. **Independent check.** Recompute D(N) and every pooled statistic from the raw rows in `verify_export.py`.

## Limits

- Probe first. If the projected total for 2A and 2B exceeds 8 GPU-hours, stop and report the projection.
- `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Any GPU type for 2A and trajectories; one type for all FID10k.
- No training, no new architecture, no other job touched. Do not commit, push or merge.

## Stop conditions

`STATUS: BLOCKED` with numbered questions if an identity or reproduction check fails, a measurement is not defined well enough to implement, or a requirement conflicts with the code or the records. If a queue wait exceeds 2 hours for the pinned GPU type, say so and propose another type; do not wait silently.
