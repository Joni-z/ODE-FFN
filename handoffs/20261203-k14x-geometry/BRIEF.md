# E3b: folds and norms of K1-4x

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [protocol.md, E3b](../../docs/report4/ode-properties/protocol.md)

## Goal

The fold scan and the operator norms of K1-4x at epochs 20, 40, 60, 80 and 100 are measured and tabulated next to K1's. Claude applies the reading.

## Context

- The E3 code is in `studies/ode_properties_20261202/geometry/`, with its table `docs/report4/ode-properties/geometry.csv`. The K1-4x checkpoints are full numbered ones in `/scratch/zz5070/ODE_FFN/runs/celeba/20261203-isrud-4x-w1200-k1-s0/`, the per-epoch operators are in its `operators/`.
- The model is `ffn='isru_d_4x'`, order 1, EMA 0.9999 as in E3.

## Scope

New files in `studies/ode_properties_20261202/geometry4x/` and `docs/report4/ode-properties/`: `geometry-k14x.csv`, `geometry-k14x.json`, `geometry-k14x-execution.md`. Raw output under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/geometry4x/`. Do not edit the E3 files, the protocol or anything else. Run folders are read only.

## Requirements

1. Reproduce one existing K1 cell of E3 (epoch 100) with your code before any K1-4x cell: same folded flows and tokens, and the same log-determinants to 1e-8.
2. Report per flow: folded tokens, h times the norm, and the norm. Report per epoch: folded flows, folded tokens out of 6,144, and the median and largest norm.
3. A verifier recomputes every number from the raw rows.

## Limits

`SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`, one H100 or A100. Probe first, and stop if the projected total exceeds 1 GPU-hour. If `ssh torch` fails, stop and report it. Touch no other job. Do not commit, push or merge.

## Stop conditions and report

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if the reproduction fails or the protocol leaves a decision open. Report in the format of `handoffs/README.md`, as `round-1-report.md` in this folder.
