# ODE properties: S1 solver ladder on Ring8 and Product16

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [docs/report4/ode-properties/protocol.md](../../docs/report4/ode-properties/protocol.md) (S1) · Theory: [derivations.md](../../docs/report4/ode-properties/derivations.md) (P3, P5)

## Goal

Ten seed-0 trainings (five solvers, two tasks) and the train-by-inference matrix of S1 are done and tabulated with the fold fractions and norms. Claude applies the readings.

## Context

- The existing synthetic trainer and the state-flow family (`state_midpoint4`) are in `studies/muon_pd_20261102/`, with the equal-compute protocol in `docs/report4/equal-compute/`. Reuse them unchanged where possible. Read `docs/report4/sharing-equivariance/protocol.md` for the recipe.
- Two-step training was tried on 22 November (`docs/report4/reduced-state/`); read it before you choose names.

## Scope

New files in `studies/ode_properties_20261202/ladder/` and `docs/report4/ode-properties/`: `ladder.csv`, `ladder.json`, `ladder-execution.md`. Raw output under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261202/ladder/`. Do not edit existing studies, the protocol, the derivations or anything else.

## Requirements

1. If a requested solver does not exist in the trainer, add it in your new folder with the same drift. Do not change the existing trainer. The midpoint-4 cell must reproduce the recorded `state_midpoint4` run where it exists, or say why not.
2. Evaluation follows the equal-compute protocol: same banks, 256 directions, pooled SW2, Heun128 outer sampler.
3. Folds and `‖P‖` are measured at 1,024 states from the model's own trajectory, with the determinant checked on one cell against finite differences.
4. A verifier recomputes every tabulated number from the saved arrays.

## Limits

- Mac mini CPU only, `local-archive/workspace/.venv-test/bin/python`, at most three workers with one thread each. Formal trainings use seed 0 only.
- Probe first. Run the cells in an order that finishes the Ring8 column before Product16, and stop if the projected total exceeds 12 hours of wall time.
- No SSH, no Torch. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if the recipe cannot be reproduced, a solver needs a change in existing code, or the protocol leaves a decision open.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
