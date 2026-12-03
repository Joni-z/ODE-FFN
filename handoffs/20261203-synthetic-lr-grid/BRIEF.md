# S2: learning-rate grid on Ring8 and Product16

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [protocol.md, S2](../../docs/report4/ode-properties/protocol.md)

## Goal

The 50 trainings of S2 and their evaluations are done and tabulated. Claude applies the readings.

## Context

- Reuse `studies/ode_properties_20261202/ladder/` (trainer binding, evaluation, folds, verifier) and the equal-compute protocol in `docs/report4/equal-compute/`, which defines the selection and the confirmation streams.
- The Euler-1 and midpoint-4 cells at factor 1 exist from S1. Reuse them only if they are bitwise what this study would train. Otherwise train them again and say so.

## Scope

New files in `studies/ode_properties_20261202/lrgrid/` and `docs/report4/ode-properties/`: `lrgrid.csv`, `lrgrid.json`, `lrgrid-execution.md`. Raw output under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261203/lrgrid/`. Do not edit existing studies, the protocol, the derivations or anything else.

## Requirements

1. The plain MLP and the linear flow use the same shell and the same initial projections as the ISRU cells where that is defined. State the parameter count of every cell.
2. The learning rate is the base rate times the factor for all parameters. Everything else is the recorded recipe.
3. A training with a non-finite loss is kept as a failed cell and reported, not repeated with other settings.
4. Choose the rate on the selection stream only. Report the chosen factor and the full grid on both streams.
5. A verifier recomputes every median and every choice from the saved arrays.

## Limits

Mac mini CPU only, `local-archive/workspace/.venv-test/bin/python`, at most three workers with one thread each. Seed 0 only. Probe first. Finish Ring8 before Product16, and stop if the projected total exceeds 12 hours of wall time. No SSH. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if the recipe cannot be reproduced or the protocol leaves a decision open.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
