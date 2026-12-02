# Ring8 trajectory metrics

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Protocol: [docs/report4/ring8-trajectories/protocol.md](../../docs/report4/ring8-trajectories/protocol.md)

## Goal

The three metrics of the protocol are measured for five models at six checkpoints and for the exact field, and tabulated. Claude applies the reading; you do not interpret.

## Context

- Model loading and checkpoint identity checks: `studies/muon_pd_20261102/sharing_trajectory_20261130/evaluate_cell.py` and `sharing_late_20261201/score.py`. The sampler is `base.train.generated_samples`. The exact field is the law's `velocity(x, t)` in `studies/muon_pd_20261102/reference/synthetic/data.py`.
- The metric definitions used on CelebA are in `trajectory` in `studies/ode_insight_20261202/generative.py`.

## Scope

- New files in `studies/ring8_trajectories_20261202/`, and `docs/report4/ring8-trajectories/`: `results.csv`, `results.json`, `execution.md`.
- Do not edit `protocol.md`, existing studies, other evidence or anything else. Raw output goes under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ring8-trajectories-20261202/`.

## Requirements

1. Reuse the recorded checkpoint paths and verify their digests against the published records.
2. The instrumented sampler reproduces `generated_samples` exactly on every checkpoint: endpoints are equal elementwise. State the result, do not assume it.
3. Compute the Jacobian by automatic differentiation. Check it against central finite differences on one model and on the exact field.
4. Write a verifier that recomputes every tabulated mean from the saved per-sample arrays.

## Limits

- Mac mini CPU only, `local-archive/workspace/.venv-test/bin/python`, at most three workers with one thread each, and at most 2 hours of wall time. Project the time from a probe first and stop if it exceeds that.
- No SSH, no training, no additional seeds. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if the sampler cannot be reproduced exactly, a checkpoint or its digest is missing, or the protocol leaves a decision open.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
