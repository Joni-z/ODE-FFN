# Task plan

Updated 2 December 2026. Results are in [STATUS.md](STATUS.md). Experiments are registered in [EXPERIMENT_PLAN.md](refine-logs/EXPERIMENT_PLAN.md) (CelebA) or in a `protocol.md` beside the evidence, before launch.

## Now

- [ ] **Ring8 trajectory metrics** ([protocol](docs/report4/ring8-trajectories/protocol.md), [brief](handoffs/20261202-ring8-trajectories/BRIEF.md)): Codex worker `ctx_1124d4c8f815`, worktree `20261201-sharing-late`.
- [ ] **Report4 corrections and ODE insight findings** ([brief](handoffs/20261202-report4-insight/BRIEF.md)): Codex worker `ctx_8b6ca5e8413b`, worktree `20261202-report4-gate`.

## Next

- [ ] **Next design.** It needs a strict derivation from the ODE or support from past experiments.

## Deferred or open

- FID10k noise: waits for the user's answer on sampling seeds.
- R1: extracting P as a separate item was deferred by the user on 30 November. ODE insight Part 1 already measured it at the milestones.
- Five uncommitted path fixes stay in the working tree, because one touches the finalized Report3: `docs/development.md`, `reports/report3/verify_report.py`, and three files in `studies/muon_pd_20261102/coefficient_20261116/`.
- Merged worktrees under `~/Projects/ODEFFN-worktrees/` were never removed.

## Closed without completion

- The November analytic-target Heun2048 cohort. The user cancelled its GPU workers on 17 November and nothing is running ([receipt](docs/research-assessments/2026-11-16-ode-mechanism/user-canceled-four-workers-20261117.json)). Do not resume it.

Completed items and earlier plans: [2 December snapshot](docs/history/2026-12-02-before-compaction/task_plan.md).
