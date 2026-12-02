# Task plan

Updated 2 December 2026. Results are in [STATUS.md](STATUS.md). Experiments are registered in [EXPERIMENT_PLAN.md](refine-logs/EXPERIMENT_PLAN.md) (CelebA) or in a `protocol.md` beside the evidence, before launch.

## Now

- [ ] **ODE insight controls** ([Amendment 3](docs/report4/ode-insight/protocol.md), [brief](handoffs/20261202-ode-insight-controls/BRIEF.md)): K1's P under 4 and 16 midpoint steps, epoch-0 measurements, volume change. No training, at most 2 GPU-hours. Dispatched on 2 December to a Codex worker (Orca `ctx_e84668a43dc5`), which edits only `~/Projects/ODEFFN-worktrees/20261202-ode-insight-p2`.

## Next

- [ ] **Ring8 trajectory metrics** (registered in the ODE insight protocol, Mac mini CPU).
- [ ] **Report4 corrections:** the W3 twin is weak evidence about ISRU; W3's gain is a width result; Gexp is "not better", not "worse"; add the ODE insight findings once the controls are read.
- [ ] **Next design.** It needs a strict derivation from the ODE or support from past experiments.

## Deferred or open

- FID10k noise: waits for the user's answer on sampling seeds.
- R1: extracting P as a separate item was deferred by the user on 30 November. ODE insight Part 1 already measured it at the milestones.
- Five uncommitted path fixes stay in the working tree, because one touches the finalized Report3: `docs/development.md`, `reports/report3/verify_report.py`, and three files in `studies/muon_pd_20261102/coefficient_20261116/`.
- Merged worktrees under `~/Projects/ODEFFN-worktrees/` were never removed.

## Closed without completion

- The November analytic-target Heun2048 cohort. The user cancelled its GPU workers on 17 November and nothing is running ([receipt](docs/research-assessments/2026-11-16-ode-mechanism/user-canceled-four-workers-20261117.json)). Do not resume it.

Completed items and earlier plans: [2 December snapshot](docs/history/2026-12-02-before-compaction/task_plan.md).
