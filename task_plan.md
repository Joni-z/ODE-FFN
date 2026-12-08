# Task plan

Updated 8 December 2026. The user paused the project on 8 December after the final talk was prepared. Report 4 is final. Nothing is registered or running. Results are in [STATUS.md](STATUS.md).

## Resume checklist

1. Read [STATUS.md](STATUS.md), [notes.md](notes.md) and the working rules in [AGENTS.md](AGENTS.md).
2. Bring every checkout to `main` with fast-forward pulls. The MacBook checkout is under `~/Documents/NYU/Researches/ODE FFN/ODE-FFN`. Check for local changes there first, because the user edits the talk files by hand.
3. Ask the user to log in to Torch (`ssh torch`), then confirm with `ssh -O check torch`. Never retry logins.
4. Register any new run as an addendum in [EXPERIMENT_PLAN.md](refine-logs/EXPERIMENT_PLAN.md) before launch, with hypothesis, arms, controls, budget and stop rule. Seed 0 only.
5. Dispatch engineering through Orca workers with a brief under `handoffs/` ([workflow](handoffs/README.md)), review the diff, then launch from a frozen checkout of the merged commit.

## Open questions

These are candidates only. None is registered.

| Question | Why it matters | Smallest test |
|---|---|---|
| Does SwiGLU also gain from a larger FFN learning rate? | The claim that a plain MLP ties SwiGLU compares a tuned MLP with SwiGLU at the base rate. S4 (rate 4x) was stopped at epoch 100 while worse | SwiGLU at FFN rate 2x and 4x to epoch 160 |
| Do the epoch-160 rankings hold once FID converges? | FID is still falling at epoch 160 for every model | Continue native SwiGLU and N1i-12x past epoch 160 |
| Is a per-module learning rate the general lesson? | The FFN benefits from a larger step than the rest of JiT | A sweep of the FFN rate on the plain MLP |
| What do the six stopped arms do at epoch 160? | Two epoch-100 screens have already reversed by epoch 160 | Continue only the arm a new question needs |

## Housekeeping

- Four uncommitted path fixes stay in the Mac mini working tree. They are `reports/report3/verify_report.py` (inside the finalized Report 3) and three files in `studies/muon_pd_20261102/coefficient_20261116/`. Decide with the user before committing them.
- Merged worktrees under `~/Projects/ODEFFN-worktrees/` were never removed.
- FID10k noise between sampling seeds is unmeasured and waits for the user's decision on seeds.

## Closed

- The talk deck, the script and Report 4 are final ([presentations](presentations/README.md), [Report 4 record](reports/report4/finalization.json)).
- Addendum 11 answered Report 4's open hypothesis H1 on 8 December.
- The November analytic-target Heun2048 cohort was cancelled by the user on 17 November. Do not resume it.

Earlier plans are archived in [docs/history/2026-12-08-pause](docs/history/2026-12-08-pause/task_plan.md) and [2026-12-02](docs/history/2026-12-02-before-compaction/task_plan.md).
