# Review: S1 solver ladder

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_c0d545a7941b`) · **Accepted**

- **Scope.** Only new files in the folders the brief names, plus the raw output. Nothing existing changed.
- **Read:** `ladder.py`, `folds.py`, `evaluate.py`, `train_task.py` and `verify.py`. `collect.py` and `probe.py` were not read.
- **Rerun by the reviewer:** `verify.py` (47 s): 180 pooled scores, 1,080 flow records and the finite differences pass. The trainings and the sampling were not rerun.
- **Strong internal check:** both midpoint-4 cells reproduce the archived 20k weights and all 16 generated banks bit for bit, so the trainer and the evaluator match the earlier study.
- **Readings** were recomputed by the reviewer from `ladder.csv`: see [the results page](../../docs/report4/ode-properties/README.md).
- **Added by the reviewer:** `eigen_parity.py`, an exploratory check of P8 on the saved hidden states.
