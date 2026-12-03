# Review: S2 synthetic learning-rate grid

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_0a31813af8d0`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Nothing existing changed.
- **Read:** `grid.py`, `evaluate_grid.py` and the first part of `collect_grid.py`. `probe.py`, `train_grid.py` and `verify_grid.py` were not read line by line.
- **Rerun by the reviewer:** `verify_grid.py` (112 s): 420 scores, 140 medians, 14 choices, 368,640 fold signs and the 96 reused S1 banks pass. The readings were recomputed from `lrgrid.csv` by a separate script and agree. The trainings were not rerun.
- **Grid edge.** Nine of the 14 chosen factors are the lowest one (0.5). The optimum of those cells may be lower, so the S2 comparisons are made on a truncated grid. An extension is registered as S2b.
- **One small choice.** The table picks the better ISRU cell, and the better ordinary cell, by confirmation score. Picking by the selection median gives the same cells.
- **Readings** are on [the results page](../../docs/report4/ode-properties/README.md#s2-the-synthetic-ranking-does-not-survive-a-learning-rate-grid).
