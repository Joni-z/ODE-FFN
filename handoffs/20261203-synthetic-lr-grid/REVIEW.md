# Review: S2 synthetic learning-rate grid

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_0a31813af8d0`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Nothing existing changed.
- **Read:** `grid.py`, `evaluate_grid.py` and the first part of `collect_grid.py`. `probe.py`, `train_grid.py` and `verify_grid.py` were not read line by line.
- **Rerun by the reviewer:** `verify_grid.py` (112 s): 420 scores, 140 medians, 14 choices, 368,640 fold signs and the 96 reused S1 banks pass. The readings were recomputed from `lrgrid.csv` by a separate script and agree. The trainings were not rerun.
- **Grid edge.** Nine of the 14 chosen factors are the lowest one (0.5). The optimum of those cells may be lower, so the S2 comparisons are made on a truncated grid. An extension is registered as S2b.
- **One small choice.** The table picks the better ISRU cell, and the better ordinary cell, by confirmation score. Picking by the selection median gives the same cells.
- **Readings** are on [the results page](../../docs/report4/ode-properties/README.md#s2-the-synthetic-ranking-does-not-survive-a-learning-rate-grid).

## Round 2, S2b (Orca `ctx_a0fd8e10ade4`) · **Accepted**

- **Scope.** Seven new files. The committed S2 tables are byte-identical (the worker's check and the reviewer's `git status`).
- **Rerun by the reviewer:** `verify_extended.py` (177 s): 672 scores, 224 medians, 14 choices and 589,824 fold signs pass.
- **The Ring8 reading depends on a choice that the protocol did not fix.** The registered text does not say on which stream the better ISRU cell and the better ordinary cell are chosen. The table chooses them by the confirmation score, as in S2. By that rule O / C is 0.848 and the ODE lead survives tuning. If the cells are chosen on the selection stream, as the learning rates are, O is Euler-1 (confirmation 0.076), C is the plain MLP (0.076) and O / C is 1.008. Both are reported, and no ODE lead is claimed. In round 1 the reviewer wrote that the two rules give the same cells. That held for the S2 grid and does not hold for the extended one.
- **Truncation.** One of the 14 chosen factors is still the lowest (Ring8 SwiGLU, 0.0625). Its scores at the three lowest factors are 0.077, 0.076 and 0.076, so a lower one is unlikely to change the comparison. By the protocol the grid is not extended again.
