STATUS: DONE

## Changes

The [execution tables](../../docs/report4/ode-properties/lrgrid-execution.md) give the grid, selection choices, confirmation comparisons and Euler fold counts. The [CSV](../../docs/report4/ode-properties/lrgrid.csv) contains every checkpoint score and median. The [JSON](../../docs/report4/ode-properties/lrgrid.json) binds the checkpoint, arrays and fixed bank for each evaluation.

| New worktree files | Purpose |
|---|---|
| `studies/ode_properties_20261202/lrgrid/grid.py` | Five original architectures, two added architectures, scaled AdamW groups, asset and S1 reuse checks |
| `studies/ode_properties_20261202/lrgrid/probe.py` | Paired initialization checks and three-process wall-time projection |
| `studies/ode_properties_20261202/lrgrid/train_grid.py` | Per-task training through the pinned synthetic trainer |
| `studies/ode_properties_20261202/lrgrid/evaluate_grid.py` | Native-depth scoring, S1 replay and Euler fold counts |
| `studies/ode_properties_20261202/lrgrid/collect_grid.py` | Selection medians, choices and confirmation tables |
| `studies/ode_properties_20261202/lrgrid/verify_grid.py` | Independent recomputation from the retained samples |
| `docs/report4/ode-properties/` | `lrgrid.csv`, `lrgrid.json`, `lrgrid-execution.md` |
| `handoffs/20261203-synthetic-lr-grid/` | `round-1-report.md` |

Raw inputs come from `coefficient-20261116/`, `data/synthetic/` and the S1 archive under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/`. S2 writes only under `ode-properties-20261203/lrgrid/` there. The training logs and local worker PIDs are in `logs/{Ring8,Product16}/`. Each raw checkpoint evaluation contains per-stream samples and SHA-256 bindings. The two one-step cells also retain hidden inputs, operators and signs on the confirmation stream.

## Checks

Commands ran from `/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance`. The probe, training, evaluation and collection create files exclusively. The verifier can be rerun on completed evidence.

```sh
py=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
s=studies/ode_properties_20261202/lrgrid
"$py" -B -u "$s/probe.py"
"$py" -B -u "$s/train_grid.py" Ring8
"$py" -B -u "$s/evaluate_grid.py" Ring8
"$py" -B -u "$s/train_grid.py" Product16
"$py" -B -u "$s/evaluate_grid.py" Product16
"$py" -B -u "$s/collect_grid.py"
"$py" -B -u "$s/verify_grid.py"
git diff --check
```

| Command | Exit | Key output |
|---|---:|---|
| `probe.py` | 0 | All seven architectures had the paired backbone. All six P copies and six Xavier W copies per applicable model matched. S1 step-0 parameters, buffers, data RNG, optimizer groups and all 12 late checkpoint hashes passed. Projected 3.187 h for 70 cells including sampling and verification, against 12 h. |
| `train_grid.py Ring8` | 0 | 33 new trainings completed 20k updates. Two S1 configurations were reused. Wall time 1,405.080 s. |
| `evaluate_grid.py Ring8` | 0 | 105 checkpoints × 2 streams. Wall time 1,754.428 s. Completed at 12:24:14 UTC+8, before the first Product16 cell started. |
| `train_grid.py Product16` | 0 | 33 new trainings completed 20k updates. Two S1 configurations were reused. Wall time 1,302.964 s. |
| `evaluate_grid.py Product16` | 0 | 105 checkpoints × 2 streams. Wall time 1,766.042 s. Completed at 13:15:25 UTC+8. |
| `collect_grid.py` | 0 | 70 cells, 210 checkpoints, 14 architecture/task factors chosen on the selection stream. |
| `verify_grid.py` | 0 | 420 NumPy score recomputations, 140 stream medians, 14 selection choices and all CSV / Markdown entries passed. Maximum absolute SW2 difference 5.551e-17. All 368,640 Euler determinant signs and 96 S1 confirmation sample banks passed. |
| `git diff --check` | 0 | No output. |

The raw archive contains 990 new milestone checkpoint files and 420 evaluation archives, plus 70 training receipts and 210 checkpoint evaluation receipts. The bindings for the 12 reused late S1 checkpoints are in `probe.json`. The independent replay summary is in `verification.json`.

## Questions

None outstanding.

## Notes

The coordinator expanded the original 50-cell brief by 20 trainings before the probe. The [S2 conventions](https://github.com/Joni-z/ODE-FFN/blob/98340e6/docs/report4/ode-properties/protocol.md#s2-conventions-3-december-before-any-s2-training) define the bias-free plain and linear controls, both one-step fold measurements, and the separate S-N1/S-R1 pair. The original five architectures determine O and C. Each model uses its own selection-stream minimum. Claude applies the registered readings.

Apple M1 Mac mini CPU, at most three single-thread compute workers, PyTorch 2.10.0 and NumPy 2.2.6. The timing probe through verified results took **1.774 h wall time**. The four training/evaluation stages used **5.149 aggregate worker-hours** (sum of worker elapsed times). All processing ran locally without scheduler job IDs. All new runs used model seed 0. There were no other deviations from the amended brief and no failed cells.
