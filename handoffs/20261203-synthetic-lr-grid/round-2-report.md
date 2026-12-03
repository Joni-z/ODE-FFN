STATUS: DONE

## Changes

All 42 new seed-0 trainings reached 20,000 updates. The extended grid contains 112 configurations across seven architectures, eight learning-rate factors and two tasks. Each architecture and task selected the factor that minimized its selection-stream median. Ring8 SwiGLU selected ×0.0625, leaving one of the 14 choices at the lower boundary.

| New file | Contents |
|---|---|
| [run_extended.py](../../studies/ode_properties_20261202/lrgrid/run_extended.py) | Three-worker timing probe and S2 training/evaluation with a separate raw directory |
| [collect_extended.py](../../studies/ode_properties_20261202/lrgrid/collect_extended.py) | Eight-factor collection, selection and tables |
| [verify_extended.py](../../studies/ode_properties_20261202/lrgrid/verify_extended.py) | Independent replay from both raw archives and old-file checksums |
| [lrgrid-extended.csv](../../docs/report4/ode-properties/lrgrid-extended.csv) | All 112 rows, full-precision medians, checkpoint scores, choices and Euler fold counts |
| [lrgrid-extended.json](../../docs/report4/ode-properties/lrgrid-extended.json) | Both raw roots, source round and checkpoint/array/bank hashes for every evaluation |
| [lrgrid-extended-execution.md](../../docs/report4/ode-properties/lrgrid-extended-execution.md) | Selection and confirmation tables, base/tuned comparisons and fold counts |
| `handoffs/20261203-synthetic-lr-grid/round-2-report.md` | This report |

Input evidence comes from the committed S2 grid and its original archives. New raw output is at `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261203/lrgrid-extended/`. It contains 42 training receipts, 630 checkpoint files, 126 checkpoint evaluation receipts and 252 sample archives. The original five factors retain their S2 raw paths.

## Checks

Commands ran from `/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance`.

```sh
py=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
s=studies/ode_properties_20261202/lrgrid
"$py" -B -u "$s/run_extended.py" probe
"$py" -B -u "$s/run_extended.py" Ring8
"$py" -B -u "$s/run_extended.py" Product16
"$py" -B -u "$s/collect_extended.py"
"$py" -B -u "$s/verify_extended.py"
git diff --exit-code HEAD -- docs/report4/ode-properties/lrgrid.csv docs/report4/ode-properties/lrgrid.json docs/report4/ode-properties/lrgrid-execution.md
git diff --check
```

| Command | Exit | Key output |
|---|---:|---|
| `run_extended.py probe`, first attempt | 1 | Spawned Python processes resolved the S1 module of the same name. The probe stopped before experimental training started. The traceback is in `probe.log`. |
| `run_extended.py probe`, final | 0 | Three single-thread processes. Projection **1.396 h** against the 6 h limit, including verification of all 112 cells. |
| `run_extended.py Ring8` | 0 | 21 trainings, 63 checkpoints scored on both streams. Training took 824.471 s and evaluation took 1,027.091 s. Ring8 finished at 13:54:32 UTC+8 before Product16 started. |
| `run_extended.py Product16` | 0 | 21 trainings, 63 checkpoints scored on both streams. Training took 848.183 s and evaluation took 1,050.317 s. |
| `collect_extended.py` | 0 | 112 rows, 336 checkpoint evaluations and 14 choices across all eight factors. |
| `verify_extended.py` | 0 | Recomputed 672 pooled SW2 scores, 224 medians, 14 factors and 589,824 Euler determinant signs. Maximum absolute SW2 difference 5.551e-17. The CSV, JSON and Markdown agreed. |
| Both Git checks | 0 | No output. SHA-256 hashes also matched the committed bytes of all three S2 result files. |

Raw verification evidence is in `probe.json`, `source-bindings.json`, the four task-stage receipts and `verification.json`. The verifier can be rerun against existing samples.

## Questions

None outstanding.

## Notes

The Mac mini used the Apple M1 CPU with up to three single-thread workers. Elapsed time from the first probe attempt through verified results was **1.113 h**. The two training and two evaluation stages totaled **3.109 worker-hours**, measured by summing worker elapsed times. All jobs ran locally without scheduler IDs.

The probe import path was corrected before launch. All 42 experimental trainings used the registered recipe and completed on their first attempt. The original S2 tables remain byte-identical to the committed version.
