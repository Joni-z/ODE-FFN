STATUS: DONE

## Changes

The [execution table](../../docs/report4/ode-properties/ladder-execution.md) contains ten seed-0 trainings, 60 median SW2 entries and native-depth fold fractions. Each median covers the live 16k, 18k and 20k checkpoints. The [CSV](../../docs/report4/ode-properties/ladder.csv) covers all inference depths. The [JSON](../../docs/report4/ode-properties/ladder.json) includes all 180 checkpoint evaluations and 1,080 per-flow records.

All eleven worktree files are new.

| Directory | Files |
|---|---|
| `studies/ode_properties_20261202/ladder/` | `ladder.py` (model and training), `probe.py` (timings), `train_task.py` (five cells), `evaluate.py` (bank sampling and state capture), `folds.py` (Jacobians), `collect.py` (tables), `verify.py` (independent replay) |
| `docs/report4/ode-properties/` | `ladder.csv`, `ladder.json`, `ladder-execution.md` |
| `handoffs/20261202-odeprop-ladder/` | `round-1-report.md` |

The raw directory is `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261202/ladder/`. It holds 611 files, including `files.tsv`, which lists every other file with its byte count. Each evaluation archive retains all eight generated banks, sampled outer and hidden inputs, the six operators, every single-step determinant sign and the product across steps. The saved inputs allow the measurements to be replayed. The checkpoint and input-bank SHA-256 bindings accompany each evaluation.

## Checks

Run these commands from `/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance`. The first six commands create evidence in a fresh raw directory. The verifier can be rerun against the completed study.

```sh
py=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
s=studies/ode_properties_20261202/ladder
"$py" -B "$s/probe.py"
"$py" -B "$s/train_task.py" Ring8
"$py" -B -u "$s/evaluate.py" Ring8
"$py" -B -u "$s/train_task.py" Product16
"$py" -B -u "$s/evaluate.py" Product16
"$py" -B -u "$s/collect.py"
"$py" -B -u "$s/verify.py"
git diff --check
```

| Command or check | Exit | Key output |
|---|---:|---|
| `probe.py` | 0 | Three concurrent single-thread CPU workers. Probe wall time 11.773 s. Projection 4.294 h against the 12 h limit. |
| `train_task.py Ring8`, then `evaluate.py Ring8` | 0, 0 | Five 20,000-update endpoints and 90 evaluations. Ring8 completed at 22:56:31 on 2 December, before Product16 training started. |
| `train_task.py Product16`, then `evaluate.py Product16` | 0, 0 | Five 20,000-update endpoints and 90 evaluations. Product16 completed at 00:05:30 on 3 December. Times are UTC+8. |
| Native midpoint-4 endpoint replay in both evaluators | 0 | Model tensors, runtime buffers and training data-generator states matched the archive exactly. Generated arrays were bitwise equal in all 16 banks. Archived endpoint pooled SW2 reproduced at 0.071 on Ring8 and 0.052 on Product16. |
| `collect.py` | 0 | `60 matrix entries; 180 checkpoint evaluations` |
| `verify.py`, final replay | 0 | All 180 pooled SW2 scores matched independent NumPy projection and sorting within 1.110e−16. All 60 matrix rows, 1,080 flow records, CSV fields and Markdown tables verified from saved arrays. |
| Finite differences inside `verify.py` | 0 | Ring8, midpoint-4, 20k, native depth. All signs agreed across six flows and three sampled states per flow. The maximum elementwise errors were 3.960e−10 for a step Jacobian and 8.737e−10 for the composed Jacobian. Maximum single-step log-absolute-determinant error was 4.535e−10. |
| `git diff --check` | 0 | No output. |

The raw receipts are `probe/projection.json`, both task completion JSONs, the ten training receipts under `logs/`, and `verification.json`. `source-bindings.json` records the initial files and `delivery-bindings.json` records the verified scripts and tables.

## Questions

None outstanding. The coordinator registered the live weights, confirmation banks, indexed trajectory states and per-step fold convention before the timing probe.

## Notes

The Mac mini used its Apple M1 CPU with up to three single-thread compute processes. The probe through successful verification took **2.870 h wall time**. Training and sampling through the second task's evaluation receipt took 2.819 h from the probe decision. Summed training and evaluation worker elapsed time was 8.172 h. All jobs ran locally and had no scheduler IDs.

The run followed the brief without deviations. The first verifier invocation exited 2 when Python imported a historical collector during the Markdown check. After the local import was corrected, the verifier reread the same arrays and passed. The original failure is in `logs/verify.log`. The successful replay is in `logs/verify-final.log`. Claude applies the registered readings.
