STATUS: DONE

## Changes

Seven new files in the assigned worktree:

| File | Contents |
|---|---|
| [trajectory.py](../../studies/ring8_trajectories_20261202/trajectory.py) | Source and checkpoint binding, Heun observer, AD and per-source metrics |
| [measure.py](../../studies/ring8_trajectories_20261202/measure.py) | Timing probe, bounded CPU evaluation and table export |
| [verify.py](../../studies/ring8_trajectories_20261202/verify.py) | NumPy metric recomputation, endpoint identity and finite-difference checks |
| [results.csv](../../docs/report4/ring8-trajectories/results.csv) | Three means for each of 31 model or exact-field rows |
| [results.json](../../docs/report4/ring8-trajectories/results.json) | Checkpoint and array digests, full-precision means, probe and run timing |
| [execution.md](../../docs/report4/ring8-trajectories/execution.md) | Measurement details and reproduction commands |
| `handoffs/20261202-ring8-trajectories/round-1-report.md` | This report |

Raw output in `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ring8-trajectories-20261202/` comprises 31 NPZ files, `probe.json`, `measure.log`, `verify.log` and `task_plan.md`.

## Checks

Working directory: `/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late`. All commands below used the local synthetic environment.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
study=studies/ring8_trajectories_20261202
"$py" "$study/measure.py" probe
"$py" "$study/measure.py" measure
"$py" "$study/verify.py"
```

- `probe` exited 0. All six fields completed 128 steps on 1,024 sources. Projected wall time was 657.529 s against a 7,200 s limit.
- `measure` exited 0. Thirty checkpoints and the exact field produced 31 raw files and 31 table rows. All 63,488 endpoints matched the native sampler elementwise.
- `verify.py` exited 0. It verified all 30 checkpoint identities and reproduced all 93 CSV and JSON means exactly from the per-source metrics. An independent calculation from the saved positions, velocities and Jacobians gave a maximum mean difference of 3.459e-10 rad for turning, 1.110e-16 for straightness and zero for Jacobian RMS. The maximum absolute Jacobian entry differences versus central differences were 2.794e-9 for Shared at 15k and 1.520e-9 for the exact field.

## Questions

None.

## Notes

Elapsed time from probe start to verifier completion was 384.876 s. The full measurement occupied 243.118 s. The branch is based on `4aa1ee9b5dd6a8051172f983a9c1d30e9e7bc78e`. All seven worktree files are uncommitted for coordinator review. No deviations from the brief.
