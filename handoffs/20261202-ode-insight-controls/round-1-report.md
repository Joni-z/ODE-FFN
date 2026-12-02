STATUS: DONE

# Amendment 3 controls

## Changes

- `studies/ode_insight_20261202/control_maps.py` implements paired position selection, discrete Jacobians and finite differences.
- `studies/ode_insight_20261202/controls_measure.py` checks the native models and measures the three controls.
- `studies/ode_insight_20261202/controls_job.sh` and `controls_queue.py` run the H100 probe and cap the seven measured allocations.
- `studies/ode_insight_20261202/controls_export.py` exports full-precision rows and records their provenance.
- `studies/ode_insight_20261202/verify_export.py` adds portable and raw checks for Amendment 3 and binds the earlier protocol prefixes.
- `docs/report4/ode-insight/controls.csv` contains 38,879 full-precision rows. Controls 1, 2 and 3 have 1,740, 125 and 37,014 rows, respectively.
- `docs/report4/ode-insight/results.json` adds source and table hashes, checkpoint and forward receipts, the budget, all eight Slurm records and the 23 model-level reading inputs.
- `docs/report4/ode-insight/execution.md` documents the measurements and replay commands.
- `handoffs/20261202-ode-insight-controls/round-1-report.md` records this handoff.

## Checks

- `pwd && git status --short --branch && ssh torch hostname` exited 0. The assigned branch began clean at `29d7fb3`; Torch returned `torch-login-a-0.hpc-infra.svc.cluster.local`.
- `OMP_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1 PYTHONPATH=.:studies/ode_insight_20261202 /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python -B -c 'from control_maps import finite_difference_check; print(finite_difference_check())'` exited 0. The maximum absolute Jacobian entry error across three maps was 4.026e-11.
- H100 probe `25411096` passed all seven native-forward identities, all four sets of 24 seed-zero operators, K1/M4 common-P equality and the three finite-difference tests. Its budget projection, including the probe, was 0.457 GPU-hours.

- On Torch, from `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls`, both commands below exited 0. The exporter produced 38,879 rows. The verifier independently recomputed all 23 model medians, all per-flow activity and volume medians, the 36,864 signed log-determinant records' summaries and the paired sample positions.

  ~~~sh
  /scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B src/studies/ode_insight_20261202/controls_export.py
  /scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B src/studies/ode_insight_20261202/verify_export.py --controls-tables curated --controls-raw .
  ~~~

- In the assigned worktree, `python3 -B studies/ode_insight_20261202/verify_export.py` exited 0 for the full historical export and Amendment 3. The local and Torch SHA256 values matched for both delivered files. `controls.csv` has digest `553792291bf7e7644e82ed7a9929188a4884a77acf500f9547bffcecb2a76663`.
- `sacct -X -nP -j 25411096,25411325,25411326,25411327,25411328,25411329,25411330,25411331 -o JobID,State,ExitCode,ElapsedRaw,AllocTRES` reported eight completed single-GPU allocations with zero exit codes. Total time was 1,340 seconds (0.372 GPU-hours).
- `git diff --check` and `bash -n studies/ode_insight_20261202/controls_job.sh` exited 0.

## Questions

None outstanding.

## Notes

The inputs are the existing Part B bank, seed-zero operator snapshots and epoch-160 EMA checkpoints recorded in the parent manifest. The raw output root is `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls/`. The coordinator clarified the Control 1 inputs and Control 3 sign, token sampling and aggregation before the probe at `ff453bd`. The run followed that registration without deviation. Reading the thresholds and accepting the uncommitted work belong to the coordinator.
