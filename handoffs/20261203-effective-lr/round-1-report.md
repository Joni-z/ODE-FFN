STATUS: DONE

## Changes

All revised E7 measurements are complete. The [execution record](../../docs/report4/ode-properties/stepsize-execution.md) gives κ and its geometry control at eight R1 milestones, u for all 55 available E7b cells and the four paired E7c arms at each of four R1 milestones. The [CSV](../../docs/report4/ode-properties/stepsize.csv) and [JSON](../../docs/report4/ode-properties/stepsize.json) retain full precision.

| Directory | New files |
|---|---|
| `studies/ode_properties_20261202/stepsize/` | `inputs.py`, `checkpoints.py`, `measure.py`, `paired.py`, `budget.py`, `job.sh`, `tables.py`, `verify.py`, `execution.py`, `task_plan.md`, `notes.md` |
| `docs/report4/ode-properties/` | `stepsize.csv`, `stepsize.json`, `stepsize-execution.md` |
| `handoffs/20261203-effective-lr/` | `round-1-report.md` |

The inputs are the original full checkpoints under `/scratch/zz5070/ODE_FFN/runs/celeba/` and the Part B bank under `operations/ode-insight-20261202/bank/`. Raw output is under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize/` on Torch. The 87 raw cell filenames and hashes are in the JSON. Updates were discarded in memory.

## Checks

All commands below exited 0. In the Torch commands, `raw=/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize` and the working directory is `$raw/src` with `scripts/activate_torch.sh` sourced. The job wrapper sets PYTHONPATH for the study and trainer.

| Command | Observed output |
|---|---|
| `git status --short --branch` at entry | Clean worker branch `codex/20261202-ode-insight-p1`, base `16f6a22b73a3e855932a06c6e38b90d719b13314` |
| `python -B studies/ode_properties_20261202/stepsize/measure.py probe` | N1i-2x at epoch 60 reproduced the real training loss of 0.03148069977760315 on the same batch. All 951 compared model, optimizer and EMA tensors and the final CUDA RNG state matched exactly. Group rates were 5e−5, 5e−5 and 1e−4. Input/output sign-step errors were 8.622e−10 and 1.058e−09. |
| `python -B studies/ode_properties_20261202/stepsize/paired.py paired-probe` | Gaussian control, 9.94 seconds. Fifty-step F and D1 restarts, 22.63 and 17.06 seconds. |
| `python -B studies/ode_properties_20261202/stepsize/budget.py plan 25486210 25486374` | Full projection 0.605 GPU-hours. Combined maximum including elapsed probes 0.960 GPU-hours. |
| `python -B studies/ode_properties_20261202/stepsize/budget.py submit` | Six nine-minute, single-H200 allocations for the remaining 80 cells. |
| `python -B studies/ode_properties_20261202/stepsize/verify.py .. ../curated` | PASS. 87 raw cells, 16,752 CSV rows, 1,536 trained gradients, 3,840 Gaussian draws, 158 block medians, seven E7b ratios, four paired epochs and 14,080 distinct images. |
| `sha256sum -c ../source.sha256` | All 21 source files matched on Torch. |
| `shasum -a 256 docs/report4/ode-properties/stepsize*` in the worktree | All three files matched the Torch copies. CSV SHA256 `4738cba8d7b68c087d99d6ce97f74d4cc4b0e05dd2c72b3875455b17bfcdb3ae`. JSON SHA256 `3a79c58d1319a0b9f080a098d04fc4d2d70904aa54187c4744b6bc727c56c8de`. Execution record SHA256 `b5d35b65215256e27b4905e4fd2aae9dab62a82e2b6d23db9bc34e728f77bca2`. |
| `bash -n studies/ode_properties_20261202/stepsize/job.sh` and `git diff --check` | Both passed. All eight study Python files parsed. |

Every one of the 59 distinct checkpoint paths has a SHA256. The 46 paths found in the selected repository archives and all 45 paths with original per-run FID receipts matched those independent records. The two sets overlap.

`sacct -X -nP -j 25486210,25486374,25490728,25490729,25490730,25490731,25490732,25490733 -o JobIDRaw,State,ExitCode,ElapsedRaw,NodeList,Account,AllocTRES` reported eight completed single-GPU jobs with exit 0:0 under `torch_pr_637_tandon_advanced`. Elapsed allocations were 110, 105, 223, 197, 185, 203, 198 and 186 seconds, respectively. Total compute was **1,407 H200-seconds (0.391 GPU-hours)**.

## Questions

None.

## Notes

- The coordinator amended the original brief before measurement in `4b647f7ed4bdaa691014d10071038a6e85f31020`. E7a includes the Gaussian baseline, E7b gives descriptive ratios, and E7c adds the paired restarts. All revised cells fit the budget. There were no further deviations.
- E7a median κ/κ₀ was 1.027. E7c u₈(F)/u₈(D1) was 2.662, 2.917, 3.102 and 3.155 at epochs 20, 60, 100 and 160. All four equivalent multipliers were bracketed, with median 3.018.
- At epoch 20, held-out loss increased in both F and D1. Their signed decreases were −8.397e−4 and −2.236e−4, giving a positive ratio of 3.756. At epochs 60, 100 and 160 the ratios were 0.055, 0.689 and 0.081, with positive decreases in both arms. The raw before/after losses are in the JSON.
- E7b contains every available full checkpoint at the requested epochs. Native epochs 20 and 60 and epoch 160 of T2, N1i and N1i-2x had no full numbered checkpoint. N1i-4x epoch 160 became available during the probe and is included.
