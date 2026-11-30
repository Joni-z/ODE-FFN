# Sharing and equivariance · execution record

All 20 seed-0 runs reached 20,000 updates on the Mac mini. The [results table](results.csv) has 400 rows and 99 columns. Each row corresponds to one law, model and checkpoint. Every row has field measurements and five time bins. The 200 even-thousand rows also have original and projected Heun128 generation scores. No scheduled measurement is missing.

The [machine-readable record](results.json) contains the unrounded measurements, four individual banks per score, configuration, source and data hashes, checkpoint and sample hashes, and the independent checks under `acceptance_audit`. The three figures show [field asymmetry through training](figures/asymmetry.png), [original and projected Ring8 SW2](figures/ring8-sw2.png), and [the endpoint difference from Shared for each comparator and law](figures/endpoint-advantage.png).

## What ran

Host `Zzzs-Mac-mini.local`, Darwin arm64, eight physical cores, 16 GiB. Initial load averages were 3.55, 2.34 and 2.06. All training and evaluation used CPU, at most three single-threaded workers. The five registered models ran on Ring8, W25, W50 and G30 with batch 512. Shared, Stage, Stage0 and FreeISRU used their archived AdamW settings and SwiGLU64 used its archived Muon setting. The [grid](../../../studies/muon_pd_20261102/sharing_trajectory_20261130/grid.json) and the per-model configuration in the JSON identify each cell.

| 30 November 2026, Asia/Shanghai | Event |
|---|---|
| 02:03:49 | Detached dispatcher started waiting for the profile. |
| 02:15:00 | First queued child started. The profile had supplied the Ring8 Stage0 training run and its 4k evaluation. |
| 17:48:34 | Last child exited. The journal pairs 418 starts with 418 successful exits, covering 19 training runs and 399 evaluations. |
| 17:50:38 | Automatic collection exited 0. Elapsed time from dispatcher start was 15 h 46 min 48 s, including its wait for the profile. |

The Stage0 training profile took 285.538 s. Its 4k evaluation took 909.537 s, including 406.577 s for original generation and scoring and 498.505 s for projection and scoring. The estimated full schedule was 26.293 h on three workers, below the 48 h threshold, so both fields were sampled every 2k. The separate frozen Stage0 reference took 779.736 s.

The PI interrupted round 3 while it was waiting for the detached queue. In round 4 we found the final collection receipt, the 400 evaluation receipts and no active dispatcher or evaluator. Verification read the saved outputs. The full training inventory is 400 scheduled checkpoints plus 20 initialization checkpoints and 20 extra 2.5k snapshots retained by the pinned trainer. No evaluation was scheduled at 0 or 2.5k.

## Inputs and numerical conventions

All four laws reuse the Ring8 split generator and random streams. The field bank has 4,096 base points and all eight rotations of each point. Each generation bank has 4,096 Gaussian sources and their rotations. The four source streams begin at 2026112200. The target for each law uses that law's own weights and centers. The exact oracle is evaluated separately at every field-bank point. Field squared errors are means over both coordinates, as in the historical Ring8 table.

In the initial diagnostic, rotating every target geometrically gave W50 exactly 4,096 targets per mode in each bank, while the law specifies a 3:1 mass ratio. Amendment 1 changed generation targets only. For rotation index j, replay the base uniform u and Gaussian noise n. Select the mode from the law's inverse CDF at (u + j/8) modulo one. Rotate the selected center back to the base frame, add 0.2 times n, **cast the sum to float32 in the base frame**, promote to float64, then rotate forward by jπ/4. Round 3 approved this order for all laws. In round 2 the direct float64 formula differed from the archive by up to 1.66834e-7, and the replica check exited 1 at the 1e-12 gate. The approved order reproduces every Ring8 target byte; Ring8 scores use the archived arrays themselves.

For each broken law, `frozen_reference.mixture_label_check` lists all eight weights, the expected counts and the observed counts for each of the four target banks. For example, W50 bank 0 has 6,186 and 2,006 targets in its heaviest and lightest components, against expectations of 6,144 and 2,048. The component labels and nearest-center assignments are also recorded separately in `inputs.laws`. One G30 target in bank 3 is closest to a neighboring center. Model-generated mode masses use nearest-center assignments.

The archived four-bank comparison covers Shared, Stage, FreeISRU and SwiGLU64. Amendment 1 supplies the fifth reference by scoring the frozen Stage0 checkpoint on the same four archived Ring8 banks. Full training-state comparison includes weights, optimizer and RNG state. The per-run configuration digest changes with output path and checkpoint cadence and is checked against each run's own config.

One initial evaluation process exited on import, before creating a result directory. Its traceback is in `profile-evaluation.log` under the raw study directory. After correcting import order, the explicit 4k profile completed. The queue then counted that receipt once. For each projected measurement, direct Heun128 integration of 16 complete source orbits was compared with rotating the integrated base endpoints. All 200 measurements qualified for the shortcut; the largest absolute difference was 2.323e-13 (threshold 1e-9).

## Acceptance checks

1. **Data and oracle.** Replaying Ring8 reproduced SHA256 for all four compressed splits (including the six probe arrays) and all 26 archived evaluation arrays. Maximum absolute difference for each of the four replica banks was zero. On all 32,768 field positions per law, the independent velocity formula differed from `GaussianMixture.velocity` by at most 8.438e-15, on G30. The largest Ring8 oracle C8 residual was 1.288e-14, below 1e-9.
2. **Decomposition.** Recomputed the absolute value of total minus preserved minus breaking, divided by total, for 400 whole banks and 2,000 time bins. The largest whole-bank residual was 3.474e-16 (W25, FreeISRU, 11k). The largest bin residual was 4.637e-16 (Ring8, SwiGLU64, 6k, time 0.4–0.6). Both pass 1e-10.
3. **Ring8 endpoints.** For each of the five models, every parameter tensor, the optimizer state and the RNG states at 20k matched the archived checkpoint bit for bit. The largest absolute parameter difference was zero for each model. Pooled original and projected SW2 are shown below. The largest unrounded difference from the reference was 1.110e-16. The trajectory scorer reduces the 256 directions in 32 equal-sized groups. Historical Ring8 sector L1 matched exactly wherever an archived value was available.
4. **Independent pooled SW2.** NumPy independently projected and sorted the saved samples on the 256 fixed directions. The audit covered both fields for all five Ring8 endpoints and the Shared 10k checkpoint on each of W25, W50 and G30. Across those 16 pools (131,072 samples each), the largest absolute discrepancy was 1.110e-16, on W50 projected, below 1e-12. Each unrounded pair is in `acceptance_audit.independent_numpy_pools`.

| Ring8 at 20k | Original SW2, replay / archive | Projected SW2, replay / archive | Max parameter difference |
|---|---:|---:|---:|
| Shared | 0.072 / 0.072 | 0.024 / 0.024 | 0 |
| Stage | 0.096 / 0.096 | 0.021 / 0.021 | 0 |
| Stage0 | 0.086 / 0.086 | 0.024 / 0.024 | 0 |
| FreeISRU | 0.094 / 0.094 | 0.019 / 0.019 | 0 |
| SwiGLU64 | 0.101 / 0.101 | 0.022 / 0.022 | 0 |

The verifier reconstructed all 99 CSV columns from the raw receipts, including each pooled and per-bank difference from Shared. It checked every embedded JSON receipt, rehashed all 1,600 saved generation-bank files and the 40 recorded source files, and reproduced all three PNGs byte-for-byte in a temporary directory. Odd-thousand rows have empty generation columns by design. Native-sector columns apply to Ring8 only.

## Commands and files

Working directory `/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance`. These variables apply to the commands below.

```sh
W=/Users/mr.z/Projects/ODEFFN/local-archive/workspace
P="$W/.venv-test/bin/python"
S=studies/muon_pd_20261102/sharing_trajectory_20261130
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

Historical commands for the frozen reference, inputs, profile and queue. The profile and queue commands created the original raw outputs.

```sh
"$P" -B "$S/check_targets.py" --workspace "$W"
/usr/bin/nice -n 12 "$P" -Bu "$S/stage0_reference.py" --workspace "$W"
/usr/bin/nice -n 12 "$P" -B "$S/collect_reference.py" --workspace "$W"
"$P" -B "$S/check_replicas.py" --workspace "$W"
"$P" -Bu "$S/prepare.py"
/usr/bin/nice -n 8 "$P" -Bu "$S/train_cell.py" Ring8 contrast_operator_midpoint4
/usr/bin/nice -n 8 "$P" -Bu "$S/evaluate_cell.py" Ring8 contrast_operator_midpoint4 4000 --projected-every 2000
/usr/bin/caffeinate -i /usr/bin/nice -n 8 "$P" -Bu "$S/dispatch_grid.py" --wait-profile-pid 61049
```

Round 4 verification commands, all exit 0. The first verifier invocation adds the acceptance record to the worktree JSON. The last rechecks it in read-only mode.

```sh
"$P" -B "$S/check_targets.py" --workspace "$W"
"$P" -B "$S/check_replicas.py" --workspace "$W"
/usr/bin/nice -n 8 "$P" -Bu "$S/verify_collection.py" --record
/usr/bin/nice -n 8 "$P" -Bu "$S/verify_collection.py"
```

The raw study directory is `$W/sharing-trajectory-20261130/`. It contains `inputs/manifest.json`, `training/<law>/<model>/`, `evaluation/<law>/<model>/<five-digit-step>/result.json`, and `stage0-reference/reference.json`. Under `queue/`, `launch.json` records the budget, `events.jsonl` records child PIDs and resource use, and `terminal.json` records completions and failures. Exact array and checkpoint paths are in the worktree [results JSON](results.json). Four of the historical endpoints come from [comparison.json](../../research-assessments/2026-11-16-ode-mechanism/sharing-symmetry/comparison.json).
