# Odd late checkpoints of the sharing study

The [results table](results.csv) covers all 60 odd-step checkpoints. Each law contributes 15 rows, each model 12, and each step 20. Every row contains pooled SW2, four per-bank SW2s, pooled mode-mass L1 and the checkpoint SHA256. The [JSON record](results.json) preserves those numbers at full precision, together with the input and source hashes, raw receipt paths, reproduction scores and independent checks.

## Inputs and scoring

The scorer imports `evaluate_cell.evaluate` from the original sharing study and passes only `["original"]`. This restores each checkpoint with its recorded model builder and dataset configuration. It rechecks the original field bank, then runs the native field in float64 on four orbit-expanded source banks (stream 2026112200, 4,096 points × eight rotations per bank). Heun128 uses batches of 1,024. All 256 projection directions are identical to those used for the even steps. Ring8 reads the archived target bytes. W25, W50 and G30 each read their own law-aware target banks. The pooled SW2 sorts all 131,072 generated points together. The mass L1 is the sum of absolute differences between generated nearest-mode frequencies and the law's eight prescribed weights.

Before each phase, the scorer checks the SHA256 of the original input manifest, published CSV and pinned source files. It checks all 63 checkpoint paths and digests against the published training records and CSV, then checks each file's embedded step, config hash, dataset-manifest hash and dataset/model/seed identity. The historical evaluator also rehashes its input banks. The raw input tree is `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-trajectory-20261130/`. All new sample arrays, progress logs and raw receipts go under its separate sibling `sharing-late-20261201/{gate,odd}/<law>/<model>/<step>/`. Each job creates a fresh directory and writes sample files exclusively. The three even-step controls are kept separate from the published odd-step table.

## Commands

From the task worktree on the Mac mini, base commit `322da2a8012b4e7df3beda96c062d09deeee36c9`:

```sh
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
S=studies/muon_pd_20261102/sharing_late_20261201
RAW=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-late-20261201
mkdir "$RAW" && (
  set -e
  set -C
  /usr/bin/caffeinate -i /usr/bin/nice -n 8 "$P" -Bu "$S/score.py" gate > "$RAW/gate.log" 2>&1
  /usr/bin/caffeinate -i /usr/bin/nice -n 8 "$P" -Bu "$S/score.py" odd > "$RAW/odd.log" 2>&1
)
```

Each phase uses at most three CPU workers, one Torch intra-op and one inter-op thread per worker. The odd phase starts only after checking the written even-step gate against the archived scores. The launch host was `Zzzs-Mac-mini.local`, Apple M1, eight cores, 16 GiB, Darwin 27.2.0 arm64. Initial 1-, 5- and 15-minute load averages were 5.06, 2.53 and 1.90. At gate launch they were 2.37, 2.69 and 2.07.

## Reproduction gate

All three original-mode pooled scores matched the published CSV exactly. Gate wall time was 390.652 s, from 11:09:45 to 11:16:16 on 1 December 2026 (UTC+08). The raw `gate/pass.json` was written before the odd phase started.

| Law | Model | Update | Rescored pooled SW2 | Published pooled SW2 | Absolute difference |
|---|---|---:|---:|---:|---:|
| Ring8 | state_midpoint4 | 20,000 | 0.072 | 0.072 | 0 |
| W50 | free_isru | 16,000 | 0.197 | 0.197 | 0 |
| G30 | swiglu64 | 18,000 | 0.113 | 0.113 | 0 |

## Timing and final checks

Odd-step sampling ran from 11:16:17 to 13:26:20 (UTC+08), 7,802.385 s. The gate workers were PIDs 72669, 72671 and 72672. The odd-step workers were 73506, 73507 and 73508. Every worker recorded one intra-op and one inter-op thread. Python 3.12.4, PyTorch 2.10.0 and NumPy 2.2.6 were used for both phases. The raw directory occupies 128 MiB including the gate samples.

After sampling, the following commands both exited 0:

```sh
/usr/bin/nice -n 8 "$P" -B "$S/check.py" --write
/usr/bin/time -p /usr/bin/nice -n 8 "$P" -B "$S/check.py"
```

The second command took 11.70 s. It rebuilt the expected CSV from the receipts and compared the bytes with the published table, compared the JSON records, verified all 240 odd-step sample file hashes, and checked the pooled mode-mass L1 against the four banks' nearest-mode counts. The 60 odd-step checkpoints have 60 distinct SHA256 digests. The inputs manifest SHA256 is `7d0dbf53adcc6210434519f961700c56024cb83037751c3d4f5f630e9e2a5256`; the published CSV SHA256 is `50f967eeeb7d2f6597b72d499adafa53fa51cea52a3596b1edc8bd4a3be10c8b`.

For five cases covering all laws, models and steps, the checker reopened the four saved sample arrays and the corresponding target banks. NumPy projected the concatenated points onto each of the 256 directions, sorted each coordinate and averaged the squared differences. The largest absolute difference from the recorded pooled SW2 was `1.39e-17`, below `1e-12`.

| Law | Model | Update | NumPy pooled SW2 | Absolute difference |
|---|---|---:|---:|---:|
| Ring8 | state_midpoint4 | 15,000 | 0.133 | 0 |
| Ring8 | swiglu64 | 19,000 | 0.173 | 0 |
| W25 | stage_operator_midpoint4 | 17,000 | 0.083 | 1.39e-17 |
| W50 | contrast_operator_midpoint4 | 19,000 | 0.155 | 0 |
| G30 | free_isru | 15,000 | 0.088 | 1.39e-17 |

All scheduled evaluations completed on the first attempt. Protocol deviations: none. The registered decision is reserved for the PI.
