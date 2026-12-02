STATUS: DONE

## Changes

Added 16 files in the assigned worktree. All changes are uncommitted.

| Directory | New files |
|---|---|
| `studies/ode_properties_20261202/geometry/` | `dispatch.py`, `export.py`, `fid.py`, `folds.py`, `gate.py`, `job.sh`, `measurements.py`, `order.py`, `probe.py`, `reproduce.py`, `runtime.py`, `verify.py` |
| `docs/report4/ode-properties/` | [geometry.csv](../../docs/report4/ode-properties/geometry.csv), [geometry.json](../../docs/report4/ode-properties/geometry.json), [geometry-execution.md](../../docs/report4/ode-properties/geometry-execution.md) |
| `handoffs/20261202-odeprop-geometry/` | `round-1-report.md` |

Inputs were the 36 checkpoint or epoch-zero snapshot identities, the Part B bank and the historical determinant and FID records in [ODE insight](../../docs/report4/ode-insight/results.json). Raw receipts live on Torch under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry/`. The execution note gives the registered reading inputs.

## Checks

From the raw directory on Torch, the following commands exited 0. The probe submitted as job 25415378. The dispatcher retained each subsequent sbatch command beside its job ID in a `*.job.json` receipt.

```sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced sbatch --parsable --job-name=geo-probe --time=6 --output="$PWD/%x-%j.out" src/studies/ode_properties_20261202/geometry/job.sh probe
python3 src/studies/ode_properties_20261202/geometry/dispatch.py budget
python3 src/studies/ode_properties_20261202/geometry/dispatch.py replay
python3 src/studies/ode_properties_20261202/geometry/dispatch.py main
python3 -B src/studies/ode_properties_20261202/geometry/export.py
/scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B src/studies/ode_properties_20261202/geometry/verify.py --curated curated --raw .
```

```text
Exported 3072 rows and 27 GPU receipts; 1.634 GPU-hours
PASS 3072 rows, 245760 token determinants, 1021 medians, 288 flow orders, 3 norm slopes, 4 FID pairs
```

- **Reproduction.** All four replays matched 6,144/6,144 full-map signs and log determinants. The maximum absolute difference was zero at both epochs for both models. These jobs finished before any new measurement cell.
- **E3.** Each of the 864 flow/epoch rows covered the 256 prescribed token positions. The W2 low-rank check reproduced all 256 dense signs and its maximum log difference was 2.398e−14. None of the 648 Euler rows had h‖P‖ below one, leaving zero qualifying rows for the corollary check.
- **E4.** All four FID interventions matched their original H100 receipt on checkpoint, CUDA RNG digest, batch size, sample count, precision, sampler and reference. Every M4 flow median with its diagonal removed was within 1.0 of zero.
- **E5.** The verifier pooled five time points per flow, recomputed errors against RK4-128, refit each order with its registered error floor and independently solved each log-error regression.
- **Transfer.** Remote `sha256sum curated/geometry.{csv,json}` and local `shasum -a 256 docs/report4/ode-properties/geometry.{csv,json}` agreed. CSV SHA256 is `cb65f2b3f83132b4293eeb03015bc66661629ceebd0e6d65efdc9f0bd8698213`. JSON SHA256 is `54ef6f07ce0fed6f40c782d778671f3e48b8d576ec9104d491954c0d2f616e8a`.

| Allocation | Slurm job IDs |
|---|---|
| H100 probe | 25415378 |
| Historical replays | 25415731, 25415732, 25415733, 25415735 |
| E3 remaining epochs | 25418743, 25418745, 25418746, 25418747, 25418748, 25418749, 25418750, 25418751, 25418752, 25418753, 25418755, 25418756 |
| E4 fixed inputs | 25418757, 25418762 |
| E4 FID10k | 25418760, 25418761, 25418765, 25418766 |
| E5 solver order | 25418758, 25418759, 25418763, 25418764 |

## Questions

None.

## Notes

Measured compute was 5,881 H100 seconds (1.634 GPU-hours), against 2.105 projected and 8 authorized. All 27 jobs finished with Slurm state COMPLETED and exit 0:0 on `torch_pr_637_tandon_advanced`.

Protocol deviations: none. E3 includes the coordinator's premeasurement clarification at `97c0819` on single-step signs. E4 reused the two archived H100 original scores from the same noise stream. The first CPU verifier invocation exited 1 because its indexing syntax required Python 3.11. After the compatible syntax change, the Python 3.10.22 verification passed against the original measurement files. Reading and review remain with the coordinator.
