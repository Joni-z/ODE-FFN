STATUS: DONE

## Changes

Added nine files in the assigned worktree at base `3ac2128476b95624290f26511405bf7eeb4944ab`.

| Location | New files |
|---|---|
| `studies/ode_properties_20261202/geometry4x/` | `measure.py`, `evidence.py`, `job.sh`, `export.py`, `verify.py` |
| `docs/report4/ode-properties/` | [geometry-k14x.csv](../../docs/report4/ode-properties/geometry-k14x.csv), [geometry-k14x.json](../../docs/report4/ode-properties/geometry-k14x.json), [geometry-k14x-execution.md](../../docs/report4/ode-properties/geometry-k14x-execution.md) |
| `handoffs/20261203-k14x-geometry/` | `round-1-report.md` |

Inputs were the [original E3 records](../../docs/report4/ode-properties/geometry.json), their hashed K1 token and norm rows, the fixed Part B bank, and the [five K1-4x checkpoint receipts](../../docs/celeba128-k1-4x-20261203/results.json). The numbered checkpoints are in `/scratch/zz5070/ODE_FFN/runs/celeba/20261203-isrud-4x-w1200-k1-s0/`. The new raw rows, full singular spectra, probe, replay and Slurm output are in `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/geometry4x/`. The execution note tabulates both arms at all five epochs.

## Checks

Run from the new raw directory on Torch. Each command exited 0.

```sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced sbatch --parsable --job-name=e3b-k14x --output="$PWD/%x-%j.out" src/studies/ode_properties_20261202/geometry4x/job.sh
python3 -B src/studies/ode_properties_20261202/geometry4x/export.py
python3 -B src/studies/ode_properties_20261202/geometry4x/verify.py --curated curated
sacct -XnP -j 25510606 -o JobIDRaw,Account,State,ExitCode,ElapsedRaw,AllocTRES
sha256sum curated/geometry-k14x.{csv,json}
```

```text
25510606
Exported 125 paired rows; 25510606: 181 GPU seconds
PASS K1 replay: 6144 token keys, 3 folded flows, 228 folded tokens, 0 sign mismatches, max logdet error 0, max norm error 4e-15
PASS 125 paired CSV rows, 61440 historical and measured token signs, 240 flow norms, 10 epoch summaries and both budget checks
25510606|torch_pr_637_tandon_advanced|COMPLETED|0:0|181|billing=6,cpu=6,gres/gpu=1,mem=48G,node=1
```

- **Reproduction and budget.** The H100 probe projected 0.098 GPU-hours. The K1 replay then reproduced all positions and signs with maximum absolute log-determinant error zero. Its full-cell timing revised the projection to 0.090 GPU-hours. Both checks completed before the first K1-4x measurement.
- **Raw rows.** The verifier counted the negative step signs, recovered each K1-4x norm from its 1,200 singular values and recomputed the median and maximum over the 24 flows. It also compared the K1 rows to the published E3 table. At epoch 100, K1-4x had 2,094 folded tokens in 22 flows, median norm 6.304 and maximum norm 9.899. K1 had 228 in 3 flows, median 2.737 and maximum 3.422.
- **Failure checks.** The replay comparison rejected a duplicate token, a flipped sign and a log-determinant perturbation of 2e−8. Independently changing a published flow norm or epoch fold count and rehashing a temporary CSV caused the verifier to reject the affected row in each case.
- **Local checks.** From the worktree, `bash -n studies/ode_properties_20261202/geometry4x/job.sh` and `shasum -a 256 docs/report4/ode-properties/geometry-k14x.{csv,json}` exited 0. The local files matched the Torch hashes, below. The four Python files parsed, and all five E3b source and three input-document digests matched the manifest.

```text
07b77cd8c8f66085d9e9d0781297af284ef32d145889f392f0e6c9813101a5bb  geometry-k14x.csv
c9c1d2599ef68307f7ed9d4f5049f8218044f0a2a6caa14b982c1b11d1d85650  geometry-k14x.json
```

## Questions

None.

## Notes

One NVIDIA H100 80GB HBM3, job `25510606`, used 181 allocated seconds (0.050 GPU-hours) of the authorized 1 GPU-hour. While pending, Slurm declined a request to shorten this job's time limit. It completed under its original limit using the requested account. Protocol deviations: none. The registered reading is reserved for the coordinator. The changes are uncommitted.
