# CelebA128 width controls

These arms spend K1's parameter budget on a wider hidden state. Each flow computes `y + P(y * rsqrt(1 + 1.2*y²))`. The two flows sit between the same input projection, SiLU and output projection as dense K1. [Registered plan, Addendum 1](../../refine-logs/EXPERIMENT_PLAN.md#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3)

| Arm | FFN | Operator | Internal width | FFN parameters per block | Model parameters | Run directory under `/scratch/zz5070/ODE_FFN/runs/celeba/` |
|---|---|---|---:|---:|---:|---|
| W1 | `shared_flow` | One dense matrix used in both flows | 1536 | 4,718,592 | 130,347,264 | `20261201-shared-w1536-s0/` |
| W2 | `lowrank_flow` | Two independent rank-192 operators. Each applies V then U to the full-width response | 2048 | 4,718,592 | 130,347,264 | `20261201-lowrank-w2048-r192-s0/` |
| W3 | `diag_flow` | One diagonal vector per flow | 3071 | 4,723,198 | 130,402,536 | `20261201-diag-w3071-s0/` |

## Source and CPU checks

The source comparison uses commit `c21d127ae6be6c2a2791c7159f7335dea2c149e9`. The test exports its Python files to a temporary directory and checks six JiT-B/16 configurations against them. It compares the initial state, the fixed-batch training loss and all gradients. A second pass opens the zero-initialized head and modulation layers to measure gradients through every FFN. The full-width dense K1 comparisons use float64. [CPU fingerprints and errors](cpu.json)

Run from the checkout root with the JiT dependencies. The Mac mini run uses at most two CPU threads.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TORCH_COMPILE_DISABLE=1 python -B tests/check_celeba_width.py --device cpu --output docs/celeba128-width-20261130/cpu.json
```

## Torch launch after review

Use the reviewed commit on the Torch login node. Substitute its full SHA for `REVIEWED_COMMIT`. The gate checks the committed source files against the CPU, CUDA and E0 receipts and checks the projected cost of every arm.

```bash
base=/scratch/zz5070/ODE_FFN
ops="$base/operations/celeba-width-20261130"
git -C "$base/ODE-FFN" fetch origin main
revision=$(git -C "$base/ODE-FFN" rev-parse 'REVIEWED_COMMIT^{commit}')
git -C "$base/ODE-FFN" worktree add --detach "$ops/committed-$revision" "$revision"
cd "$ops/committed-$revision"
source scripts/activate_torch.sh
python -B scripts/submit_celeba_ablation.py --study width --dry-run
```

After reviewing the 24 training and 24 FID allocations, Claude launches from that checkout with

```bash
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced python -B scripts/submit_celeba_ablation.py --study width --submit
```

The wrapper names the `torch_pr_637_tandon_priority` account. On 30 November the user moved this study to `torch_pr_637_tandon_advanced`, which has a higher fair-share priority and can also use `h200_tandon`. `sbatch` lets the `SBATCH_ACCOUNT` environment variable override the wrapper's directive, so no checked source file changes and the readiness receipts stay valid.

Each arm starts at seed 0 with batch 256, AdamW at 0.00005, five warmup epochs and the original constant schedule. The first stage saves `operators-0000.pt` before the first update. It contains 12 shared matrices for W1, 48 factors for W2 or 24 vectors for W3. Each 20-epoch stage restores the full training state and writes an immutable `checkpoint-NNNN.pth`. Its successor and its FID job can then start independently. Each FID uses EMA 0.9999, fixed-seed single-branch Heun50 and 50,000 images. Find the score and checkpoint hash under each run's `fid/epoch-NNNN/fid.json`. Job IDs and progress are in `$ops/training/launch.json` and `$ops/training/monitor.json`.

### Launch record

Claude submitted the three runs on 30 November 2026 at 11:25 UTC, after review ([REVIEW.md](../../handoffs/20261130-celeba-width-m0/REVIEW.md)).

- Source commit `b038c8a49cd5dd7fccc78cce223a9bf183181991`, checked out at `$ops/committed-b038c8a49cd5dd7fccc78cce223a9bf183181991`. The launcher's gate passed there before submission.
- Account `torch_pr_637_tandon_advanced`, set through `SBATCH_ACCOUNT`.
- 48 jobs, IDs 25184464 to 25184673: 24 training stages and 24 FID50k evaluations. The requested time limits total 46.1 GPU-h, which is the projection plus 50%.
- W1's first stage started two minutes after submission on `h200_tandon`.
- The submitter's output is in `$ops/submit-20261130.log`.

Collect M0 receipts from the Mac mini with SSH access to Torch.

```bash
python -B scripts/collect_celeba_ablation.py --study width preflight
python -B scripts/collect_celeba_ablation.py --study width e0
```

The R1/R4 evidence remains bound to its original source at `9bb73f5`. The width study has its own Slurm log, cache, receipts and launch ledger.

## Regression checks

All seven pre-existing CPU check scripts passed. For the two scripts that require an output file, create a temporary directory. Set `JIT_AUTHOR` to the author checkout pinned by `UPSTREAM.json`.

```bash
out=$(mktemp -d)
export TORCH_COMPILE_DISABLE=1
python -B tests/check_celeba_ablation.py --device cpu
python -B tests/check_celeba_ablation_schedule.py
python -B tests/check_wide_ffn.py --device cpu --output "$out/wide.json"
python -B tests/check_periodic_eval.py --output "$out/periodic.json"
python -B tests/check_upstream.py --upstream "$JIT_AUTHOR"
python -B tests/check_midpoint_transfer.py
python -B tests/check_unconditional_sampler.py
```

For W1 and W3 the dense K1 outputs agreed exactly in float64. W2's largest absolute difference was 3.55e-15. All three preserved the native backbone and post-construction RNG state. The training writer stored one W1 operator per block in the model and each EMA. Reloading each of the three states preserved the shared tensor.

## M0 allocations

The source copy under `/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130/src/` matched all 23 local source hashes before submission. Slurm accepted the following jobs on 30 November at 01:44 UTC. Each timing job uses batch 256 and eight optimizer steps. Each E0 job reads only the historical epoch-160 checkpoint and writes its receipt under the width study's operations directory.

| Measurement | Slurm job |
|---|---:|
| W1 CUDA preflight | 25130923 |
| W2 CUDA preflight | 25130924 |
| W3 CUDA preflight | 25130925 |
| Native SwiGLU E0 | 25130926 |
| Dense K1 E0 | 25130927 |

### CUDA preflight

All three measurements used one NVIDIA A100-SXM4-80GB and batch 256. The projections include 160 training epochs and eight FID50k evaluations. [CUDA receipts](readiness.json) · [Timing model and allocation limits](timing.json)

| Arm | Seconds/update | Peak training GiB | Heun50 seconds/batch | Projected GPU-hours |
|---|---:|---:|---:|---:|
| `shared_flow` | 0.127 | 13.768 | 4.357 | 10.171 |
| `lowrank_flow` | 0.124 | 15.199 | 4.219 | 10.105 |
| `diag_flow` | 0.119 | 13.130 | 4.585 | 10.291 |

The M0 jobs above were submitted from the Torch source copy, with `ODE_FFN_CODE="$PWD"`. The recorded commands are

```bash
for arm in shared_flow lowrank_flow diag_flow; do
    sbatch --parsable --time=30 --constraint=a100 --job-name="m0w-$arm" slurm/celeba_width.slurm preflight "$arm"
done
sbatch --parsable --time=45 --constraint=h100 --job-name=m0w-e0-native slurm/celeba_width.slurm e0 swiglu 160
sbatch --parsable --time=50 --constraint=l40s --job-name=m0w-e0-k1 slurm/celeba_width.slurm e0 isru_d 160
```

The timing jobs used A100s for comparison with the previous M0. The two E0 requests used the GPU types in the R1/R4 replay. Slurm rejected an in-place request to widen the partition list for pending jobs. Their IDs and constraints stayed in place.

### E0 replay

Both historical epoch-160 checkpoints were rescored with the width study's source. Both pass the 0.3 gate. [E0 receipts](E0.json)

| Checkpoint | Reference | Replay | Difference | GPU | Job |
|---|---:|---:|---:|---|---:|
| Native SwiGLU | 24.304 | 24.304 | −4.915e−07 | H100 | 25130926 |
| Dense K1 | 27.789 | 27.833 | +0.044 | H200 | 25182116 |

The K1 replay took three attempts, because the cluster was saturated on 30 November:

| Job | Account | GPU request | Fate |
|---:|---|---|---|
| 25130927 | `tandon_priority` | L40S only | Pending for 9.5 hours, then cancelled while pending |
| 25146896 | `tandon_priority` | Any of the wrapper's GPU types | Pending for 6.5 hours, then cancelled while pending |
| 25182116 | `tandon_advanced` | Any of the wrapper's GPU types | Started 104 seconds after submission on `h200_tandon`, completed in 10 min 33 s |

- Slurm refused to change the account of a pending job, so the third attempt is a new submission of the second attempt's script with `--account` changed. The two scripts are identical.
- The second and third attempts write to `attempts/<job>/e0/isru_d/fid.json` under the width operations directory. The receipt of job 25182116 was copied unchanged to `e0/isru_d/fid.json` (SHA256 `65bc6424…663cd` for both files), where `collect_celeba_ablation.py --study width e0` reads it.
- **Card-to-card variation.** The same K1 checkpoint scored 27.784 on an L40S in the R1/R4 replay and 27.833 on this H200, a spread of 0.049. Native SwiGLU differs by 1.0e−04 between two H100 runs. W1–W3 FID jobs run on mixed card types, so a difference of about 0.05 FID between cards is expected. The decision margin is 1.0.

## Status and results

From a checkout with the launch commit in its Git history and SSH access to Torch, run

```bash
python -B scripts/collect_celeba_ablation.py --study width status
python -B scripts/collect_celeba_ablation.py --study width results
```

`status` prints each arm's completed epochs, Slurm states and available FIDs without writing files. Exit code 3 identifies a failed allocation. After all 48 allocations complete successfully, `results` checks the receipts against the launch commit, records the initial operator files and writes `results.csv` and `results.json` in this directory. The CSV includes the four historical controls. The JSON records each arm's differences from K1 and native SwiGLU at matched epochs.
