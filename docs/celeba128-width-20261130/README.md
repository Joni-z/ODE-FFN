# CelebA128 width controls

These arms spend K1's parameter budget on a wider hidden state. Each flow computes `y + P(y * rsqrt(1 + 1.2*y²))`. The two flows sit between the same input projection, SiLU and output projection as dense K1. [Registered plan, Addendum 1](../../refine-logs/EXPERIMENT_PLAN.md#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3)

| Arm | FFN | Operator | Internal width | FFN parameters per block | Model parameters | Run directory under `/scratch/zz5070/ODE_FFN/runs/celeba/` |
|---|---|---|---:|---:|---:|---|
| W1 | `shared_flow` | One dense matrix used in both flows | 1536 | 4,718,592 | 130,347,264 | `20261201-shared-w1536-s0/` |
| W2 | `lowrank_flow` | Two independent rank-192 operators. Each applies V then U to the full-width response | 2048 | 4,718,592 | 130,347,264 | `20261201-lowrank-w2048-r192-s0/` |
| W3 | `diag_flow` | One diagonal vector per flow | 3071 | 4,723,198 | 130,402,536 | `20261201-diag-w3071-s0/` |

## Results at epoch 160

All three arms finished eight training stages and eight FID50k evaluations. All 48 Slurm jobs completed with exit code 0 under `torch_pr_637_tandon_advanced`. The collector checks each receipt before using it:
- the evaluation source hashes match launch commit `b038c8a`, read from Git;
- the job IDs match the launch ledger;
- every run used seed 0, EMA 0.9999, 50,000 images, batch 256 and single-branch Heun50;
- every run logged epochs 1–160, and its parameter count equals the registered one;
- each run directory holds its initial operators, `operators-0000.pt`, with the SHA256 recorded.

Claude also compared the six FIDs at epochs 120 and 160 with the raw receipts on Torch: identical. The native and K1 columns are the earlier [matched 160-epoch runs](../celeba128-wide-20261114/continuation-160/matched-results.md); R1 and R4 are from the [shell and width controls](../celeba128-ablation-20261130/README.md#results-at-epoch-160). [Full-precision scores, checkpoint hashes, job records and decision](results.json) · [table for epochs 20–160](results.csv)

FID50k, with the internal width in parentheses:

| Epoch | Native SwiGLU (2048) | K1 (1200) | R1 (1200) | R4, SwiGLU (1200) | W1, shared (1536) | W2, low rank (2048) | W3, diagonal (3071) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 (screen only) | 35.918 | 37.925 | 37.119 | 39.840 | 39.733 | 37.107 | 36.538 |
| 120 | 29.476 | 32.502 | 31.806 | 32.911 | 35.000 | 31.759 | 30.430 |
| 140 | 25.986 | 29.629 | 29.029 | 29.869 | 31.771 | 28.481 | 27.193 |
| 160 | 24.304 | 27.789 | 27.038 | 28.001 | 28.800 | 26.253 | 25.323 |

The two registered contrasts, I = X − K1 and G = X − native, judged with the [plan's rule](../../refine-logs/EXPERIMENT_PLAN.md#decision-rule-fixed-before-any-new-result) (margin 1.0 FID on epochs 120, 140 and 160 together):

| Epoch | W1 − K1 | W2 − K1 | W3 − K1 | W1 − native | W2 − native | W3 − native |
|---|---:|---:|---:|---:|---:|---:|
| 100 (screen only) | +1.808 | −0.818 | −1.387 | +3.815 | +1.189 | +0.620 |
| 120 | +2.498 | −0.743 | −2.073 | +5.524 | +2.283 | +0.954 |
| 140 | +2.142 | −1.148 | −2.436 | +5.786 | +2.496 | +1.207 |
| 160 | +1.012 | −1.536 | −2.465 | +4.497 | +1.949 | +1.020 |
| **Verdict** | difference, worse | difference, better | difference, better | difference | difference | difference |

Reading, under the plan's combined rules:

- **W2 and W3: width helps the ODE shell, and a gap to SwiGLU remains.** For both, I is a negative difference and G a positive difference. This is the plan's case "width helps the ODE shell, and something else remains (the gate, or the product of two projections)". At epoch 160, W3 removes 2.465 of K1's 3.485 gap to native (71%) and W2 removes 1.536 (44%).
- **H_W's prediction is not met.** The plan predicted that at width 2048 or more the ODE FFN would reach native SwiGLU within the margin. W2 at width 2048 stays 1.949 above it, and W3 at width 3071 stays 1.020 above it. G is not negligible for any arm.
- **W1: the shared operator does worse than K1 despite the wider state.** I is a positive difference (+2.498, +2.142, +1.012), a case the plan's readings do not cover. At this budget, one operator at width 1536 is worse than two at width 1200, although W1 also uses 1.5 times K1's FFN arithmetic. The deficit shrinks over training.
- **Order across widths** (description, not a test). At epoch 160: K1 at 1200 is 27.789, W1 at 1536 is 28.800, W2 at 2048 is 26.253 and W3 at 3071 is 25.323. For the three arms with a separate operator per flow, FID falls as the width grows. W1 breaks that order.

**Two verdicts sit at the margin.** W1 − K1 at epoch 160 is 0.012 above it, and W3 − native is 0.020 above it. In E0 the same checkpoint scored 0.044 apart on two card types, so on another card either verdict could become inconclusive. Neither could become negligible: both contrasts exceed the margin by more than 0.2 at epoch 140. The readings above do not depend on these two values.

**Descriptive only (not pre-registered).** At width 1200 the ODE shell and SwiGLU were level (K1 − R4 = −0.213 at epoch 160). Widening from 1200 to 2048 lowered SwiGLU's FID by 3.698 (R4 → native) but the ODE shell's by only 1.536 (K1 → W2). W2 also restricts its operator to rank 192, so this does not separate a weaker width response of the shell from the cost of the restriction.

Limitations:
- One training seed. Epochs are matched; no run is converged.
- **Mixed GPU types.** Stages and FIDs ran on whichever A100, H100, H200 or L40S was free. Each receipt names its card. The evaluator differs by about 0.05 FID between card types (E0).
- **Restriction and width change together in every arm.** Whether the ISRU response matters at the new widths is not tested; the plan names the response-removed twin, as R1 was for K1, as the next control.
- W1 is matched in parameters, not in arithmetic.
- The operators are saved at initialization and at the eight milestone checkpoints. They have not been extracted or analysed yet.

GPU time (Slurm accounting):
- W1: 5.632 GPU-h, 3.374 for training and 2.258 for FID.
- W2: 6.349 GPU-h, 3.987 and 2.362.
- W3: 6.461 GPU-h, 3.954 and 2.507.
- 18.442 GPU-h in total, against about 17 planned. Each arm is below the 15 GPU-h cap.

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
