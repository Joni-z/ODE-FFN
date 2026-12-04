# CelebA128 K1 at four times the FFN learning rate

K1-4x uses dense, order-1 ISRU-D at width 1200. The optimizer applies a learning rate of 2e-4 after warmup to all 48 FFN matrices across the 12 blocks. The remaining trainable tensors use 5e-5. The seed is 0, batch size is 256, warmup lasts five epochs, and weight decay is zero. [Addendum 9](../../refine-logs/EXPERIMENT_PLAN.md#addendum-9-3-december-k1-at-the-larger-ffn-learning-rate-epoch-100-screen)

The default screen evaluates detached FID50k every 20 epochs through epoch 100. Continue only if K1-4x minus N1i-4x is at most −1.000. The pinned N1i-4x FID is 35.624. The launcher uses its full precision. Status also shows differences from K1 and R1 and sums the Slurm GPU-hours allocated. Dense operator snapshots are stored at `operators/epoch-NNNN.pth` from initialization onward. [Screen reference](n1i-4x-reference.json) · [Historical K1 through 100](../celeba128-wide-20261114/FID-curve.csv) · [Historical K1 through 160](../celeba128-wide-20261114/continuation-160/matched-FID.csv) · [R1](../celeba128-ablation-20261130/results.csv)

## M0 measurements

All 183 initial state tensors and the construction RNG matched K1. The model has 130,402,560 parameters. Two fixed-gradient CPU updates matched four times each parent FFN update to a maximum absolute error of 2.220e−16 and reproduced each remaining update bitwise. All 21 previous arm/order configurations matched their pinned source. [CPU proof](cpu.json)

The H200 preflight (job 25486229) completed eight finite batch-256 updates in 150 allocated seconds. The registered empirical estimate is **4.132 GPU-hours** through epoch 100, including five FID50k evaluations. It scales N1’s completed training and FID allocations separately using the corresponding H200 speed probes. [CUDA measurements](readiness.json) · [Timing and calibration](timing.json)

Historical epoch-160 E0 FID50k was **24.305** for native SwiGLU (job 25486230) and **27.835** for dense K1 (job 25486231). Both were within 0.300 of the registered values. The three M0 allocations used **0.334 GPU-hours**. All 23 CPU check scripts passed before and after simulated registration. [E0 receipts](E0.json) · [Worker report](../../handoffs/20261203-k1-4x-m0/round-1-report.md)

## Reproduce M0

Run locally with the JiT Python environment. The handoff records the complete CPU suites and their exit codes.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
python -B tests/check_celeba_k14x.py --output docs/celeba128-k1-4x-20261203/cpu.json
python -B tests/check_celeba_k14x_results.py
~~~

Stage the CPU receipt's source inventory in the study operations directory on Torch. Verify its SHA-256 manifest before submitting the three M0 jobs.

~~~sh
ops=/scratch/zz5070/ODE_FFN/operations/celeba-k1-4x-20261203
mkdir -p "$ops/preflight"
cd "$ops/src"
sha256sum -c --quiet ../staged.sha256
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
sbatch --parsable --constraint=h200 --time=30 --job-name=m0k1-isru_d_4x slurm/celeba_k14x.slurm preflight isru_d_4x
for arm in swiglu isru_d; do
  sbatch --parsable --time=50 --job-name="m0k1-e0-$arm" slurm/celeba_k14x.slurm e0 "$arm" 160
done
~~~

Collect receipts locally after completion.

~~~sh
python -B scripts/collect_celeba_ablation.py --study k14x preflight
python -B scripts/collect_celeba_ablation.py --study k14x e0
python -B scripts/submit_celeba_ablation.py --study k14x --dry-run
~~~

## Coordinator launch after review

Use the clean, reviewed Torch checkout with the M0 receipts for submission. The empirical launch gate is 4.500 GPU-hours through epoch 100. The actual screen allocation cap is 5.000 GPU-hours.

~~~sh
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
python -B scripts/submit_celeba_ablation.py --study k14x --submit
~~~

Register the launch commit in the collector and read status from that revision.

~~~sh
python -B scripts/collect_celeba_ablation.py --study k14x status
~~~

For a passing screen, use the frozen launch checkout for the three additional training and FID stages at epochs 120, 140 and 160.

~~~sh
python -B scripts/submit_celeba_ablation.py --study k14x --continue-arm isru_d_4x --dry-run
python -B scripts/submit_celeba_ablation.py --study k14x --continue-arm isru_d_4x --submit
~~~

## Screen at epoch 100 (3 December)

All 10 jobs completed, 2.113 GPU-h (cap 5). [Full precision](results.json) · [table](results.csv)

| Epoch | K1 | R1 | N1i-4x | **K1-4x** |
|---:|---:|---:|---:|---:|
| 20 | 350.497 | 358.063 | 370.958 | 321.194 |
| 40 | 245.968 | 229.584 | 210.093 | 198.654 |
| 60 | 80.734 | 84.843 | 77.967 | 76.504 |
| 80 | 50.105 | 51.322 | 49.251 | 47.031 |
| 100 | 37.925 | 37.119 | 35.624 | **34.688** |

- **Registered screen:** K1-4x − (N1i-4x) is −0.936 and the limit is −1.0, so the arm **stops**. It misses the limit by 0.064. The rule is applied as registered, as it was for N1i-2x (a miss of 0.031).
- **What the screen shows as description.** K1-4x has the lowest epoch-100 FID of every CelebA model run so far. It is 1.230 below native SwiGLU (35.918) and 3.237 below K1 at the recipe rate. It beat N1i-4x at 40, 60, 80 and 100.
- **What it does not show.** At the time of this screen, only one seed and the first 100 epochs were available. Seven arms were screened at epoch 100 under Addenda 7 to 9, so the best of them is expected to look good by chance. The screen decides cost and not the claim, which the plan judges at 120, 140 and 160.
- K1-4x has 130,402,560 parameters at inference, N1i-4x 95,842,560.

## Continuation to epoch 160 (Addendum 10, 5 December)

Both arms resumed from their epoch-100 checkpoints after missing their screens. The hypothesis was formed after screening seven arms. The continuation and its contrasts were recorded before later FIDs existed. When seven jobs had finished and allocation had reached 3.518 GPU-h, the coordinator raised the joint cap from 3.5 to 5.0 GPU-h before reading any later FID. All 12 allocations completed, using 4.480 GPU-h (K1-4x 2.258, R1-4x 2.221). Both arms’ epoch-100 FIDs ran on H100 and their later FIDs on A100. [Addendum 10](../../refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation) · [Job and checkpoint receipts](results.json) · [Full-precision table](results.csv)

| FID50k or contrast | 100 (screen) | 120 | 140 | 160 | Registered late verdict |
|---|---:|---:|---:|---:|---|
| K1-4x | 34.688 | 28.953 | 26.526 | 24.586 |  |
| R1-4x | 35.694 | 29.070 | 26.209 | 24.234 |  |
| K1-4x − R1-4x | −1.006 | −0.117 | +0.317 | +0.352 | negligible |
| K1-4x − N1i-4x | −0.936 | −1.322 | −1.131 | −1.135 | difference, K1-4x better |
| K1-4x − native | −1.230 | −0.523 | +0.540 | +0.282 | negligible |
| R1-4x − N1i-4x | +0.070 | −1.205 | −1.448 | −1.487 | difference, R1-4x better |
| R1-4x − native | −0.224 | −0.406 | +0.223 | −0.070 | negligible |

The primary contrast was negligible at all three late milestones. K1-4x’s 1.006 lead over R1-4x at the screen did not persist. The ISRU response provided no measurable FID gain at factor four. K1-4x was also negligible against base-rate native SwiGLU.
