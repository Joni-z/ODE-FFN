# CelebA128 FFN learning-rate controls

S4 and R1-4x use native SwiGLU and the width-1200 linear shell, respectively. Both use seed 0, batch 256, five warmup epochs, a constant base learning rate of 5e-5, zero weight decay and detached FID50k every 20 epochs. Their only intervention is a fourfold FFN learning rate. [Addendum 8](../../refine-logs/EXPERIMENT_PLAN.md#addendum-8-3-december-the-same-learning-rate-factor-on-the-gated-baseline-and-on-r1)

| Arm | FFN tensors at 2e-4 | Total parameters | Continue at epoch 100 if |
|---|---|---:|---|
| S4, `swiglu_4x` | `w12` and `w3` weights and biases in all 12 blocks | 130,405,632 | S4 − native ≤ −1.000 |
| R1-4x, `linear_shell_4x` | All four matrices per block, including both residual projections | 130,402,560 | R1-4x − N1i-4x ≤ −1.000 |

At epoch 100 the reference FIDs are 35.918 for native, 37.119 for R1 and 35.624 for N1i-4x. The launcher and collector use full precision. [Native](../celeba128-wide-20261114/continuation-160/matched-FID.csv) · [R1](../celeba128-ablation-20261130/results.csv) · [N1i-4x receipt identity](n1i-4x-reference.json)

## CPU verification

Each arm matched all 183 state tensors of its parent and its post-construction RNG. Both have 90 and 44 non-FFN tensors at 5e-5. S4 has two additional groups of 24 biases and 24 weights at 2e-4. R1-4x has 48 matrices at 2e-4. In a two-step float64 AdamW check with identical fixed gradients, non-FFN updates were bitwise equal. The maximum absolute error against four times the parent’s FFN update was 5.551e-17 for S4 and 2.220e-16 for R1-4x. All 19 distinct existing arm/order configurations matched main at `c27555b` for state, loss, gradients and optimizer groups. [CPU proof](cpu.json)

## Torch M0

| Arm | H200 preflight | Finite updates | Allocated seconds | Projected GPU-h through epoch 100 |
|---|---:|---:|---:|---:|
| S4 | 25481369 | 8/8 | 139 | 3.645 |
| R1-4x | 25481370 | 8/8 | 105 | 4.011 |

The empirical total is **7.656 GPU-h**, below the 9.000 launch gate. G2 provided the gated calibration and N1 provided the ungated calibration. Both historical speed probes used H200. The inherited estimator sets each stage's Slurm time limit. [CUDA losses](readiness.json) · [Timing, calibrations and limits](timing.json)

The epoch-160 E0 replays also passed. Native SwiGLU scored **24.305** on H100 (job 25481371, 527 seconds) and dense K1 scored **27.835** on H200 (job 25481372, 531 seconds). Their full-precision differences from the historical FIDs were +0.001 and +0.046 when rounded to three decimals, both within 0.300. The four M0 jobs used **1,302 GPU-seconds (0.362 GPU-h)**. [E0 receipts](E0.json)

## Reproduce M0

Run the CPU checks in the JiT environment. Full command lines and verification results are in the [worker report](../../handoffs/20261203-lr-controls-m0/round-1-report.md).

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
python -B tests/check_celeba_lrcontrols.py --output docs/celeba128-lr-controls-20261203/cpu.json
python -B tests/check_celeba_lrcontrols_results.py
~~~

For the four approved M0 allocations on Torch, stage the files in the CPU source inventory and verify their hashes before submitting.

~~~sh
ops=/scratch/zz5070/ODE_FFN/operations/celeba-lr-controls-20261203
mkdir -p "$ops/preflight"
cd "$ops/src"
sha256sum -c --quiet ../staged.sha256
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
for arm in swiglu_4x linear_shell_4x; do
  sbatch --parsable --constraint=h200 --time=30 --job-name="m0lr-$arm" slurm/celeba_lrcontrols.slurm preflight "$arm"
done
for arm in swiglu isru_d; do
  sbatch --parsable --time=50 --job-name="m0lr-e0-$arm" slurm/celeba_lrcontrols.slurm e0 "$arm" 160
done
~~~

Collect locally after the jobs complete.

~~~sh
python -B scripts/collect_celeba_ablation.py --study lrcontrols preflight
python -B scripts/collect_celeba_ablation.py --study lrcontrols e0
python -B scripts/submit_celeba_ablation.py --study lrcontrols --dry-run
~~~

## Coordinator launch after review

On Torch, use the clean reviewed checkout containing the M0 receipts. The default submission schedules five training stages and five FID50k jobs per arm through epoch 100. The combined empirical launch gate is 9 GPU-hours. The actual allocation cap for the two screens is 10 GPU-hours.

~~~sh
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
python -B scripts/submit_celeba_ablation.py --study lrcontrols --submit
~~~

Register the launch commit in the collector. Run status from the checkout containing that registration.

~~~sh
python -B scripts/collect_celeba_ablation.py --study lrcontrols status
~~~

Return to the frozen launch checkout for a qualifying arm. Set `arm` to the name that passed its screen. The continuation adds three training stages and three FIDs through epoch 160. If Slurm has purged the epoch-100 training job, the launcher verifies its successful accounting and the resume checkpoints before submitting epoch 120.

~~~sh
python -B scripts/submit_celeba_ablation.py --study lrcontrols --continue-arm "$arm" --dry-run
python -B scripts/submit_celeba_ablation.py --study lrcontrols --continue-arm "$arm" --submit
~~~

## Screen at epoch 100 (3 December)

All 20 jobs completed, 4.111 GPU-h (cap 10). [Full precision](results.json) · [table](results.csv)

| Epoch | native | S4 | R1 | R1-4x | N1i-4x |
|---:|---:|---:|---:|---:|---:|
| 20 | | 383.465 | 358.063 | 363.968 | 370.958 |
| 40 | | 238.985 | 229.584 | 177.757 | 210.093 |
| 60 | | 87.657 | 84.843 | 86.167 | 77.967 |
| 80 | | 56.611 | 51.322 | 52.014 | 49.251 |
| 100 | **35.918** | 36.476 | 37.119 | 35.694 | 35.624 |

| Arm | Registered screen | Decision |
|---|---|---|
| S4 | S4 − native +0.559 (limit −1.0) | stop |
| R1-4x | R1-4x − N1i-4x +0.070 (limit −1.0) | stop |

- **Reading of S4:** a 4 times larger FFN learning rate does not help native SwiGLU by the margin. Other factors were not tested.
- **Reading of R1-4x:** at epoch 100 the linear operator gave no gain over the same MLP without it. The two are 0.070 apart. R1 itself gains 1.425 from the larger rate (37.119 to 35.694).
- At the screen, increasing the MLP rate appeared to explain R1’s advantage. Addendum 10 below tests that reading at the later milestones.
- **What this does not show.** These are epoch-100 screens of one factor. A tuned comparison needs a search over rates for every block, which is not registered. SwiGLU's best known rate stays 5e-5.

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

At the same fourfold FFN rate, R1-4x finished 1.487 below N1i-4x. Their screen had favored N1i-4x by 0.070. The ranking of N1, R1, N1i-4x and R1-4x is consistent with the roughly threefold effective-step increase measured in E7c. No MLP was trained at R1-4x’s effective rate. After collapse, R1-4x has 95.8M inference parameters and was negligible against native SwiGLU (130.4M).
