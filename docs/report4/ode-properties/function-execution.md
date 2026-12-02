# E1, E2 and E6 measurements

The input bank contains 2,048 CelebA training images evaluated at each of five times (0.1, 0.3, 0.5, 0.7 and 0.9). The checkpoint EMA decay is 0.9999. T2 uses epoch 120. All other models use epoch 160. Inference uses the eager single-branch Heun sampler with 50 steps and a final Euler step.

The full-precision [table](function.csv) and [manifest](function.json) bind the measurements to their checkpoints, raw rows, fitted maps, singular spectra and Slurm accounting.

## Native identities and precision

Before any replacement, on the first 32 images at time 0.1 each instrumented native model reproduced all 12 stored FFN forwards and the velocity elementwise in strict float32. For the five two-flow models, all 24 native flows were also checked. A separate replay used all 2,048 images at time 0.1 to check each archived BF16 flow-input squared norm. The largest relative discrepancy against the earlier A100 was 7.450e-4 on the H100. For M4 the largest discrepancy against the earlier H100 was 3.375e-16. Native SwiGLU reproduced the first eight archived H100 trajectory endpoint distances exactly.

E1 forms both absorbed weights in float64, then stores them in float32. The full-bank maximum is the largest per-image relative velocity L2 over 10,240 image/time pairs. For E2 the pooled velocity change is the square root of the summed squared change divided by the summed squared native velocity norm, on the 5,120 held-out image/time pairs. Strict float32 disables autocast and both cuDNN and matmul TF32. BF16 uses CUDA autocast with float32 checkpoint parameters.

## Fit and sampling conventions

E2 collects native strict-float32 flow input/output pairs. Per flow, the fit uses all tokens at all five times from images 0–1023. This gives 327,680 tokens in each of blocks 0–3 and 491,520 in each of blocks 4–11. All arrays use zero-based block indices. Each flow is tested on the same counts from images 1024–2047. The float64 normal equations have no intercept. Flow 1 is fitted on the column space recovered by a float64 SVD of the input projection. Its minimum-norm extension vanishes on the orthogonal complement. Flow 2 retains token-matrix singular values above 1e-6 times the largest, with sensitivity fits at 1e-5 and 1e-7. Condition numbers refer to the retained token singular values. All 24 fits are applied together. The controls are I + P, plus the four-step midpoint linearization for M4.

E1 counts parameters per transformer FFN. Each multiply-accumulate counts as two FLOPs. Elementwise residual additions and diagonal multiplications are counted separately. The table gives FLOPs before the common width-many SiLU evaluations and gives the number of SiLU evaluations explicitly.

FID uses batch 256, BF16 autocast and the original PNG writer. Torch-fidelity extracts features with batch 64 against the deterministic 128-pixel center crop of the official CelebA training split. Each E6 original generates a continuous seed-0 sequence of 196 full batches. Only indices 0–49,999 enter the five consecutive blocks. Every sampler call is checked against a duplicate draw from a copy of its CUDA RNG state, including the unused tail of the last batch. Each paired 10k run uses the identical first 40 draws. E6 reports the sample standard deviation (divisor four) over five blocks of a single noise stream.

## E1 measured values

| Model | Max FP32 velocity change | Max BF16 velocity change | Original FID10k | Collapsed FID10k | Paired change |
|---|---:|---:|---:|---:|---:|
| R1 | 2.605e-6 | 1.967% | 28.042 | 27.997 | −0.044 |
| T | 2.298e-6 | 1.844% | 26.832 | 26.851 | +0.019 |
| T2 | 2.251e-6 | 1.748% | 32.651 | 32.650 | −0.001 |

| Model | Original FFN parameters | Collapsed parameters | Original FLOPs/token | Collapsed FLOPs/token | Common SiLUs/token |
|---|---:|---:|---:|---:|---:|
| R1 | 4,723,200 | 1,843,200 | 9,448,800 | 3,686,400 | 1,200 |
| T | 4,723,198 | 4,717,056 | 9,446,396 | 9,434,112 | 3,071 |
| T2 | 4,718,592 | 3,145,728 | 9,441,280 | 6,291,456 | 2,048 |

## E2 held-out measurements

All residuals below pool the squared energies over native held-out tokens. The velocity changes use the separate end-to-end comparison after replacing all 24 flows.

| Model | Fit residual | I + P residual | Midpoint linearization residual | Velocity change | Original FID10k | Fitted FID10k | Paired change |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | 0.065 | 0.440 | — | 9.919% | 29.079 | 83.772 | +54.693 |
| M4 | 0.081 | 0.494 | 1.221 | 10.937% | 28.788 | 110.133 | +81.346 |

All 12 first flows in each model resolved 768 directions. Their retained condition numbers ranged from 612.041 to 11,967.863 for K1 and 599.514 to 21,083.048 for M4. All 12 second flows resolved 1,200 directions at each cutoff, with condition numbers of 57.083–344.547 for K1 and 64.292–846.191 for M4. Across the three cutoffs, the per-flow test residuals and end-to-end velocity changes were identical. The CSV gives every flow's residual, rank and condition number. The JSON gives every fitted singular value.

## E6 disjoint 10,000-image blocks

| Epoch-160 model | Block 1 | Block 2 | Block 3 | Block 4 | Block 5 | Mean | Sample SD | Twice SD | Block 1 minus archived FID10k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native SwiGLU | 25.558 | 25.430 | 25.524 | 25.420 | 25.363 | 25.459 | 0.080 | 0.160 | +1.586e-4 |
| M4 | 28.788 | 29.126 | 28.806 | 28.673 | 28.630 | 28.805 | 0.195 | 0.389 | −6.966e-5 |


## Execution and replay

The timing probe projected 3.772 H100 GPU-hours. A replacement-only R1 retry revised the projection to 3.787. Slurm recorded 9,283 allocated GPU seconds (2.579 GPU-hours), including the 552-second failed attempt. Of 20 submitted jobs, 13 completed, one failed during cached reference-statistics loading and six dependent jobs were cancelled before allocation. The run IDs and recovery details are in the [worker report](../../../handoffs/20261202-odeprop-function/round-1-report.md).

Run the portable checks from the repository root.

```sh
python3 -B studies/ode_properties_20261202/function/verify.py
```

For a raw replay on Torch, use the source snapshot deployed with the measurements.

```sh
cd /scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function/src
py=/scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python
fun=studies/ode_properties_20261202/function
"$py" -B "$fun/tables.py" verify
"$py" -B "$fun/verify.py" --tables ../curated --raw ..
```
