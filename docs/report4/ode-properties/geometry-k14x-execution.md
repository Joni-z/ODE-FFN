# E3b. Folds and operator norms of K1-4x

Each entry gives K1 / K1-4x. Folded flows are out of 24. Folded tokens are out of 6,144.

| Epoch | Folded flows | Folded tokens | Median spectral norm | Largest spectral norm |
|---:|---:|---:|---:|---:|
| 20 | 0 / 0 | 0 / 0 | 1.160 / 2.107 | 1.579 / 3.206 |
| 40 | 0 / 9 | 0 / 1,389 | 1.530 / 4.222 | 2.208 / 5.508 |
| 60 | 0 / 14 | 0 / 1,469 | 1.964 / 5.317 | 2.555 / 7.360 |
| 80 | 0 / 20 | 0 / 1,920 | 2.463 / 5.951 | 3.022 / 8.767 |
| 100 | 3 / 22 | 228 / 2,094 | 2.737 / 6.304 | 3.422 / 9.899 |

## Measurement

Each milestone uses EMA 0.9999 from its numbered checkpoint. Each of the 24 first-order flows is evaluated at the same 256 token positions as E3, sampled from 2,048 bank images at five diffusion times with seed 20261202. The native forward uses FP32 with autocast and TF32 disabled. The signed Jacobian determinant and the full singular spectrum of each width-1200 matrix use FP64. A token counts once when its single Euler step has a negative determinant. Its step size is one, so the recorded step-scaled norm equals the largest singular value.

The CSV pairs each K1-4x flow with the corresponding archived K1 flow and includes one summary per epoch. The median averages the two middle values across 24 flows. Each arm has 6,144 sampled tokens at each epoch. [Paired rows](geometry-k14x.csv) · [Checkpoints, raw hashes and accounting](geometry-k14x.json).

## Reproduction and compute

Before the first K1-4x checkpoint, the K1 epoch-100 replay matched all 6,144 E3 token positions and signs, with 228 folds across three flows. The maximum absolute log-determinant difference was zero. The 24 recomputed spectral norms agreed within 4.0e−15.

The H100 probe projected 0.098 GPU-hours. Timing the complete K1 replay revised the projection to 0.090 GPU-hours. Torch job `25510606` completed all six scans in 181 allocated H100 seconds (0.050 GPU-hours) under the 1 GPU-hour cap.

## Raw verification

On Torch, run the following from `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/geometry4x`.

```sh
python3 -B src/studies/ode_properties_20261202/geometry4x/verify.py --curated curated
```
