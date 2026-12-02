# E3–E5 execution

All 36 E3 cells, four E4 interventions and four E5 grids completed on Torch. The table retains full precision. The manifest binds the checkpoints, bank, source, raw files and Slurm receipts. [Results table](geometry.csv) · [Manifest](geometry.json).

The H100 probe projected 2.105 GPU-hours under the 8 GPU-hour limit. Slurm recorded 5,881 seconds (1.634 GPU-hours) across 27 single-GPU allocations. All exited 0:0. Before the new cells started, four Amendment 3 replays matched all 24,576 historical token positions exactly, with zero sign mismatches and zero maximum absolute log-determinant error.

## Numerical conventions

- E3 and E4 capture FP32 flow inputs in native eager forwards with autocast and TF32 disabled. Jacobians use FP64. NumPy PCG64 seed 20261202 draws 256 positions for each of the 24 flow calls. W1 reuses a matrix for its two calls per block. They see different inputs and have separate rows. Each M4 token records four step signs and their product under the protocol clarification at commit `97c0819`.
- Operator spectral norms come from the ODE insight tables, joined to the model, flow, epoch and checkpoint SHA256. M4 uses a step size of 0.25. Each one-step model uses 1. The W2 rank-192 determinant is checked against the width-2048 dense determinant on all 256 positions of block 0, flow 1 at epoch 160.
- E4 measures each modified network on its own propagated flow inputs. Relative velocity change is the square root of the pooled squared difference divided by the pooled native velocity energy. Each BF16 FID uses the original H100 evaluator, 10,000 images, batch 256, noise seed 0, single-branch Heun50 and the deterministic CelebA training reference. The paired original score comes from the same-card, same-stream ODE insight Part 2 receipt.
- E5 casts each observed flow input and its matrix to FP64 before solving. All tokens of the first 256 images at all five times contribute. Each method's pooled error is relative to RK4 with 128 steps. Fitted order is the OLS slope of log error against log(1/N), retaining errors above 1e−10. The midpoint-N4 regressions use log spectral norm as predictor and log relative error as response across both epochs. The table includes each model and the pooled fit.

## E3 measurements

Each cell has 24 flow calls and 6,144 sampled tokens. Entries give the number of flow calls with a negative step determinant and the number of affected tokens. The full-map negative counts matched the negative-step counts in every cell.

| Model | Epochs 0–80 (each) | 100 | 120 | 140 | 160 | Smallest h‖P‖ with a negative step |
|---|---:|---:|---:|---:|---:|---:|
| K1 | 0 / 0 | 3 / 228 | 9 / 541 | 12 / 1,012 | 12 / 1,436 | 1.783 |
| W1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — |
| W2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 19 | 4.107 |
| M4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — |

None of the 648 Euler flow/epoch rows had h‖P‖ below one, so the sufficient condition had no qualifying rows. The W2 rank and full-width calculations agreed on 256/256 signs, with maximum absolute log-determinant difference 2.398e−14.

## E4 measurements

Velocity changes are relative to the native model. Each median in this table is taken over the 24 flow medians. The CSV records all individual flow medians.

| Model | Intervention | Relative velocity change | Median log abs determinant | Original FID10k | Intervention FID10k | Difference |
|---|---|---:|---:|---:|---:|---:|
| K1 | Remove diagonal | 1.676% | −1.792 | 29.079 | 27.870 | −1.208 |
| K1 | Keep diagonal only | 128.584% | −15.622 | 29.079 | 299.720 | +270.642 |
| M4 | Remove diagonal | 1.642% | 0.025 | 28.788 | 28.422 | −0.366 |
| M4 | Keep diagonal only | 100.863% | −9.746 | 28.788 | 311.099 | +282.312 |

All 24 M4 flow medians with the diagonal removed lay between −0.093 and 0.437, within the registered interval [−1, 1].

## E5 measurements

The table gives the median fitted order over 24 flows per method, model and epoch. The fits retained five or six step counts per flow. The CSV gives the errors, reference energies and number of points in every fit.

| Model | Epoch | Euler | Midpoint | RK4 |
|---|---:|---:|---:|---:|
| K1 | 0 | 0.990 | 1.995 | 4.019 |
| K1 | 160 | 0.976 | 1.976 | 3.930 |
| M4 | 0 | 0.990 | 1.995 | 4.019 |
| M4 | 160 | 0.965 | 1.972 | 3.945 |

At midpoint N = 4 the slope against log spectral norm was 1.607 for K1 and 2.658 for M4, with 48 flow/epoch observations per model. The combined slope over all 96 observations was 2.092.


## Raw verification

On Torch, from `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry`, run the verifier against the full-precision token rows and per-time sums of squares.

```sh
/scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B src/studies/ode_properties_20261202/geometry/verify.py --curated curated --raw .
```

The verifier reproduced 3,072 table rows, 245,760 token determinants, 1,021 medians, 288 fitted flow orders, three norm slopes and four FID pairs. Submission commands and job IDs are in the [handoff report](../../../handoffs/20261202-odeprop-geometry/round-1-report.md).
