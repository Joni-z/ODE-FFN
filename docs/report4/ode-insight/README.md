# What do the trained ODE blocks do? Part 1: P and the hidden flow

2 December 2026 · [Protocol](protocol.md) · Engineering by Codex ([execution record](execution.md)) · Reading by Claude

Existing CelebA128 checkpoints, EMA 0.9999, one seed. Nothing was trained. T is W3's response-removed twin and T2 is W2's.

## Readings under the protocol

| Reading | K1, W1, W2 and the linear R1, T2 | W3 and its twin T |
|---|---|---|
| **H1**, flows near the identity (median update size below 0.1 in at least 20 of 24 flows) | **No.** 0 of 24 flows in every model | **Yes.** 24 of 24 |
| **H2**, ISRU in its linear regime (fewer than 10% of entries above 1 **and** ‖q(y) − y‖/‖y‖ below 0.1) | **No.** The second condition fails: 0.400 to 0.505 | **No.** 0.474 and 0.514 |
| **C**, finer hidden solve at inference | K1: **large change** | W3: **below 1%**; no FID was measured |

## Update size on real inputs

Median over flows of ‖P q(y)‖/‖y‖ (‖P y‖/‖y‖ for R1, T and T2), at each model's last measured epoch:

| K1 | R1 | W1 | W2 | T2 (epoch 120) | W3 | T |
|---:|---:|---:|---:|---:|---:|---:|
| 0.916 | 1.481 | 0.678 | 0.485 | 0.698 | 0.015 | 0.025 |

## The operator P (K1, median over 24 operators)

| | Initialization | Epoch 160 |
|---|---:|---:|
| Spectral norm | 1.152 | 3.090 |
| Stable rank | 301.378 | 69.196 |
| Largest real part of an eigenvalue | 0.574 | 1.275 |
| Fraction of eigenvalues with positive real part | 0.500 | 0.485 |
| Symmetric fraction | 0.500 | 0.504 |

- P grows and its spectrum concentrates. The symmetric fraction and the sign balance of the eigenvalues stay at their random-matrix values, so these statistics show no preference for contraction, expansion or rotation.
- R1 starts from the same P and has no ISRU. It reaches similar statistics (spectral norm 3.531, stable rank 56.616), while its P is 1.149 initial norms away from K1's.
- W3's p starts uniform within ±0.018 and stays small: at epoch 160 the median flow has 98.1% of entries below 0.05 in absolute value.

## A finer hidden solve at inference, without retraining

Pooled relative change of the velocity prediction against the one-step model. Each column is relative to its own one-step output.

| Solve | K1, bf16 (A100) | K1, float32 (H100) | W3, bf16 (A100) | W3, float32 (L40S) |
|---|---:|---:|---:|---:|
| Euler, 2 steps | 21.165% | 21.099% | 0.691% | 0.027% |
| Euler, 8 steps | 37.478% | 37.474% | 0.699% | 0.046% |
| RK4, 8 steps | 43.266% | 43.284% | 0.703% | 0.052% |

- K1's FID10k goes from 29.174 to 358.237 with eight Euler steps. These are uncompiled FID10k values, comparable only with each other.
- W3's 0.7% in bf16 is a rounding floor. Its solver effect in float32 is 0.046%.

## What this supports

- **K1 is a one-step map.** It was trained as one, so the collapse under a finer solve is expected. It says nothing about blocks trained through a solver. Those behave differently, as the next section shows.
- **R1 and T2 are informative controls.** Their flows are active, so removing ISRU there removed something, and FID did not suffer measurably. R1's linear updates are larger than K1's. That is consistent with compensation during training, which this study does not prove.

## Amendment 1: the model trained with four midpoint steps is solver-consistent

Epoch 160, existing checkpoint (FID50k 27.681). Velocity change is pooled over the Part B inputs, in float32, relative to four steps. FID10k is uncompiled bf16, all four on H100s with the same noise. [Table](midpoint-consistency.csv)

| Hidden solve at inference | Velocity change | FID10k |
|---|---:|---:|
| Midpoint, 2 steps | 3.588% | 34.836 |
| Midpoint, 4 steps (as trained) | 0 | 28.788 |
| Midpoint, 8 steps | 0.628% | 28.333 |
| Midpoint, 16 steps | 0.781% | 28.233 |
| RK4, 8 steps | 0.832% | not measured |

- **Registered reading: solver-consistent.** The change from 4 to 16 steps is 0.781% (limit 5%), and FID10k at 16 steps differs by −0.555 (limit 1.0).
- The velocity settles toward a limit as the solve is refined. The remaining distances to RK4 (0.832%, then about 0.204% and 0.051%) shrink by roughly four per halving of the step, the rate expected of a second-order method on a smooth ODE. This is an estimate: it subtracts norms as if the differences were aligned.
- The FID10k change of −0.555 is inside the 1.0 limit. It is not evidence that more steps improve quality.
- **What it shows.** Training through a solver gives a block whose output is close to the solution of its own ODE. K1 does not have this property. It is a property of the block, not a quality gain: this model is still 3.377 FID50k behind native SwiGLU (24.304).
- **Not yet excluded.** A nearly inactive flow would also look consistent, as W3 does. The sensitivity at two steps (FID10k +6.048) argues against that, but the update size of this model has not been measured. Amendment 2 measures it.

## Corrections to earlier statements

1. **The W3 twin is weak evidence about ISRU.** W3's flows change their input by about 1.5%, so removing the response could hardly matter. The earlier statement that the response contributes nothing at width 3071 is true, but it reflects inactive flows. The evidence rests on R1 (width 1200, to epoch 160) and T2 (width 2048, epoch-100 screen).
2. **W3's result is a width result.** W3 behaves as an ungated SiLU MLP of width 3071. Its 71% of the K1 gap should not be credited to an ODE.
3. **Why p stayed small is not established.** A small initialization and a small learning rate are possible reasons, as well as the loss having no use for p.

4. **"The network does not use its ODE as dynamics" was too broad.** Claude said this to the user after the K1 result. It holds for K1, which was trained with one step, and not for the midpoint model.

Report4 still carries the earlier wording for items 1 and 2.

## Limits

One seed, one input set, descriptive statistics. The float32 controls ran on other card types than the bf16 runs, so the bf16 denominators were checked to a 1% tolerance instead of exactly (largest difference 0.504%). Claude relaxed that check in round 5 so that the GPU type could be released.

## Checks

`verify_export.py` was rerun by Claude and passes: 61 checkpoint identities, 1,356 operator rows, 2,160 flow rows and 780 paired solver rows. One-step Euler equals the stored model elementwise in both precisions. The figures were not reviewed.
