# What does a hidden ODE add to an FFN?

3 December 2026 · [Derivations](derivations.md) · [Registered experiments](protocol.md) · [Literature](literature.md) · Engineering by Codex, reading by Claude

| Experiment | State | Reading |
|---|---|---|
| S1 solver ladder | done ([execution](ladder-execution.md), [table](ladder.csv), [review](../../../handoffs/20261202-odeprop-ladder/REVIEW.md)) | prediction held in all eight cells it covers |
| E1, E2, E6 (collapse, linear replacement, noise) | done ([execution](function-execution.md), [table](function.csv), [review](../../../handoffs/20261202-odeprop-function/REVIEW.md)) | E1: absorbed. E2: both models use their nonlinearity. E6: FID10k noise 0.080 to 0.195 |
| E3b (folds and norms of K1-4x) | done ([table](geometry-k14x.csv), [review](../../../handoffs/20261203-k14x-geometry/REVIEW.md)) | prediction supported: 22 of 24 flows fold at epoch 100, K1 3 of 24 |
| E3, E4, E5 (folds, diagonal, solver order) | done ([execution](geometry-execution.md), [table](geometry.csv), [review](../../../handoffs/20261202-odeprop-geometry/REVIEW.md)) | E3: folds grow in K1 only, none in M4. E4: volume change does not matter. E5: classical |
| S2 and S2b (synthetic learning-rate grid, 112 cells) | done ([execution](lrgrid-extended-execution.md), [table](lrgrid-extended.csv), [review](../../../handoffs/20261203-synthetic-lr-grid/REVIEW.md)) | no robust ODE lead: Ring8 depends on how the best cells are chosen, ordinary models lead on Product16. The CelebA pattern of R1 against N1 is not replicated |
| E7 (effective step size) | done ([execution](stepsize-execution.md), [table](stepsize.csv), [review](../../../handoffs/20261203-effective-lr/REVIEW.md)) | κ is geometry. The factors enlarge the step by about 3. The extra step does not lower the held-out loss faster |
| N1 (the shell without its operator) | done ([result](../../celeba128-n1-20261202/README.md#results-at-epoch-160)) | **N1 is worse than R1 by 3.814** at epoch 160. The [controls](../../celeba128-overparam-20261203/README.md#screen-at-epoch-100-3-december) show it was the learning rate: N1i-4x reaches **25.721** and beats R1 by 1.317 at 160 |

## S1: training through enough solver steps gives a block that solves its own ODE

Ring8 and Product16, width 64, seed 0, 20,000 updates. Ten trainings: Euler with 1 step, midpoint with 1, 2, 4 and 8. Each model is then solved with N = 1 to 32 steps at inference. Scores are median pooled SW2 over the 16k, 18k and 20k checkpoints, eight confirmation banks.

| Trained with | Ring8: SW2 at the trained N | at N = 32 | Product16: at the trained N | at N = 32 | Folded inputs (Ring8, Product16) | Reading, both tasks |
|---|---:|---:|---:|---:|---:|---|
| Euler 1 | 0.109 | 0.319 | 0.058 | 0.621 | 10.4%, 19.5% | trained to one map |
| Midpoint 1 | 0.098 | 0.144 | 0.056 | 0.129 | 0, 0 | trained to one map |
| Midpoint 2 | 0.115 | 0.127 | 0.058 | 0.066 | 0, 0 | partial |
| Midpoint 4 | 0.090 | 0.091 | 0.061 | 0.059 | 0, 0 | solver-consistent |
| Midpoint 8 | 0.089 | 0.089 | 0.060 | 0.060 | 0, 0 | solver-consistent |

- **The registered prediction holds in all eight cells it covers**, on both tasks: Euler 1 and midpoint 1 are trained to one map, and midpoint 4 and 8 are solver-consistent. Midpoint 2 is partial (+10.9% and +12.5%), which no prediction covered.
- **Folds appear only in the Euler-trained models.** Every fold is a token with an odd number of real eigenvalues of `P D(y)` below −1 ([P8](derivations.md), corrected after an adversarial check). In the midpoint-1 models no token has such an eigenvalue, although `h‖P‖` is 3.1, far above the sufficient bound of P3. The bound is sufficient, not necessary.
- **No quality difference is claimed.** At their own trained N the five Product16 models score 0.056 to 0.061, and the Ring8 scores move by more between checkpoints (0.065 to 0.237) than between models. Solving the ODE faithfully neither helps nor hurts measurably here. This comparison has no registered reading.
- **Limit.** One seed per cell, small velocity MLPs. Two tasks agree, but they share the trainer and the sampler.

Claude rerun of the [verifier](../../../studies/ode_properties_20261202/ladder/verify.py) passes. The midpoint-4 cells reproduce the archived weights and samples bit for bit.

## E3: K1 starts to fold at epoch 100, M4 never folds

CelebA128, existing checkpoints, 256 tokens for each of the 24 flows. A cell gives flows with at least one folded token / folded tokens out of 6,144. For M4 every one of its four steps is counted.

| Model | Epochs 0 to 80 | 100 | 120 | 140 | 160 |
|---|---:|---:|---:|---:|---:|
| K1 (one Euler step, dense P) | 0 / 0 | 3 / 228 | 9 / 541 | 12 / 1,012 | 12 / 1,436 |
| W1 (one Euler step, shared P) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| W2 (one Euler step, rank 192) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 19 |
| M4 (four midpoint steps) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- **Registered readings.** *Folds grow with training:* yes for K1, no for W1, W2 and M4. *The solver prevents folds:* yes, as defined (M4 has none at any epoch, K1 has some at 160).
- **What the second reading does not show.** One Euler step alone does not produce folds: W1 never folds and W2 folds in one flow only. The comparison of M4 with K1 does not isolate the solver.
- **The norm alone does not decide it.** K1 folds only at `h‖P‖` of 1.783 or more, but some K1 flows with 4.265 do not fold, and W1 reaches 4.160 without a fold.
- **P3 corollary not tested.** Every Euler flow has `h‖P‖` above 1. For M4, 187 of 216 rows satisfy the sufficient bound, and the other 29 have no fold either.
- **P8 prediction held:** M4 has no negative step. The eigenvalue parity in K1 was not evaluated.

### E3b: K1-4x folds far more, and has the best epoch-100 FID

K1 with a 4 times larger FFN learning rate ([screen](../../celeba128-k1-4x-20261203/README.md#screen-at-epoch-100-3-december): 34.688 at epoch 100, K1 37.925). Same scan as E3, K1 / K1-4x. [Execution](geometry-k14x-execution.md) · [table](geometry-k14x.csv) · [review](../../../handoffs/20261203-k14x-geometry/REVIEW.md)

| Epoch | Folded flows of 24 | Folded tokens of 6,144 | Median ‖P‖ | Largest ‖P‖ |
|---:|---:|---:|---:|---:|
| 20 | 0 / 0 | 0 / 0 | 1.160 / 2.107 | 1.579 / 3.206 |
| 40 | 0 / 9 | 0 / 1,389 | 1.530 / 4.222 | 2.208 / 5.508 |
| 60 | 0 / 14 | 0 / 1,469 | 1.964 / 5.317 | 2.555 / 7.360 |
| 80 | 0 / 20 | 0 / 1,920 | 2.463 / 5.951 | 3.022 / 8.767 |
| 100 | 3 / 22 | 228 / 2,094 | 2.737 / 6.304 | 3.422 / 9.899 |

- **Registered prediction supported:** at epoch 100 both the median ‖P‖ and the folded tokens of K1-4x are larger than K1's.
- **The block with the best epoch-100 FID is the one furthest from an ODE.** At least 22 of its 24 trained maps are not the flow of any ODE ([P3](derivations.md)), against 3 for K1 at the same epoch. This is one pair of runs. It shows that being an ODE flow is not needed for a good FID here, and not that folding helps.

## E4: removing diag(P) does not cost quality

Operators changed at inference only, epoch 160. FID10k in bf16 on the same noise stream as the original.

| Model | Intervention | Velocity change | Median log\|det J\| | FID10k (original) | Difference |
|---|---|---:|---:|---:|---:|
| K1 | remove diag(P) | 1.676% | −1.792 (from −21.307) | 27.870 (29.079) | −1.208 |
| M4 | remove diag(P) | 1.642% | 0.025 (from −9.854) | 28.422 (28.788) | −0.366 |
| K1 | keep diag(P) only | 128.584% | −15.622 | 299.720 (29.079) | +270.642 |
| M4 | keep diag(P) only | 100.863% | −9.746 | 311.099 (28.788) | +282.312 |

- **Registered reading: volume change does not matter** for both models (FID10k at most 1.0 above the original after removing diag(P)). The check on the theory also holds: with the diagonal removed, the M4 flows are volume-preserving (medians between −0.093 and 0.437).
- **The learned contraction is a by-product.** It sits almost entirely on the diagonal (M4: −9.854 to 0.025; K1: −21.307 to −1.792). Training drives it, but the sampler does not need it.
- K1's FID10k is 1.208 lower without the diagonal. FID10k noise is not measured yet (E6), so this is not read as an improvement.
- The "diagonal only" rows have no registered reading. They show that the coupling between hidden units carries the function.

## E5: the hidden solve converges at the classical orders

Float64, error against RK4 with 128 steps, 24 flows, median fitted order.

| Model, epoch | Euler | Midpoint | RK4 |
|---|---:|---:|---:|
| K1, 0 | 0.990 | 1.995 | 4.019 |
| K1, 160 | 0.976 | 1.976 | 3.930 |
| M4, 0 | 0.990 | 1.995 | 4.019 |
| M4, 160 | 0.965 | 1.972 | 3.945 |

- **Registered reading: classical.** All medians are within 0.3 of 1, 2 and 4.
- The error of four midpoint steps grows with `‖P‖` (slope of log error against log norm 1.607 for K1, 2.658 for M4, 2.092 together). This is a description, and the two models differ.

## E1 and N1: the operator adds no function, and R1 still beats the MLP at the same learning rate

P1 says a block with linear flows equals an ungated MLP of the same width. Both halves were tested.

**E1, collapse.** R1, T and T2 were rewritten as plain MLPs by multiplying their operators into the projections.

| Model | Largest velocity change (float32) | FID10k change | FFN parameters per block |
|---|---:|---:|---:|
| R1 | 2.605e−6 | −0.044 | 4,723,200 → 1,843,200 |
| T | 2.298e−6 | +0.019 | 4,723,198 → 4,717,056 |
| T2 (epoch 120) | 2.251e−6 | −0.001 | 4,718,592 → 3,145,728 |

Registered reading: **absorbed** for all three (limits 1e−4 and 0.1). At inference R1 needs 39% of its FFN parameters and the same share of its matrix arithmetic.

**N1, the same class trained directly.** The MLP that R1 collapses to, trained from scratch with R1's recipe, is 3.814 FID worse at epoch 160.

| Model at epoch 160 | Parameters at inference | FID50k |
|---|---:|---:|
| R1 collapsed (trained with P) | 95,842,560 | 27.038 (R1, uncollapsed) |
| N1 (trained without P) | 95,842,560 | 30.852 |
| R4, SwiGLU at width 1200 | 106,939,776 | 28.001 |
| native SwiGLU | 130,405,632 | 24.304 |

The FID50k of collapsed R1 was not measured. Its FID10k differs from R1's by 0.044, below the noise. **What the controls show so far (epoch 100).** From R1's exact initial function the MLP is worse still (45.266 against 41.852 for N1), so initialization is not the cause. With a 4 times larger FFN learning rate it reaches 35.624, ahead of R1 (37.119) and of native SwiGLU (35.918). **At epoch 160** it reaches 25.721: 1.317 better than R1, 5.131 better than N1 and 1.417 worse than native SwiGLU ([result](../../celeba128-overparam-20261203/README.md#n1i-4x-at-epoch-160-3-december)). By the registered reading R1's advantage over N1 was an effective learning rate, for the factors tested. [Addendum 8](../../celeba128-lr-controls-20261203/README.md#screen-at-epoch-100-3-december) tried the same factor on native SwiGLU and on R1 at epoch 100: SwiGLU is 0.559 worse than at 5e-5, and R1-4x is 0.070 from N1i-4x. At a tuned rate the operator adds nothing measurable.

## E2: the nonlinear models use their nonlinearity

The 24 flows of K1 and M4 were replaced by the best linear maps fitted on 1,024 images and tested on another 1,024.

| Model | Held-out residual, fit / I + P | Velocity change | FID10k, original → fitted |
|---|---:|---:|---:|
| K1 | 0.065 / 0.440 | 9.919% | 29.079 → 83.772 |
| M4 | 0.081 / 0.494 | 10.937% | 28.788 → 110.133 |

- **Registered reading: both use their nonlinearity** (velocity change above 5% and FID10k more than 5.0 above the original).
- This says what the trained networks rely on. It does not say the nonlinearity helps: R1, trained without it, has the same FID as K1.
- The fit is stable: cutoffs 1e−5, 1e−6 and 1e−7 gave identical residuals and velocity changes.

## E6: FID10k noise

Five disjoint blocks of 10,000 samples from one 50,000-sample seed-0 stream: native SwiGLU 25.459 ± 0.080, M4 28.805 ± 0.195 (sample standard deviation). Twice the deviation is 0.160 and 0.389.

- **Use.** A FID10k difference below these values is not resolved. E4's M4 change of −0.366 is not resolved. K1's −1.208 exceeds both values, but K1's own noise was not measured.
- The blocks share one noise stream, so they do not measure the variation between seeds.

## E7: the operator is a step-size amplifier, and the amplification is geometry

R1 (an MLP of width 1200 with two dense linear factors) against the same function without them. Live weights of existing checkpoints, seed 0.

**E7a, κ of P9.** Measured κ is 2.648 (median over blocks, sides, batches and the eight milestones). A random Gaussian gradient with the same weights gives κ₀ = 2.622. The median κ/κ₀ is 1.027, between 0.982 and 1.075 at each milestone.

- **Registered reading: κ is not distinguishable from geometry** (the limit is 1.25 or 0.8). The factor enlarges the first-order step of a sign optimizer by about 2.6 whatever the gradient is. The learned gradient adds nothing measurable to it.

**E7c, paired restarts.** From R1's live weights at epochs 20, 60, 100 and 160, fresh AdamW state, 50 updates on one fixed stream. F keeps the factors. D1, D2 and D4 are the exactly collapsed MLP with the FFN learning rate multiplied by 1, 2 and 4. All start from the same function (differences below 3e−6).

| Epoch | u₈(F) / u₈(D1) | Multiplier m with u₈(m) = u₈(F) | Held-out loss decrease F, D1 |
|---:|---:|---:|---:|
| 20 | 2.662 | 2.702 | −8.397e−4, −2.236e−4 (both increase) |
| 60 | 2.917 | 3.003 | 1.041e−5, 1.882e−4 |
| 100 | 3.102 | 3.034 | 8.161e−5, 1.185e−4 |
| 160 | 3.155 | 3.382 | 7.929e−6, 9.750e−5 |

- **Registered reading: the factors enlarge the step**, at all four epochs (limit 1.5). The equivalent learning-rate multiplier is 3.018 in the median, inside the range 2.702 to 3.382. N1i-2x matches R1 at epoch 100 and N1i-4x beats it, which brackets the same number.
- **Registered reading: the extra step does not help** in these restarts. F lowers the held-out loss less than D1 at 60, 100 and 160, and raises it more at 20. D2, the MLP at twice the rate, does as well as or better than F at all four epochs. By the closing sentence of the protocol this supports the reading that **R1's gain is a learning-rate effect**.
- **What this does not show.** These are 50 updates after an optimizer reset, near a noisy optimum, and the loss changes are of order 1e−4 on a loss of 0.03. They do not predict FID. A larger rate raised the loss here and still lowered FID over 160 epochs.

**E7b, restored AdamW.** Median function-space change u of each block's FFN after 8 real updates from the saved state (description, no reading):

| Model | Epoch 20 | 60 | 100 | 160 |
|---|---:|---:|---:|---:|
| native SwiGLU | — | — | 0.013 | 0.012 |
| R4 (SwiGLU, width 1200) | 0.013 | 0.012 | 0.011 | 0.011 |
| N1 | 0.008 | 0.010 | 0.010 | 0.010 |
| N1i-4x | 0.025 | 0.024 | 0.020 | 0.019 |
| R1 | 0.019 | 0.023 | 0.023 | 0.020 |
| K1 / K8 / M4 | 0.016 / 0.017 / 0.017 | 0.018 / 0.025 / 0.022 | 0.020 / 0.029 / 0.028 | 0.021 / 0.029 / 0.026 |
| W1 / W2 / W3 / W3 twin | 0.017 / 0.017 / 0.015 / 0.014 | 0.024 / 0.021 / 0.015 / 0.016 | 0.025 / 0.024 / 0.014 / 0.015 | 0.026 / 0.024 / 0.013 / 0.015 |

- R1 moves 1.9 to 2.6 times as far as N1, and 2.5 to 2.8 times as far as N1i, per 8 updates.
- **Every block with a dense or low-rank operator moves about twice as far as SwiGLU and as the plain MLP.** The diagonal blocks W3 and T move like the plain ones. Every CelebA comparison at 5e−5 therefore compares blocks at different effective step sizes.
- The step size does not order the models by FID: W3 (0.014 at 100) has a better FID than K1 (0.020).

## S2 and S2b: no robust ODE lead once the learning rate is tuned

Ring8 and Product16, width 64, seed 0, base rate 3e-4 times eight factors from 0.0625 to 8, 20,000 updates, 112 cells. Scores are median pooled SW2 over the 16k, 18k and 20k checkpoints. Each cell's rate is chosen on the selection stream, and the scores below are confirmation scores. O is the better ISRU cell (one Euler step, four midpoint steps). C is the best of plain MLP, linear flow and SwiGLU at width 64. S2 used five factors and nine of its 14 choices were on the lower edge, so [S2b](lrgrid-extended-execution.md) added three lower ones.

| Task | Rate | O / C, cells chosen on the confirmation stream | O / C, cells chosen on the selection stream | Registered reading |
|---|---|---:|---:|---|
| Ring8 | base (×1) | 0.935 | | no clear lead |
| Ring8 | tuned, 8 factors | **0.848** (0.064 / 0.076) | 1.008 (0.076 / 0.076) | ODE lead survives tuning (first column) |
| Product16 | base (×1) | 1.184 | | ordinary models lead |
| Product16 | tuned, 8 factors | **1.182** (0.045 / 0.038) | 1.188 (0.045 / 0.038) | ordinary models lead |

- **No ODE lead is claimed on Ring8.** The registered reading is positive when the better ISRU cell is picked by its confirmation score (the rule the tables use) and not when it is picked on the selection stream. The protocol did not fix this choice. It was found after the result was seen, so both are reported.
- **Product16:** the ordinary models lead under both rules.
- **The base-rate comparison** (0.935 and 1.184) was made at the recorded rate, which is above the best rate of most cells. Lower rates improve all seven architectures on at least one task. The earlier synthetic studies compared models at one learning rate and are not tuned comparisons.
- One chosen factor is still on the lower edge (Ring8 SwiGLU, 0.0625). Its scores at the three lowest factors are 0.077, 0.076 and 0.076.

**The pair that tests P9** (`S-N1` = `W_out SiLU(W_in x)`, `S-R1` the same with two dense linear factors, width 64):

| Task | S-R1 / S-N1 at ×1 | S-R1 / S-N1 tuned | Chosen factor S-R1, S-N1 | Readings |
|---|---:|---:|---|---|
| Ring8 | 1.272 | 1.159 | 0.25, 0.5 | CelebA pattern not replicated |
| Product16 | 0.991 | 0.919 | 0.125, 0.125 | CelebA pattern not replicated |

- **The CelebA pattern is not replicated.** At the base rate the factors make the synthetic model worse on Ring8 and equal on Product16.
- **The amplifier prediction is unclear.** The factor chosen for S-R1 is at most half of S-N1's on Ring8 (0.25 against 0.5) and equal on Product16 (0.125), so it is neither supported nor contradicted.
- Folds: the one-step cells have none at low factors and more at high ones, but not in a monotone way.
