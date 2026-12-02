# What do the trained ODE blocks do?

2 December 2026 · [Protocol and amendments](protocol.md) · [Execution record](execution.md) · Engineering by Codex, reading by Claude, [blind review](../../../handoffs/20261202-ode-insight-review/REVIEW.md) by Claude and Antigravity, [controls reviewed](../../../handoffs/20261202-ode-insight-controls/REVIEW.md)

Existing CelebA128 checkpoints, EMA 0.9999, one seed, nothing trained. T is W3's twin without ISRU and T2 is W2's. M4 is the model trained with four midpoint steps.

## Findings

1. **Dense and low-rank hidden flows are active; diagonal ones are not.** K1, R1, W1, W2 and T2 change their input by 49% to 148%. W3 and T change it by 1.5% and 2.5%.
2. **K1 works only as a one-step map.** It was trained as one. Under a finer solve at inference its FID10k collapses.
3. **M4 is consistent under a finer solve, and this is generic.** From 4 to 16 midpoint steps its velocity changes by 0.781%. Four midpoint steps resolve K1's P equally well, so by the registered reading the consistency is not specific to the model trained through the solver. What training did to P may still affect it.
4. **Training enlarges the dense flows about 2.6 times and makes them contract volume.** K1, R1 and M4 all start active (update size 0.350 to 0.576) with almost no volume change. Neither trend is specific to M4.
5. **At least 12 of K1's 24 trained maps are not the flow of any ODE.** They reverse orientation at some tokens, which no ODE flow on the same space can do. M4 shows no reversal in 6,144 samples.
6. **No ODE block makes the generative flow clearly easier to integrate** than native SwiGLU.

## Registered readings

Both blind reviewers recomputed the readings up to 2B and agree. Claude recomputed 3.1 to 3.3 from the raw rows.

| Reading | Result |
|---|---|
| **H1**, flows near the identity (median update below 0.1 in at least 20 of 24 flows) | W3 and T: yes, 24 of 24. K1, R1, W1, W2, T2: no, 0 of 24 |
| **H2**, ISRU in its linear regime | No for every model. The relative deviation of q(y) from y is 0.400 to 0.514, and the limit is 0.1 |
| **C**, finer solve at inference | K1: large change. W3: below 1%, no FID measured |
| **Amendment 1**, M4 from 4 to 16 steps | Solver-consistent: velocity 0.781% (limit 5%), FID10k −0.555 (limit 1.0) |
| **2A**, M4's hidden flow | Active, 24 of 24. Numerically reversible at 64 steps |
| **2B**, generative flow against native | No clear difference for K1, W3, T, G2 and M4 |
| **3.1**, is solver consistency generic? | Generic. K1 0.269%, M4 0.606% (K1 must be at most twice M4) |
| **3.2**, did M4's activity grow with training? | Yes. 0.354 to 0.936, a factor of 2.646 (limit 1.5) |
| **3.3**, is contraction specific to M4? | Not specific. K1 −21.307, M4 −9.854 (K1 must be below half of M4) |

## Measurements

**Update size** ‖P q(y)‖/‖y‖ (‖P y‖/‖y‖ for R1, T and T2), median over flows at the last measured epoch. [Table](flow.csv)

| K1 | R1 | W1 | W2 | T2 (epoch 120) | W3 | T |
|---:|---:|---:|---:|---:|---:|---:|
| 0.916 | 1.481 | 0.678 | 0.485 | 0.698 | 0.015 | 0.025 |

**K1's P**, median over 24 operators. [Table](operators.csv)

| | Initialization | Epoch 160 |
|---|---:|---:|
| Spectral norm | 1.152 | 3.090 |
| Stable rank | 301.378 | 69.196 |
| Largest real part of an eigenvalue | 0.574 | 1.275 |
| Fraction of eigenvalues with positive real part | 0.500 | 0.485 |
| Symmetric fraction | 0.500 | 0.504 |

P grows and its spectrum concentrates. The last two rows stay at their random-matrix values, so they show no preference for contraction, expansion or rotation. R1 reaches similar statistics, but the learned changes of the two P are nearly orthogonal (median cosine 0.076). Without a replicate this is not evidence that q caused it.

**Finer hidden solve at inference**, relative velocity change. K1 and W3 are compared with their own one-step output, M4 with its trained four steps. [Euler and RK4](consistency.csv) · [float32](consistency-fp32.csv) · [midpoint](midpoint-consistency.csv)

| Float32 | Euler 2 | Euler 8 | RK4 8 |
|---|---:|---:|---:|
| K1 | 21.099% | 37.474% | 43.284% |
| W3 | 0.027% | 0.046% | 0.052% |

| M4 | Midpoint 2 | Midpoint 4 | Midpoint 8 | Midpoint 16 | RK4 8 |
|---|---:|---:|---:|---:|---:|
| Velocity change (float32) | 3.588% | 0 | 0.628% | 0.781% | 0.832% |
| FID10k (bf16) | 34.836 | 28.788 | 28.333 | 28.233 | not measured |

K1's FID10k goes from 29.174 to 358.237 with eight Euler steps. In bf16 W3 changes by about 0.7%, which is a rounding floor.

**M4's hidden flow**, median over 24 flows (range). [Table](m4-flow.csv)

| Quantity | Value |
|---|---:|
| Displacement ‖F(y) − y‖/‖y‖ | 0.927 (0.598 to 1.448) |
| Displacement over path length | 0.973 (0.954 to 0.990) |
| Integrated divergence | −10.106 (−26.817 to 4.793), negative in 23 of 24 |
| Round-trip error at 4 / 16 / 64 steps | 4.287e−3 / 6.732e−5 / 1.052e−6 |

**Generative flow**, FID10k by number of Heun steps. D(N) = FID10k(N) − FID10k(50) within a model. [FID10k](generative-fid.csv) · [trajectories](generative-trajectory.csv)

| Model | 5 | 10 | 20 | 50 | D(10) − native | D(20) − native |
|---|---:|---:|---:|---:|---:|---:|
| Native | 55.194 | 36.612 | 28.241 | 25.558 | | |
| K1 | 56.899 | 39.839 | 31.208 | 29.079 | −0.294 | −0.553 |
| W3 | 57.602 | 37.966 | 28.716 | 26.486 | +0.426 | −0.453 |
| T | 56.786 | 37.643 | 28.563 | 26.832 | −0.244 | −0.953 |
| G2 | 54.395 | 36.730 | 28.649 | 26.259 | −0.583 | −0.293 |
| M4 | 56.541 | 39.326 | 30.573 | 28.788 | −0.517 | −0.898 |

**Controls of Amendment 3**, median over 24 flows (range), on the inputs each model's own forward pass gives. [Table](controls.csv)

| Relative change of the flow output | Midpoint, 4 to 16 steps | One Euler step to RK4 8 |
|---|---:|---:|
| K1, epoch 160 | 0.269% (0.136 to 0.834) | 19.914% (11.585 to 36.740) |
| M4, epoch 160 | 0.606% (0.264 to 3.109) | 33.546% (19.025 to 77.719) |
| Their common P at epoch 0 (K1 inputs) | 0.061% (0.044 to 0.084) | 7.020% (5.828 to 8.608) |

| | Epoch 0 | Epoch 160 |
|---|---:|---:|
| Update size, K1 / R1 / W3 | 0.350 / 0.576 / 0.008 | 0.918 / 1.486 / 0.015 |
| Displacement, M4 | 0.354 | 0.936 |
| log\|det J\| of the map, K1 | −0.215 | −21.307 (−42.261 to −4.859) |
| log\|det J\|, M4 | −0.015 | −9.854 (−27.207 to 5.128) |
| log\|det J\|, R1 | −0.387 | −33.695 (−89.978 to −1.547) |
| Tokens with a negative determinant, K1 / M4 / R1 | 0 / 0 / 0 | 1,436 / 0 / 256 of 6,144 |

- Update sizes and displacements in this table pool the tokens over the five times. The tables above take the median over the times first, so the same quantity differs slightly (K1 0.916 against 0.918, M4 0.927 against 0.936).
- K1's negative determinants lie in 12 of the 24 flows (16 to 215 of 256 tokens each). R1's 256 are one linear flow, whose determinant is the same at every token.

## What the data do not show

- **That contraction or activity is caused by ISRU or by the solver.** Both grow with training in K1, R1 and M4. K1 and R1 contract more, but one step and four steps are different maps.
- **What K1's orientation reversals do to its output.** They have no registered reading and no FID attached. At epoch 0 no token is reversed in any of the three models.
- **That reversibility is special.** A smooth ODE is reversible under a fine enough solve. At M4's own four steps the largest error is 17.2%.
- **That ISRU is nearly linear or strongly nonlinear for a typical entry.** H2 is energy-weighted: the median |y| is about 0.25, where q changes it by about 3%, and large entries carry the deviation.
- **That the models' generative flows are equally smooth.** The Jacobian norm is about 1,247 for every model because −I/(1 − t) dominates it.
- **Differences smaller than FID10k noise**, which is unmeasured.
- **A quality gain.** M4 is 3.377 FID50k behind native SwiGLU.

## Consequences for earlier statements

- **The W3 twin is weak evidence about ISRU.** Removing the response from a flow that moves its input by 1.5% could hardly matter. The evidence rests on R1 (width 1200, to epoch 160) and T2 (width 2048, epoch-100 screen).
- **W3 is a width result.** It behaves as an ungated SiLU MLP of width 3071, so its 71% of the K1 gap is not credited to an ODE. Why p stayed small is not established. It starts within ±0.018.
- Two sentences Claude told the user were too broad: "the network does not use its ODE as dynamics" (true of K1 only) and "a real ODE depends on training through a solver" (the consistency is generic, reading 3.1).
- Report4 was corrected on 2 December ([review](../../../handoffs/20261202-report4-insight/REVIEW.md)).

## Limits and checks

- One seed, one input set, descriptive statistics. The reviewers worked in the shared checkout, so their blindness was instructed and not enforced.
- The float32 controls ran on other card types than the bf16 runs. The bf16 denominators were therefore checked to 1% instead of exactly (largest difference 0.504%).
- `verify_export.py` passes: 61 checkpoint identities, 1,356 operator rows, 2,160 flow rows and 780 paired solver rows. One-step Euler equals the stored model elementwise in both precisions. The three figures were compared with the tables on 2 December and agree: [operators](figures/operators.png), [update size](figures/flow.png) and [finer solve](figures/consistency.png), which shows bf16, so W3's 0.7% there is the rounding floor.
