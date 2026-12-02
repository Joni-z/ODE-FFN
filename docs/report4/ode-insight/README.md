# What do the trained ODE blocks do? Part 1: P and the hidden flow

2 December 2026 · [Protocol](protocol.md) · Engineering by Codex ([execution record](execution.md)) · Reading by Claude

**Corrected on 2 December after a blind review by two independent agents** ([section](#blind-review-2-december)). The registered readings stand. Several statements about their meaning were too strong and are changed below.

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
- **What it shows.** As used, with its trained four midpoint steps, M4 computes the solution of its own hidden ODE to about 0.8% in velocity. K1 as used, with one Euler step, is about 43% away from its own. Whether training through the solver causes this is **not shown**: four midpoint steps may resolve any P of this size. An untrained random P with similar norms changes by only 0.13% from 4 to 16 steps in a synthetic check. The missing control is K1's own P under the same solver (Amendment 3). It is not a quality gain either: M4 is 3.377 FID50k behind native SwiGLU (24.304).
- M4's flows are not close to the identity (next section), so this reading is not explained by inactive flows, as W3's is.

## Part 2 (Amendment 2)

M4 is the model trained with four midpoint steps. [Hidden flow](m4-flow.csv) · [FID10k](generative-fid.csv) · [trajectories](generative-trajectory.csv)

### 2A. M4's hidden flow

| Quantity (median over the 24 flows; range) | Value |
|---|---:|
| Displacement ‖F(y) − y‖/‖y‖ | 0.927 (0.598 to 1.448) |
| Displacement over path length | 0.973 (0.954 to 0.990) |
| Integrated divergence | −10.106 (−26.817 to 4.793), negative in 23 of 24 |
| Entries with \|y\| > 1 | 5.1% (1.0% to 26.1%) |
| ‖q(y) − y‖/‖y‖ | 0.440 (0.332 to 0.739) |
| Round-trip error, 4 / 16 / 64 steps (median of 256 tokens) | 4.287e−3 / 6.732e−5 / 1.052e−6 |

- **Registered reading: active.** 24 of 24 flows have a median displacement of at least 0.1. The threshold is low: an untrained dense P already gives a displacement of about 0.42 on synthetic inputs. No epoch-0 measurement exists for M4, so how much of 0.927 is learned is open.
- **Registered reading: numerically reversible.** The error at 64 steps is below 1e−3 and falls with the step count. This is a weak test: a smooth ODE with moderate gain is reversible under a fine enough solve whatever P is. An untrained P does better (3.3e−8 at 64 steps in a synthetic check). At the four steps used in training the median error is 0.429% and the largest is 17.2%, so M4's map as used is not reversible to the registered 1e−3.
- **The flows contract volume.** The trace of P at initialization has a standard deviation of about 0.58 (from the uniform initialization), so a median of −10.106 is unlikely to come from initialization alone. It is small per dimension: −10.106 over 1200 dimensions is about −0.008 each. The eigenvalue counts did not show it. K1 and R1 have no matching measurement, so this is not shown to be specific to solver training.

### 2B. The generative flow

FID10k, uncompiled bf16, all on H100s with the same noise. D(N) = FID10k(N) − FID10k(50) within a model.

| Model | 5 steps | 10 | 20 | 50 | D(10) − native | D(20) − native | Reading |
|---|---:|---:|---:|---:|---:|---:|---|
| Native | 55.194 | 36.612 | 28.241 | 25.558 | | | |
| K1 | 56.899 | 39.839 | 31.208 | 29.079 | −0.294 | −0.553 | no clear difference |
| W3 | 57.602 | 37.966 | 28.716 | 26.486 | +0.426 | −0.453 | no clear difference |
| W3 twin | 56.786 | 37.643 | 28.563 | 26.832 | −0.244 | −0.953 | no clear difference |
| G2 | 54.395 | 36.730 | 28.649 | 26.259 | −0.583 | −0.293 | no clear difference |
| M4 | 56.541 | 39.326 | 30.573 | 28.788 | −0.517 | −0.898 | no clear difference |

- **No clear difference from native SwiGLU** for any model by the registered rule. No arm reaches the 1.0 margin at 10 steps. FID10k noise was not measured, so a difference smaller than that noise could be hidden.
- The sampling trajectories are nearly straight for every model (displacement over path length 0.994) and differ from native by less than 0.04% in straightness.
- The Jacobian norm is about 1,247 for every model. The velocity contains the term −x/(1 − t), which is common to all of them and of about that size, so this metric cannot separate the models. It should not be read as evidence that their smoothness is equal.
- The five-step differences were not part of the rule and are not interpreted.

## Blind review (2 December)

Claude and Antigravity each received the protocol and the raw tables and were told not to read this page. Both recomputed every registered reading and agree with the coordinator on all of them. Reports: [Claude](../../../handoffs/20261202-ode-insight-review/report-claude.md), [Antigravity](../../../handoffs/20261202-ode-insight-review/report-antigravity.md). The instruction was not technically enforced, because both worked in the shared checkout. The coordinator is also a Claude model.

Points both reports make, accepted here:
- **Solver consistency needs a control.** K1's P under 4 and 16 midpoint steps was never measured.
- **Epoch-0 measurements are missing** for update size and displacement. W3's near-identity flows follow from an initialization 64 times smaller in spectral norm than the dense one.
- **H2 is an energy-weighted statement.** A typical entry is nearly linear (median |y| about 0.25, where q changes it by about 3%). The large entries carry the deviation.
- **The generative Jacobian norm cannot separate models.** The term −I/(1 − t) alone gives about 1,307.
- **FID10k noise is unknown.**

One further result, derived by Antigravity and recomputed by Claude: the learned changes of K1's and R1's P are nearly orthogonal (median cosine 0.076, range 0.036 to 0.143), although both start from the same P. There is no replicate, so this is not evidence that q caused it.

## Corrections to earlier statements

1. **The W3 twin is weak evidence about ISRU.** W3's flows change their input by about 1.5%, so removing the response could hardly matter. The earlier statement that the response contributes nothing at width 3071 is true, but it reflects inactive flows. The evidence rests on R1 (width 1200, to epoch 160) and T2 (width 2048, epoch-100 screen).
2. **W3's result is a width result.** W3 behaves as an ungated SiLU MLP of width 3071. Its 71% of the K1 gap should not be credited to an ODE.
3. **Why p stayed small is not established.** A small initialization and a small learning rate are possible reasons, as well as the loss having no use for p.

4. **"The network does not use its ODE as dynamics" was too broad.** Claude said this to the user after the K1 result. It holds for K1, which was trained with one step, and not for the midpoint model.
5. **"Whether the hidden layer is a real ODE depends on training through a solver" was too strong.** Claude said this to the user after Part 2. The data show the difference between M4 and K1 as used, not its cause.

Report4 still carries the earlier wording for items 1 and 2.

## Limits

One seed, one input set, descriptive statistics. The float32 controls ran on other card types than the bf16 runs, so the bf16 denominators were checked to a 1% tolerance instead of exactly (largest difference 0.504%). Claude relaxed that check in round 5 so that the GPU type could be released.

## Checks

`verify_export.py` was rerun by Claude and passes: 61 checkpoint identities, 1,356 operator rows, 2,160 flow rows and 780 paired solver rows. One-step Euler equals the stored model elementwise in both precisions. The figures were not reviewed.
