# What do the trained ODE blocks actually do? P, the hidden flow and the generative flow

Registered 2 December 2026, before any of the measurements below. Engineering by Codex; reading by Claude. This is a descriptive study of existing checkpoints: nothing is trained and no architecture is selected.

## Why

On CelebA128 the ISRU response contributes nothing measurable at widths 1200, 2048 and 3071 (R1 and both twins), more accurate hidden solves do not help (K8, RK4, Gexp), and at matched width the ODE block behaves like an ordinary FFN. These are outcome measurements. This study looks inside the trained blocks to explain them, and asks whether the ODE blocks change the generative flow itself.

## Part 1: the operator P and the hidden flow (CelebA, Torch, existing checkpoints)

Models: K1 (dense P, width 1200), R1 (dense P, linear flow, 1200), W1 (one shared dense P, 1536), W2 (P = U Vᵀ, rank 192, 2048), W3 (diagonal p, 3071), the W3 twin (diagonal, linear flow) and the W2 twin (U Vᵀ, linear flow). Weights: the EMA 0.9999 model that the FIDs used, at initialization (or the earliest record) and at every saved milestone (20 to 160).

**A. Properties of P**, per block and flow:
- spectral norm, Frobenius norm, stable rank, entropy effective rank (dense and low-rank operators);
- eigenvalues: spectral radius, largest real part, fraction with positive real part (for U Vᵀ, the nonzero eigenvalues of Vᵀ U);
- symmetric fraction ‖(P + Pᵀ)/2‖²_F / ‖P‖²_F;
- relative change from initialization ‖P_t − P_0‖_F / ‖P_0‖_F;
- for diagonal p: mean, standard deviation, quantiles and the fraction with |p| < 0.05;
- K1 against R1 (same initialization, with and without q): how differently P develops.

**B. The hidden flow on real inputs.** 2,048 CelebA training images, flow-matching inputs at t ∈ {0.1, 0.3, 0.5, 0.7, 0.9} built with the training recipe (noise scale 0.5), fixed seed, at epochs 100 and 160. For each block and flow, with y the flow's input:
- update size r = ‖P q(y)‖ / ‖y‖ per token (median and 90th percentile); for the linear twins and R1, ‖P y‖ / ‖y‖;
- nonlinearity use: median |y|, the fraction of entries with |y| > 1, and ‖q(y) − y‖ / ‖y‖.

**C. Is the learned P a meaningful ODE?** For K1 and W3 at epoch 160, replace each one-step flow at inference by K Euler substeps of y′ = P q(y) (K = 2, 4, 8) and by RK4 with 8 steps, without retraining. Report the relative change of each FFN output and of the network's velocity prediction on the Part B inputs, and FID10k for K1 with K = 1 against K = 8 (same sampler, seed and reference).

**Readings, fixed now:**
- **H1, near-identity flows:** if the median r is below 0.1 in at least 20 of the 24 flows at epoch 160, the flows are close to the identity and the block acts as W_out SiLU(W_in x). This would explain why removing the response does nothing.
- **H2, linear regime:** if fewer than 10% of entries have |y| > 1 and ‖q(y) − y‖/‖y‖ is below 0.1, q works as the identity on real inputs.
- **C:** a small output change (below 1% relative) with no FID change means the trained block is insensitive to how its ODE is solved; a large change means the network relies on the specific one-step map, not on an ODE.

## Part 2: the generative flow (after Part 1)

Native SwiGLU, K1, W3, the W3 twin and G2 at epoch 160:
- FID10k against the number of Heun steps (5, 10, 20, 50): is the ODE-block flow easier to integrate?
- along sampling trajectories: straightness (displacement over path length), curvature, and the norm of the velocity Jacobian (Hutchinson estimate).
- Ring8 (Mac mini): the same trajectory metrics for the five sharing-study models at their late checkpoints.

Part 2 is registered here and briefed separately once Part 1 is reviewed.

## Limits

One seed per model; descriptive statistics on one input set; FID10k is noisier than the FID50k used elsewhere and is only compared within this study.

## Amendment 1, 2 December, written after the Part 1 results were seen

Part C covered K1 and W3 only. K1 was trained with a one-step map, so its sensitivity to a finer solve says nothing about a model trained through a solver. The fair subject exists: the CelebA model trained with four midpoint steps (FID50k 27.681 at epoch 160). Its record has one other point, two midpoint steps at inference, which raises FID50k to 33.741.

**Added measurement.** For the four-step midpoint model at epoch 160, uncompiled, on the Part B inputs: 2, 4, 8 and 16 midpoint steps and RK4 with 8 steps. Report the relative velocity change against 4 steps in float32, and FID10k at 2, 4, 8 and 16 steps in the precision used for K1.

**Readings, fixed before this measurement:**
- *Solver-consistent:* the pooled velocity change from 4 to 16 steps is at most 5% and FID10k at 16 steps is within 1.0 of FID10k at 4 steps.
- *Not solver-consistent:* FID10k at 16 steps is higher than at 4 steps by 5.0 or more.
- Otherwise *partial*.

## Amendment 2, 2 December: Part 2 made concrete, before any of it is measured

Written after Part 1 and Amendment 1 were seen. The four-step midpoint model (called M4) joins Part 2, because it is the only CelebA block so far shown to be solver-consistent.

### 2A. The hidden flow of M4

On the Part B inputs at epoch 160, per block and flow:
- operator statistics as in Part A, at every saved milestone;
- displacement ‖F(y) − y‖/‖y‖, and displacement over path length inside the flow (1 means a straight path);
- ISRU use as in Part B;
- divergence along the path, trace(P diag(q′(y))), integrated over unit time: negative contracts volume, positive expands it;
- round trip: integrate forward, then backward from the result, with 4, 16 and 64 midpoint steps in float64, on 256 tokens. Report the relative error.

Readings:
- *Active:* median displacement at least 0.1 in at least 20 of 24 flows. If M4 is not active, the solver consistency of Amendment 1 is trivial, as for W3.
- *Numerically reversible:* median round-trip error at 64 steps below 1e−3, and decreasing from 4 to 16 to 64 steps.

### 2B. The generative flow

Models at epoch 160: native SwiGLU, K1, W3, the W3 twin, G2 and M4.
- FID10k at 5, 10, 20 and 50 Heun steps, uncompiled bf16, same noise, seed and reference, one GPU type for all.
- Let D(N) = FID10k(N) − FID10k(50) within a model. This removes differences in final quality.
- Along 50-step trajectories of 512 samples: displacement over path length, mean turning of the velocity between steps, and a Hutchinson estimate of the Frobenius norm of the velocity Jacobian. Descriptive only.

Readings, each model X against native:
- *Easier to integrate:* D_X(10) ≤ D_native(10) − 1.0 and D_X(20) < D_native(20).
- *Harder to integrate:* D_X(10) ≥ D_native(10) + 1.0 and D_X(20) > D_native(20).
- Otherwise *no clear difference*.

Five comparisons are made, with one seed, and FID10k is noisy. One positive reading among five is a lead to confirm with FID50k, not a result.

The Ring8 trajectory metrics stay registered and are briefed separately.

## Amendment 3, 2 December: the controls that the blind review found missing

Registered before any of them is measured. Float32, uncompiled, Part B inputs, epoch 160 unless stated. Each flow is evaluated on the inputs y it receives in its own model's normal forward pass, so changes do not propagate between blocks.

1. **Is solver consistency generic?** For K1's trained P, M4's trained P and their common epoch-0 P: the relative change of the flow output from 4 to 16 midpoint steps, and from one Euler step to RK4 with 8 steps.
   - *Generic:* K1's median over 24 flows (4 to 16 steps) is at most twice M4's. Then M4's consistency says only that four midpoint steps resolve such a P.
   - *Specific to the solver-trained model:* K1's median is at least five times M4's.
   - Otherwise *unclear*.
2. **What is learned?** Displacement at epoch 0 for M4 and update size at epoch 0 for K1, R1 and W3, on the same inputs.
   - *M4's activity grew with training:* its epoch-160 median displacement is at least 1.5 times its epoch-0 value.
3. **Is contraction specific?** The log-determinant of each flow's map on the same 256 tokens for K1 (one Euler step), R1 (linear) and M4 (four midpoint steps), at epochs 0 and 160.
   - *Not specific:* K1's median at epoch 160 is at most half of M4's, both being negative (more negative than half).
   - *Specific:* K1's median is above a tenth of M4's, or positive.
   - Otherwise *unclear*.

FID10k noise is not part of this amendment. Measuring it needs further sampling seeds, which the project rule on seeds may not allow, so the user decides.

### Clarification to Amendment 3, 2 December, before any of it is measured

The worker asked how to handle two points that the amendment left open. No reading or threshold changes.

- **Control 1.** The change is the Part C pooled relative L2, per flow. Trained P are evaluated on their own model's epoch-160 inputs. The epoch-0 P is evaluated on the inputs of the epoch-0 K1 and of the epoch-0 M4, after checking that the two P are identical. It is also evaluated on the epoch-160 inputs of K1 and M4, as description. The epoch-0 rows do not enter the reading.
- **Control 3.** The quantity is log|det J|. A one-step or linear map can have a negative determinant, so the sign is recorded for every token and negative signs are counted per flow. "Median" means the median over the 24 flows of each flow's median over the 256 tokens, as in 2A. Each flow gets its own 256 tokens, 51 or 52 per time, drawn once with seed 20261202. The positions are the same for every model and epoch, and the inputs are those of the model and epoch being measured. (Commit `864d4f4` said "the same positions as in 2A". That was wrong: 2A drew 256 tokens over all 24 flows together, 10 or 11 per flow. Corrected before any measurement.)
- A negative determinant is an orientation reversal, which no exact ODE flow has. Its frequency is reported. It has no registered reading.
