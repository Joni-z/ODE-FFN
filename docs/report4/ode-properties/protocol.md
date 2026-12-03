# Properties of the hidden ODE: experiments behind the derivations

Registered 2 December 2026, before any measurement below. [Derivations](derivations.md) P1 to P7 state what is proved. Each experiment tests one consequence and has a reading fixed now. Engineering by Codex workers, reading by Claude.

Question: **what does a hidden ODE add to an FFN, and when is the trained block really an ODE?**

## Map from proposition to experiment

| Proposition | Claim tested | Experiment | Compute |
|---|---|---|---|
| P1 | Linear flows are free parameters at inference | E1 collapse R1, T, T2 | Torch, existing checkpoints |
| P1, P7 | Does the operator change what training finds? | Training run N1 (plan, Addendum 6) | Torch, one run |
| P2 | Is the trained ISRU flow effectively linear? | E2 best linear replacement | Torch, existing checkpoints |
| P3 | Is the trained block an ODE flow, and when does it stop being one? | E3 fold scan over epochs | Torch, existing checkpoints |
| P4 | Does volume change matter, and does removing diag(P) stop it? | E4 diagonal interventions | Torch, existing checkpoints |
| P5 | How does hidden solver accuracy scale? | E5 order and norm scan | Torch, existing checkpoints |
| P3, P5 | Does training through more steps give a true ODE? | S1 solver ladder, Ring8 and Product16 | Mac mini, seed 0 |
| evaluation | How noisy is FID10k? | E6 block noise | Torch |

Shared rules: existing CelebA128 epoch-160 EMA checkpoints, model seed 0, single-branch Heun50, uncompiled, eager. Flow inputs are the Part B bank of the [ODE insight protocol](../ode-insight/protocol.md). Nothing is trained in E1 to E6. Models are named as there.

## E1. Collapse

Collapse R1, T and T2 (epoch 160; T2 epoch 120) to ungated MLPs by P1.

- Report the largest relative difference between the collapsed and the original velocity over the Part B inputs in float32, FID10k of both, and FFN parameters and FLOPs per token of both.
- Reading. *Absorbed:* the velocity difference is below 1e−4 and FID10k agrees within 0.1. Otherwise there is a bug to find, because P1 is exact.

## E2. Best linear replacement

For K1 and M4 (epoch 160), fit for each of the 24 flows the least-squares linear map A* from its input tokens to its output tokens. Fit on images 0 to 1023 of the bank and test on images 1024 to 2047, pooled over the five times.

- Report the test residual ‖F(y) − A* y‖/‖F(y)‖ (pooled, per flow), and the same residual for I + P.
- Replace all 24 flows by A* (an ungated MLP of width 1200) and report the velocity change on the test inputs and FID10k of the replacement and of the original model, same noise.
- Reading per model. *Effectively linear:* pooled velocity change at most 5% and FID10k at most 1.0 above the original. *Uses its nonlinearity:* FID10k at least 5.0 above the original. Otherwise *unclear*.

## E3. Folds

By P3, a negative determinant at a real token proves the block is not an ODE flow. Measure the sign of `det DF` at 256 tokens per flow, with the token selection and seed of Amendment 3 control 3, for K1, W1 and W2 at epochs 0, 20, 40, 60, 80, 100, 120, 140 and 160, and for M4 at the same epochs. For W2 use the matrix determinant lemma, `det(I + U Vᵀ D) = det(I_r + Vᵀ D U)`.

- Report per model and epoch: flows with at least one fold, folded tokens over all tokens, and `h‖P‖` per flow.
- Check, no reading needed: every flow with `h‖P‖ < 1` (Euler) has no negative determinant. A violation is a bug, because it contradicts P3.
- Reading. *Folds grow with training* in a model if the number of folded flows at epoch 160 is larger than at epoch 0 and is at least 3. *The solver prevents folds* if M4 has none at any epoch while K1 has some at epoch 160.
- Report the smallest `h‖P‖` at which a fold appears, as description.

## E4. Volume and the diagonal

By P4 the exact flow preserves volume when diag(P) = 0, so the diagonal is the first thing to remove.

- For M4 and K1 (epoch 160) remove diag(P) from every operator at inference, and separately keep only diag(P). Report the velocity change against the original on the Part B inputs, the median log|det| per flow, and FID10k.
- Check, no reading needed: with diag(P) removed, the median log|det| of the M4 flows is within 1.0 of 0, up to the solver's discretization.
- Reading, for the removal of diag(P). *Volume change matters:* FID10k at least 5.0 above the original. *It does not:* at most 1.0 above. Otherwise *unclear*.

## E5. Solver order and the norm of P

For K1 and M4 (epochs 0 and 160), flow-level relative L2 error of Euler, midpoint and RK4 with N ∈ {1, 2, 4, 8, 16, 32} against RK4 with 128 steps, in float64.

- Fit the order p of each method from the steps where the error is above 1e−10, per flow, and report the median.
- Report the slope of log error against log ‖P‖ at midpoint N = 4 across the flows of both epochs.
- Reading. *Classical:* the median fitted orders are within 0.3 of 1, 2 and 4. Otherwise *not classical*, and the description says which method fails and where.

## E6. FID10k noise, without a new seed

FID10k of native SwiGLU and M4 on five disjoint blocks of 10,000 samples from one 50,000-sample stream of the existing sampling seed (0), with the same reference.

- Report the mean and standard deviation over the five blocks.
- No reading. A difference smaller than twice the standard deviation is described as not resolved. The blocks share one seed stream and do not measure variation between seeds.

## S1. Solver ladder (synthetic)

Ring8 and Product16 at the project's synthetic recipe (width 64, batch 512, AdamW 3e-4, 20,000 updates, seed 0). Cells: the existing state-flow model trained with Euler 1, midpoint 1, 2, 4 and 8 steps. Evaluate checkpoints 16k, 18k and 20k.

- At inference, solve each trained model with N ∈ {1, 2, 4, 8, 16, 32} midpoint steps (Euler for the Euler cell), sampled as in the equal-compute protocol. Report median SW2 over the three checkpoints as a train-by-inference matrix, plus ‖P‖, `h‖P‖` and the fold fraction at 1,024 states.
- Reading per cell. *Solver-consistent:* the median SW2 at N = 32 is within 10% of the median at the training step count, and no flow folds. *Trained to one map:* SW2 at N = 32 is at least 25% worse. Otherwise *partial*.
- Prediction. The Euler-1 and midpoint-1 cells are trained to one map, and the 4 and 8 cells are solver-consistent. The prediction is reported whether or not it holds.

## Limits

One seed, EMA weights, one dataset for E1 to E6. E1, E3, E4 and E6 test exact statements or their consequences. E2, E5 and S1 are empirical and can fail. A null result is reported with the same weight.

## Clarification, 2 December, before any measurement of E3 or S1

No threshold changes. The worker for S1 asked two questions, and answering them exposed a gap in how folds of multi-step maps are counted.

- **Folds are counted per step.** The sign of the determinant of a multi-step map is the product over its steps, so two reversed steps cancel. A negative determinant in any single step already proves that the whole map is not an ODE flow ([derivations.md](derivations.md), P3, composition). E3 (M4) and S1 therefore record, per flow, the number of tokens with a negative determinant in at least one step, and separately the sign of the full map. "Fold" in the readings means at least one negative step. A zero determinant without a negative one is not detected by this count. The M4 figure of Amendment 3 (no reversal in 6,144 samples) is the sign of the full map only and does not count steps.
- **S1 weights and banks.** The synthetic trainer saves live weights only, so S1 uses those, without EMA. The primary score is the pooled SW2 on the eight confirmation banks of the equal-compute protocol.
- **S1 states.** For each checkpoint and inference depth: the first 128 sources of each of the eight banks, with source i taken just before outer Heun step i (i = 0 to 127). That gives 1,024 inputs per hidden flow, spread over the generative time.
- **S1 fold reading.** It uses the trained solver and step count, at states from trajectories sampled with that same step count, at all three checkpoints. "No flow folds" means no negative step determinant in any of them. The other depths are described and do not enter the reading.
- **P5 and reading 3.1.** The proof check showed that the sentence "consistency is a property of the discretization and not of training" was too strong. The derivations and the ODE insight page were reworded. No reading changed.

## E2 fit convention, 2 December, before any E2 fit

The worker for E2 asked, because flow 1 receives a width-1200 image of 768 coordinates, so a full-rank fit on rounded tokens would fit rounding noise. No threshold changes.

- Native strict-float32 tokens from the original model; accumulation and solve in float64; no intercept; all tokens of the fit half.
- **Flow 1:** minimum-norm map on the column space of `W_in`, taken from `W_in` itself. Outside it A* is zero, which does not change the collapsed network.
- **Flow 2:** minimum-norm least squares on the full space, with a relative singular value cutoff of 1e-6 on the token matrix. Cutoffs 1e-5 and 1e-7 are reported as a sensitivity check. The reading uses 1e-6.
- All 24 flows are fitted on native inputs and replaced together. Velocity change in strict float32; FID10k of the original and the replacement in bf16 with the same noise stream.
- The residual of `I + P` is reported on the same test tokens. For M4 the small-input linearization `(I + P/4 + P²/32)⁴` is reported as well, because `I + P` is not its linearization.

## Addition, 3 December, after S1 and before any E3 result was read

P8 in [derivations.md](derivations.md) explains the S1 folds and makes two predictions for E3. They do not change any reading.

- M4 has few or no negative steps at any epoch, because the midpoint polynomial has no real root when the response is frozen. Its refreshed response could still produce some.
- In K1, W1 and W2 the folded tokens have an odd number of real eigenvalues of `PD(y)` below −1. This is an identity (if −1 is not an eigenvalue), so it tests the code and not the theory. If it is evaluated, it uses a sample of 32 tokens per flow.

## E7 and S2, 3 December: is the hidden operator a learning-rate amplifier?

Registered after the epoch-100 screens of Addendum 7 and N1i-4x's FIDs to epoch 140 were seen, and before any measurement below. What was seen: at epoch 100 the MLP with a 2 times larger FFN learning rate matches R1 (36.841 against 37.119).

### E7. Effective step size (existing checkpoints with optimizer state, no training kept)

**E7a, κ of P9.** R1 at every saved milestone. G is the gradient with respect to the effective weights `V_in = (I + P₁) W_in` and `V_out = W_out (I + P₂)`, from the collapsed model, on 8 fixed training batches of 256. Report κ per block, side and batch.

- Reading. *Amplification of the predicted kind:* the median κ over blocks, sides, batches and milestones is between 1.5 and 3.0. The range was chosen knowing that a factor of 2 matches R1 at epoch 100, so it is a consistency check and not a blind prediction. *Larger* or *smaller* otherwise.

**E7b, function-space step.** For every model with a full checkpoint (native, K1, K8, R1, R4, W1, W2, W3, T, T2, M4, N1, N1i, N1i-2x, N1i-4x) at epochs 20, 60, 100 and 160 where it exists: restore model and optimizer, run 8 recipe updates on one fixed stream of batches, times and noise that is the same for all models, and discard them. For every block measure `u = ‖FFN_after(x) − FFN_before(x)‖ / ‖FFN_before(x)‖` on fixed inputs x, taken from the model before the updates, after 1 and after 8 updates. This does not depend on how the block is parameterized.

- Reading 1. *R1 moves faster than N1:* the median u (8 updates, over blocks) of R1 is at least 1.5 times that of N1 at epochs 20, 60 and 100 each.
- Reading 2. *The step size orders the ungated width-1200 arms:* over N1, N1i, N1i-2x, N1i-4x, R1 and K1 the Spearman correlation between the median u at epoch 60 and FID50k at epoch 100 is at most −0.7. Six points, one seed. This is a description of these arms and not a law.

### S2. Does the synthetic ranking survive a learning-rate grid?

Ring8 and Product16, width 64, batch 512, 20,000 updates, seed 0, AdamW with base 3e-4 times 0.5, 1, 2, 4 and 8. Cells: plain MLP (the block without operators), linear flow `(I + P) y`, ISRU with one Euler step, ISRU with four midpoint steps, and SwiGLU at width 64. All five use AdamW here, also SwiGLU, whose registered configuration uses Muon. That is 50 trainings.

- Evaluation: median pooled SW2 over the 16k, 18k and 20k checkpoints at the trained solver. The learning rate of each cell is chosen on the selection stream and every reported comparison uses the confirmation stream.
- Let O be the better of the two ISRU cells and C the best of the plain MLP, the linear flow and SwiGLU, each at its own chosen learning rate.
- Reading per task. *The ODE lead survives tuning:* O ≤ 0.9 C. *No clear lead:* within 10% of C. *Ordinary models lead:* O > 1.1 C. The same comparison at the base rate is reported next to it.
- Also reported: whether a larger learning rate produces folds, for the Euler cells.

Limits: one seed per cell. Choosing the rate on 5 values is a coarse grid. The earlier equal-compute and ladder results stay valid as results at their own learning rate.

## E7 conventions, 3 December, before any E7 measurement

The worker for E7 asked which inputs and which precision to use. No reading or threshold changes.

- **Readout bank (E7b).** The first 256 images of the Part B bank at all five times, with the bank's noise. They are not used in the updates, because the change on just-trained samples would be larger. Each block's inputs are captured once, before any update. Strict float32, squared norms pooled in float64 over tokens and times; u is also reported per time.
- **Update stream (E7a and E7b).** Eight fixed batches of 256 training images with the recipe's times and noise, the same for every model, excluding the readout images. Indices and hashes are recorded.
- **E7a.** Live R1 weights, not EMA, at the eight saved milestones. Effective weights are formed in float64 and stored in float32. Strict float32 gradients of the recipe's loss, float64 sums.
- **E7b.** The updates use the recipe's bf16 autocast with each model's restored AdamW state and parameter groups. The live model is measured.

## S2 conventions, 3 December, before any S2 training

The worker for S2 pointed out that the synthetic block has no `W_in` and `W_out`: it is `F₂(SiLU(F₁(x)))` with 64 × 64 operators only. This changes what two cells mean and shows a gap.

- **Plain MLP.** `W₂ SiLU(W₁ x)`, both 64 × 64, trainable, no biases, initialized by copying the seed-0 draws of `P₁` and `P₂` (the default `nn.Linear` initialization).
- **Linear flow.** `(I + P₂) SiLU((I + P₁) x)` with the same draws. With `V = I + P`, the gradients of P and V are equal and the recipe has no weight decay, so this cell follows the same trajectory as a plain MLP initialized at `I + P` (up to rounding). It differs from the plain MLP by initialization only. There is no extra factor, so **P9 does not apply to these cells**, nor to the ISRU cells of S1 and S2.
- **The learning-rate factor multiplies every parameter group**, including the auxiliary group of the pinned optimizer, which has its own fixed 3e-4.
- **Folds** are counted for both one-step cells, linear and ISRU. The linear map has one constant sign per flow.

**Added pair, which does test P9 on synthetic data.** The shell of the CelebA blocks at width 64: `S-N1 = W_out SiLU(W_in x)` and `S-R1 = W_out (I + P₂) SiLU((I + P₁) W_in x)`, no biases, all matrices 64 × 64, `W_in` and `W_out` Xavier-uniform and shared between the two cells, P with the default initialization. Same five factors, tasks, recipe, evaluation and selection rule: 20 more trainings, 70 in total.

Readings per task for the pair, on the confirmation stream, fixed now:
- *Replicates the CelebA pattern:* at factor 1, S-R1 ≤ 0.9 S-N1.
- *Learning rate explains it:* at factor 1 it replicates, and at each cell's own chosen factor S-N1 is at most 1.1 times S-R1.
- *The operator helps beyond the learning rate:* at their own chosen factors S-R1 ≤ 0.9 S-N1.
- Otherwise *unclear*. The pair does not enter O or C of the first S2 reading.

## E7 revised, 3 December, before any E7 measurement

The adversarial check of P9 showed that two readings above would come out positive for trivial reasons. They are replaced. Nothing was measured. The conventions for the readout bank, the update stream and the precision stay.

**Reason.** κ of untrained random weights with a white-noise gradient is 2.38 to 2.53, inside the registered range 1.5 to 3.0. The correlation of E7b was driven by the learning-rate sweep in four of its six arms, whose FID order had been seen. R1 against N1 also differs in initialization.

**E7a (replaces the range).** Report κ and, with the same weights, κ₀ for a Gaussian random G of the same shape (median over 20 draws). Reading: *the gradient adds to the geometry* if the median of κ/κ₀ over blocks, sides, batches and milestones is at least 1.25 or at most 0.8. Otherwise *κ is not distinguishable from geometry*, and it is reported as such.

**E7b (description only).** The table of u stays as registered. R1 is compared with N1i (same initial function) and with N1. There is no correlation reading.

**E7c, paired same-checkpoint control.** From R1's live weights at epochs 20, 60, 100 and 160:
- *F:* keep the factors `P₁`, `P₂` and continue with fresh AdamW state (zero moments, bias correction restarted) at the recipe rate.
- *D1, D2, D4:* collapse R1 exactly into the plain MLP, with fresh AdamW state, and with the FFN learning rate multiplied by 1, 2 and 4.
- All four start at the same function and see the same fixed stream of 50 updates. The optimizer state is fresh in all of them, and the other parameters of the model are treated the same way.
- Measure u after 1, 8 and 50 updates on the readout bank (median over blocks), and the recipe loss on a fixed held-out set of 1,024 images with fixed times and noise before and after the 50 updates.

Readings:
- *The factors enlarge the step:* the ratio `u(F)/u(D1)` after 8 updates is at least 1.5 at each of the four epochs. The geometry alone suggests about 2.3 for a random first step. The check also shows that noisy AdamW can bring it close to 1, so this can fail.
- *Equivalent rate:* the multiplier m at which the plain MLP has the same u as F, by interpolating log u against log m between D1, D2 and D4. If F lies outside the range, say so. Report the median over epochs.
- *The larger step is a faster descent:* the held-out loss decrease of F is at least 1.25 times that of D1 at three or four of the four epochs. *The extra step does not help:* below 1.0 at three or four epochs. Otherwise *unclear*.

A result in which the factors enlarge the step but D2 or D4 gives the same or a larger loss decrease supports the reading "R1's gain is a learning-rate effect". E7c restarts the optimizer, so it describes these paired restarts and not the original training run.

## S2b, 3 December: lower factors, registered after S2

Nine of the 14 chosen factors of S2 are the lowest one, so the grid is extended downwards: factors 0.0625, 0.125 and 0.25 for all seven cells and both tasks, 42 trainings. Everything else is as in S2, and the choices are made again on the selection stream over all eight factors.

- The O/C reading and its thresholds are applied again to the full grid.
- **Prediction of the amplifier view.** The factors enlarge the step, so S-R1 reaches its best result at a lower learning rate than S-N1. *Supported:* on both tasks the factor chosen for S-R1 is at most half of that chosen for S-N1. *Contradicted:* it is larger on either task. Otherwise *unclear*. What was seen before this registration: on Product16 S2 chose ×2 for S-R1 and ×4 for S-N1, which fits, and on Ring8 both chose the edge 0.5, which says nothing.
- If the best factor of any cell is still the lowest one (0.0625), the grid is reported as still truncated and is not extended again.

## E3b, 3 December: folds and norms of K1-4x

Registered after K1-4x's epoch-100 FID was seen and before its operators were measured. It is the measurement that Addendum 9 announces.

- Fold scan of E3 (256 tokens for each of the 24 flows, same positions, per-step sign) and operator norms for K1-4x at epochs 20, 40, 60, 80 and 100, with K1's existing rows as the reference.
- **Prediction:** a larger FFN learning rate makes the operators larger and the maps fold earlier and more. *Supported:* the median ‖P‖ and the number of folded tokens of K1-4x are both larger than K1's at epoch 100 (K1: 228 tokens in 3 flows). *Contradicted:* either is smaller. Otherwise *unclear*. This describes K1-4x and does not enter any FID reading.

