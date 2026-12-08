# Experiment Plan: where the ODE-FFN gap on CelebA128 comes from

**Revision 3, 30 November 2026.** This one-week version replaces revision 2 of 25 November, which was reviewed by Codex and is kept only in the local archive (`local-archive/workspace/ODE-FFN/refine-logs/`). It follows three user decisions:

- Native SwiGLU is not retrained. The new runs are compared with the existing baseline trajectory.
- The baseline is not continued past epoch 160. The main comparison is at epoch 160, with epoch 100 as a screen.
- The goal is a result that can support an independent-study write-up within one week.

**Main line, 30 November**: the professor's question on sharing and equivariance, registered in [docs/report4/sharing-equivariance/protocol.md](../docs/report4/sharing-equivariance/protocol.md) and run on Mac mini. The CelebA runs below (R1, R4) continue on Torch as the image-scale complement.

**Addendum 1, 30 November**: R1 and R4 are complete ([results](../docs/celeba128-ablation-20261130/README.md#results-at-epoch-160)). The user then asked for three follow-up candidates, implemented by Codex and launched on Torch. They are registered [below](#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3) and were complete on 1 December ([results](../docs/celeba128-width-20261130/README.md#results-at-epoch-160)).

**Addendum 2, 1 December**: W3's response-removed twin, the next control named in the Report4 draft, run as an epoch-100 screen. [Below](#addendum-2-1-december-w3s-response-removed-twin-epoch-100-screen).

**Addendum 3, 1 December**: the twin continues from its epoch-120 checkpoint to 160 to test SwiGLU's gate. [Below](#addendum-3-1-december-continue-the-twin-to-epoch-160-to-test-swiglus-gate).

**Addendum 4, 1 December**: W2's response-removed twin, an epoch-100 screen. [Below](#addendum-4-1-december-w2s-response-removed-twin-epoch-100-screen).

**Addendum 10, 5 December**: K1-4x and R1-4x continued to epoch 160, a registered deviation from their stop rules. [Below](#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation).
**Addendum 9, 3 December**: K1 at the larger FFN learning rate. [Below](#addendum-9-3-december-k1-at-the-larger-ffn-learning-rate-epoch-100-screen).
**Addendum 8, 3 December**: the learning-rate factor on native SwiGLU and on R1. [Below](#addendum-8-3-december-the-same-learning-rate-factor-on-the-gated-baseline-and-on-r1).
**Addendum 7, 3 December**: controls for the N1 result (initialization, learning rate) and the arm N2. [Below](#addendum-7-3-december-why-does-the-linear-operator-help-controls-for-n1-and-n2).
**Addendum 6, 2 December**: the width-1200 shell without its operator (N1), and a conditional arm (N2). [Below](#addendum-6-2-december-the-shell-without-its-operator-n1-and-a-conditional-swiglu-arm-n2).
**Addendum 5, 2 December**: SwiGLU's gate integrated as an ODE, two arms (Euler 2 steps and exact), epoch-100 screen. [Below](#addendum-5-2-december-swiglus-gate-integrated-as-an-ode-epoch-100-screen).

**Deliverable**: the independent-study and Report4 write-up by 6 December 2026.
**Workflow**: Claude plans and reviews. Codex implements in its own worktree through `scripts/codex_task.py` ([handoffs](../handoffs/README.md)). Every formal Torch training launch needs the user's explicit approval.

## Evidence this plan starts from

FID50k on CelebA128, seed 0, EMA 0.9999, Heun50, CFG 0, same reference ([matched FID](../docs/celeba128-wide-20261114/continuation-160/matched-FID.csv), [midpoint results](../docs/report4/celeba128-midpoint/README.md)):

| FFN | Total params | Epoch 100 | Epoch 160 |
|---|---:|---:|---:|
| Native SwiGLU, hidden 2048 | 130,405,632 | 35.918 | 24.304 |
| Four-step midpoint, width 1200 | 130,402,560 | 37.289 | 27.681 |
| ISRU-D K1, width 1200 | 130,402,560 | 37.925 | 27.789 |
| ISRU-D K8, width 1200 | 130,402,560 | 38.136 | 28.083 |

- The three width-1200 ODE FFNs are completely different inside. Yet they sit within 0.847 FID of each other at epoch 100 and 0.402 at epoch 160, and all trail SwiGLU by 3.4–3.8 at epoch 160.
- They share one shell: 768→1200, map, SiLU, map, 1200→768. It differs from SwiGLU in three bundled ways: hidden width (1200 vs 2048), no product of two projections, and two factorized square maps.
- The baseline is still improving at epoch 160. Drops per 20 epochs are 6.442, 3.490 and 1.682, and the training loss keeps falling. Comparisons are therefore at matched epochs, not at convergence.

## Questions and runs

Both new runs train from scratch to epoch 160 with the recipe of the existing trajectories:

- JiT-B/16 on the official CelebA train split at 128 px;
- batch 256, 635 updates per epoch;
- AdamW at 5e-5, five warmup epochs, then a constant LR;
- model seed 0, EMA 0.9999.

FID50k is computed every 20 epochs (20, 40, …, 160) as follows:

- Heun50, CFG 0, the single-branch sampler and torch-fidelity;
- the same reference as before;
- in a Slurm allocation separate from training.

Every multiple of 20 keeps an immutable full checkpoint.

| Run | FFN | Params | Question | Primary contrast |
|---|---|---:|---|---|
| R1 | K1 shell with the ISRU response removed: each map is (I + P)y | 130,402,560 | Q1: does the ODE response matter inside the width-1200 shell? | R1 − K1 |
| R4 | Native SwiGLU with hidden width 1200 | 106,939,776 | Q2: how much of the gap does the narrower width explain? | R4 − baseline |

- R1 has K1's exact initialization. Every initial tensor across all 12 blocks equals K1's.
- R4 has fewer parameters than the baseline. It is a width control, not a parameter-matched model.
- Both runs are controls that remove one thing from an existing model. Neither is a new design.
- **E0 evaluator check**: rescore the existing baseline and K1 epoch-160 EMA checkpoints with the new FID job. Each must land within 0.3 of its record (24.304 and 27.789). A miss stops every comparison until its cause is found.
- **Native-path check**: `--ffn swiglu` must build the same model and give the same loss and gradients as the baseline run's recorded source commit.

## Decision rule, fixed before any new result

The practical margin is m = 1.0 FID. It exceeds the 0.847 spread among the three unrelated ODE operators at epoch 100. With one training seed, a single-epoch score is not enough, so each contrast is judged on the 120, 140 and 160 milestones together:

- **Difference**: |Δ| ≥ m at epoch 160, and Δ has the same sign at 120 and 140.
- **Negligible**: |Δ| < m at 120, 140 and 160.
- **Inconclusive**: anything else, reported as such.

Epoch 100 is a screen only and decides nothing.

How the answers combine:

- **Q1** negligible: the ODE response contributes nothing inside this shell; the gap is a property of the shell. Q1 a difference with R1 worse than K1: the ISRU response helps, and the shell still costs the rest.
- **Q2**: the narrow-width cost A = R4 − baseline is reported against the observed gap D = K1 − baseline at each milestone. A ≥ D/2 at epoch 160, with Q2 a difference, means narrowing SwiGLU alone reproduces at least half of the gap.

Limitations stated in the write-up:

- one training seed;
- matched epochs rather than convergence;
- R4's smaller parameter budget;
- factorization not separated from width and gate.

## Schedule

| Date | Milestone | Owner |
|---|---|---|
| 30 Nov | The user approved the R1 and R4 launches and set the design rule below. R2 and R5 do not meet it and are dropped. | User |
| 30 Nov–1 Dec | M0: implement R1 and R4, the checks and a staged launcher; CUDA preflight and timing on Torch; E0 rescoring | Codex, reviewed by Claude |
| 1–3 Dec | M1: R1 and R4 run in parallel to epoch 160, with eight FIDs each. Meanwhile, draft the write-up from the existing evidence. | Torch; Claude |
| 3–6 Dec | M2: apply the decision rule, write up, user review | Claude, user |

## Budget

The planning rates come from the native L40S run (113.7 s per epoch) and the single-branch sampler. SwiGLU takes 3.6 s per batch of 256 on an A100, so one FID50k takes about 20 minutes including Inception.

- One 160-epoch run is about 5 GPU-h of training plus about 3 GPU-h of FID.
- The two runs total about 16 GPU-h, plus under 1 GPU-h for E0 and the preflights.
- Codex profiles each arm in M0 and replaces these estimates before launch.

No new data. CelebA, the reference statistics, the environment and all historical checkpoints are under `/scratch/zz5070/ODE_FFN/`.

## Addendum 1, 30 November: three operator restrictions that buy width (W1–W3)

Registered before any implementation or result. The user asked for three candidates on 30 November, to be implemented by Codex and launched on Torch.

### Evidence this addendum starts from

All values are FID50k on CelebA128 with the fixed evaluation.

| Evidence | Comparison | Result |
|---|---|---|
| E1, 14 Nov | ODE K8 widened from 768 to 1200 | 43.908 → 38.136 at epoch 100 ([record](../docs/celeba128-wide-20261114/results.md)) |
| E2, 30 Nov | SwiGLU narrowed from 2048 to 1200 (R4) | 24.304 → 28.001 at epoch 160 |
| E3, 30 Nov | Everything at width 1200 | K1 27.789, R1 27.038, R4 28.001, midpoint 27.681, K8 28.083 at epoch 160 |

- In both families, FID follows the hidden width. At equal width the families agree within about 1 FID.
- Q1 was negligible: at width 1200, removing the ISRU response from K1 changes nothing measurable.
- The K1 shell reaches only width 1200 because its two dense operators cost 2w² parameters. At w = 1200 they take 61% of the FFN budget.

### Hypothesis

**H_W.** Under a fixed FFN parameter budget, FID is set by the hidden width at which the nonlinearity acts. The degrees of freedom of the dense operator P contribute little.

Prediction: restricting P and spending the saved parameters on width lowers FID as the width grows. At width 2048 or more, the ODE FFN reaches native SwiGLU within the 1.0 margin.

### Operators

The shell, the ODE and the solver are K1's, unchanged:

- FFN(x) = W_out F₂(SiLU(F₁(W_in x))), with W_in ∈ ℝ^{w×768}, W_out ∈ ℝ^{768×w} and no biases.
- Each flow is one unit Euler step of y′ = P_i q(y): F_i(y) = y + P_i (y ⊙ d(y)), with d(y) = (1 + 1.2 y²)^{−1/2}.

Each candidate restricts the operator class of P and changes nothing else:

| Run | Restriction of P | Width w | FFN params per block | Total params | FFN MACs per token |
|---|---|---:|---:|---:|---:|
| K1 (exists) | none: P₁, P₂ dense | 1200 | 4,723,200 | 130,402,560 | 4,723,200 |
| W1 | shared: P₁ = P₂ = P, dense | 1536 | 4,718,592 | 130,347,264 | 7,077,888 |
| W2 | low rank: P_i = U_i V_iᵀ, rank 192 | 2048 | 4,718,592 | 130,347,264 | 4,718,592 |
| W3 | diagonal: P_i = diag(p_i) | 3071 | 4,723,198 | 130,402,536 | 4,717,056 |
| Native SwiGLU (exists) | | 2048 | 4,723,456 | 130,405,632 | 4,718,592 |

- **Size rule, with no free choice.** Each width or rank is the largest value whose FFN parameter count does not exceed K1's 4,723,200 per block. W2 fixes w at native SwiGLU's 2048 and takes the largest rank.
- **Initialization** follows the existing rules, restricted to the new shapes:
  - W_in and W_out are Xavier-uniform.
  - W1's P and W2's factors (V: w → r, U: r → w) use PyTorch's default `nn.Linear` initialization, as K1's P does.
  - W3's p_i is uniform on (−1/√w, 1/√w), the distribution of the diagonal of a default-initialized w × w operator.
  - All of it happens inside `fork_rng`, so the training stream is not shifted.
- **W2's response stays on the wide state.** The drift is U Vᵀ q(y), the literal restriction of P. It is not the earlier reduced-state form U q(V y), which applies the response in r coordinates and so does not use the width.
- **W3 has no coupling between hidden units.** Each unit integrates its own scalar ODE y′ = p q(y).

### Grounds under the design rule

Every candidate is the same ODE with a restricted operator, so no new mechanism is introduced. Each enters on the project's own evidence:

- **W1 (sharing).** Sharing is the project's leading hypothesis (Report3) and the professor's question. On Ring8 the shared operator has the lowest SW2 (0.072 against 0.096 for per-stage operators). An autonomous ODE has one operator. The image shell currently spends two.
- **W2 (low rank).** Q1 shows the dense operator's action is not needed at width 1200, and E1–E3 show what width buys. Counter-evidence, stated in advance: on the synthetic tasks a rank-32 reduction at fixed width 64 was worse than the full operator ([record](../docs/report4/reduced-state/README.md)). W2 tests the trade when the saved parameters buy width.
- **W3 (diagonal).** The limiting case of the same trade: all operator parameters go to width.

### Runs, controls and decision rule

- Three runs, each from scratch to epoch 160 with the recipe, seed, evaluation and staging of R1 and R4. FID50k every 20 epochs.
- Controls are the existing trajectories: K1, native SwiGLU, R1 and R4. No baseline is retrained.
- E0 is repeated with the new source, with the same 0.3 tolerance.

For each run X, two contrasts are judged with the rule above (margin 1.0 FID; epochs 120, 140 and 160):

| Contrast | Reference values at 120 / 140 / 160 | Reading |
|---|---|---|
| I = X − K1 | 32.502 / 29.629 / 27.789 | A negative difference: the reallocation helps. |
| G = X − native | 29.476 / 25.986 / 24.304 | Negligible: the gap is closed at matched parameters. A positive difference: a gap remains. |

How the answers combine:

- **G negligible for W2 or W3**: the gap came from spending the budget on a dense operator. An ODE FFN with a cheap operator matches SwiGLU at matched parameters and compute.
- **I a negative difference but G still a positive difference**: width helps the ODE shell, and something else remains (the gate, or the product of two projections).
- **I negligible for every run**: H_W fails for the ODE shell. The R4 result then does not transfer, and this is reported as such.
- The order of the epoch-160 FIDs across widths 1200, 1536, 2048 and 3071 is reported as a description, not a test.

### Budget and stopping

- About 5 GPU-h for each of W2 and W3 and about 7 GPU-h for W1, about 17 GPU-h in total. Codex profiles each arm before launch. An arm projected above 15 GPU-h is not launched.
- Each run stops at epoch 160 or at an execution failure. No extension, and no rerun with changed settings.

### Limitations stated in advance

- One training seed; matched epochs.
- W1 is matched in parameters but uses 1.5 times K1's FFN arithmetic, because P is applied twice.
- Whether the ISRU response matters at the new widths is not tested. If a candidate closes the gap, its response-removed twin (as R1 was for K1) is the next control.
- Operators are recorded at initialization and at the eight milestone checkpoints, not every epoch.

## Addendum 2, 1 December: W3's response-removed twin (epoch-100 screen)

**Status: approved to run.** On 1 December the user removed the approval step for training and asked for short trend screens that are stopped when they show no clear gain ([AGENTS.md](../AGENTS.md)). The twin therefore runs as an epoch-100 screen.

### Evidence this addendum starts from

- W3 (diagonal P, width 3071) is the best ODE block: 25.323 at epoch 160. Against K1 it is a negative difference (−2.073, −2.436, −2.465 at 120/140/160), and against native SwiGLU still a positive difference (+0.954, +1.207, +1.020). [W1–W3 results](../docs/celeba128-width-20261130/README.md#results-at-epoch-160)
- At width 1200, removing the ISRU response (R1) changed nothing measurable.

### Hypothesis

At matched parameters, the remaining gap between W3 and SwiGLU belongs to SwiGLU's multiplicative gate, and the ISRU response does not matter at width 3071 either.

### Operator

T keeps W3 exactly and replaces each flow y + p_i ⊙ q(y) by y + p_i ⊙ y, as R1 did for K1:

- `FFN_T(x) = W_out (1 + p_2) ⊙ SiLU((1 + p_1) ⊙ (W_in x))`, width 3071, no biases.
- Parameters and initialization equal W3's: 4,723,198 per block, 130,402,536 in total, the same initial tensors and the same training RNG stream.
- Its function class is an ungated SiLU MLP of width 3071. The diagonal scalings fold into the projections and change only the parameterization.

Grounds under the design rule: T is the restriction q(y) = y of a registered operator, the same step that defined R1, and R1 is the project's own evidence for it.

### Run, controls and decision rule

- One run from scratch with the recipe, seed, evaluation and staging of W1–W3, FID50k every 20 epochs. E0 is repeated with the new source.
- **Screen at epoch 100.** Let J₈₀ and J₁₀₀ be T − W3 at epochs 80 and 100 (W3: 50.535 and 36.538).
  - If |J| < 1.0 at both, stop: cancel the remaining stages and report the screen as negligible. The ISRU response then makes no visible difference at width 3071.
  - If |J₁₀₀| ≥ 1.0 with the same sign at 80, continue to epoch 160 and apply the rule below.
  - Otherwise continue to epoch 120 and screen again with the same test on 100 and 120.
  - Limitation, accepted for speed: gaps between arms grew after epoch 100 in W1–W3 (W2 − K1 was −0.818 at 100 and −1.536 at 160), so a screen can miss a late difference.
- Controls are existing trajectories: W3 and native SwiGLU. Nothing is retrained.
- Two contrasts with the plan's rule (margin 1.0 FID; epochs 120, 140 and 160):

| Contrast | Reference values at 120 / 140 / 160 |
|---|---|
| J = T − W3 | 30.430 / 27.193 / 25.323 |
| G = T − native | 29.476 / 25.986 / 24.304 |

Readings, fixed before the run:

- J negligible and G a positive difference: the best ODE block on CelebA is equivalent to an ungated MLP of its width, and the gate accounts for the remaining gap.
- J a positive difference (T worse than W3): the scalar ODE response helps at width 3071, the first image-scale evidence that the ODE itself contributes.
- G negligible: the gate is not the cause, and W3's response costs FID.
- Any other combination is reported as inconclusive.

### Budget and stopping

W3 used 6.461 GPU-h for all 160 epochs, so the screen costs about 4 GPU-h. The run is not launched if its preflight projects more than 15 GPU-h for 160 epochs. It stops at the screen, at epoch 160 or at an execution failure, with no extension or rerun under changed settings.

**Outcome, 1 December:** stopped at the screen. T − W3 was +0.026 at epoch 80 and −0.755 at epoch 100. [Result](../docs/celeba128-twin-20261201/README.md#screen-result-1-december-stopped)

## Addendum 3, 1 December: continue the twin to epoch 160 to test SwiGLU's gate

Registered before any FID after epoch 100 exists. Report4's next-step section proposes this run.

- **Question.** The screen answered whether W3's ISRU response matters (it does not, by epoch 100). It could not answer whether SwiGLU's gate explains the gap that W3 shows at epoch 160 (+1.020), because W3 was still within the margin at epoch 100 (+0.620).
- **Hypothesis.** At matched parameters, the remaining gap belongs to SwiGLU's multiplicative gate.
- **Run.** Continue the twin from its saved epoch-120 checkpoint (the stage completed after the screen) with the unchanged recipe and seed 0: FID at 120, training to 140 and 160 with FIDs. The five jobs cancelled at the screen are resubmitted with the commands recorded in the ledger, from the frozen launch checkout at `65dab59`. The ledger keeps the cancelled job IDs as superseded.
- **Contrast**, with the plan's rule (margin 1.0 FID; epochs 120, 140 and 160): G = T − native (29.476 / 25.986 / 24.304). J = T − W3 (30.430 / 27.193 / 25.323) is reported with the same rule.
- **Readings, fixed now:**
  - G a positive difference: the gap belongs to the gate, and an ungated MLP of matched parameters trails SwiGLU.
  - G negligible: the gate is not the cause, and an ungated MLP matches SwiGLU at matched parameters. If J is also a negative difference, W3's remaining deficit is a cost of its ISRU response.
  - G inconclusive: reported as such.
- **Budget and stopping.** About 3.5 GPU-h (two training stages and three FIDs, L40S projection). Stop at epoch 160 or at an execution failure.

**Outcome, 1 December:** G = T − native is a difference (+0.825, +1.597, +1.199), so the gap belongs to the gate. J = T − W3 is negligible (−0.129, +0.390, +0.179). [Result](../docs/celeba128-twin-20261201/README.md#results-at-epoch-160-addendum-3)

## Addendum 4, 1 December: W2's response-removed twin (epoch-100 screen)

Registered before the run. Report4's revised hypothesis names it as the remaining candidate.

- **Why.** The ISRU response was removed without measurable loss at width 1200 with a dense operator (R1) and at width 3071 with a diagonal one (the W3 twin). W2 is the only completed block whose operator couples hidden units at SwiGLU's width (rank 192, width 2048).
- **Hypothesis under test.** At width 2048, as at 1200 and 3071, W2's ISRU response contributes nothing measurable.
- **Operator.** T2 keeps W2 exactly and replaces each flow y + U_i V_iᵀ q(y) by y + U_i V_iᵀ y. Then F_i(y) = (I + U_i V_iᵀ) y folds into the projections, so T2 computes an ungated SiLU MLP of width 2048. Parameters and initialization equal W2's: 4,718,592 per block, 130,347,264 in total, the same initial tensors and training RNG stream. Grounds: the same restriction q(y) = y that defined R1 and the W3 twin.
- **Run.** From scratch, recipe, seed 0, staging and evaluation as W1–W3; E0 with the new source; account `tandon_advanced`.
- **Screen at epoch 100**, with W2 at 80 and 100 = 50.689 and 37.107:
  - |T2 − W2| < 1.0 at both: stop and cancel the remaining stages.
  - |T2 − W2| ≥ 1.0 at 100 with the same sign at 80: continue to 160 and judge T2 − W2 and T2 − native with the plan's rule.
  - Otherwise screen again at 120 with the same test on 100 and 120.
- **Budget.** About 4 GPU-h to epoch 100. Stop at the screen, at 160 or at an execution failure.

**Outcome, 1 December:** stopped at the screen. T2 − W2 was −0.092 at epoch 80 and −0.346 at epoch 100. [Result](../docs/celeba128-twin2-20261201/README.md#screen-result-1-december-stopped)

## Addendum 5, 2 December: SwiGLU's gate integrated as an ODE (epoch-100 screen)

Registered before any code or run. The user asked for both arms on 2 December.

### Why

At matched parameters the remaining CelebA gap belongs to SwiGLU's gate (Addendum 3), while the ISRU response contributes nothing at widths 1200, 2048 and 3071. The gate is therefore the one place left where an ODE treatment could matter.

### Derivation

In JiT's SwiGLU, a = W₁x, v = W₂x and the hidden vector is h = g ⊙ v with g = silu(a). Take the elementwise linear ODE

    z(0) = v,   z′(t) = (g − 1) ⊙ z(t),   t ∈ [0, 1],

where g depends on the input only. One explicit Euler step of size 1 gives z(1) = g ⊙ v, which is exactly SwiGLU. Solving it more accurately gives

| Arm | `--ffn` | Solve | Hidden vector h |
|---|---|---|---|
| Native (exists) | `swiglu` | Euler, 1 step | g ⊙ v |
| G2 | `swiglu_ode2` | Euler, 2 steps | ((g + 1)/2)² ⊙ v |
| Gexp | `swiglu_exp` | exact | exp(g − 1) ⊙ v |

- Same module, same parameters and the same initialization as native SwiGLU; only the gate formula changes. No new parameters.
- Consequence of the derivation, stated in advance: the exact flow of a linear ODE never changes sign, so G2 and Gexp gates are positive and cannot close a unit completely (as g → 0, the gate tends to 0.25 for G2 and e⁻¹ ≈ 0.368 for Gexp, against 0 for native). They also grow faster than native for large g (quadratic, exponential).

Grounds under the design rule: both arms are the stated ODE solved by a standard scheme, and the gate is where the project's own evidence (Addendum 3) places the remaining effect.

### Screen and decision

- From scratch, with native SwiGLU's recipe, seed 0, staging and evaluation; E0 with the new source; account `tandon_advanced`.
- Native SwiGLU has no FID before epoch 100 (its original run predates periodic evaluation), so the screen uses epoch 100 alone, against 35.918.
  - For each arm X separately: if X − native ≤ −1.0 at epoch 100, continue to 160 and judge X − native with the plan's rule at 120/140/160 (29.476 / 25.986 / 24.304).
  - Otherwise stop and cancel the remaining stages.
  - A non-finite training loss or FID stops that arm at once.
- Limitation, accepted for speed: one screening epoch, and in W1–W3 gaps grew after epoch 100.

### Budget

About 4–6 GPU-h per arm to epoch 100. Stop at the screen, at 160 or at an execution failure.

**Deviation for G2, recorded 2 December at about 05:40 Shanghai time, before any FID after epoch 100 exists.** G2 scored 34.964 at epoch 100, 0.954 below native SwiGLU (35.918), so it missed the continuation threshold (≤ −1.0) by 0.046 FID. That is within the card-to-card spread measured on the same checkpoint (0.049, 27.784 on an L40S against 27.833 on an H200). G2 is also the best of all CelebA runs at epoch 80 (47.019, against 50.105 to 50.689 for K1, K8, W2, W3 and both twins). Because the screen threshold only gates cost and the inferential test is the plan's rule at 120, 140 and 160, G2 continues to epoch 160 and is judged by that rule against native SwiGLU. This is a deviation from the stop rule above, decided after seeing epoch 100, and is reported as such. Gexp keeps the original rule unchanged.

**Outcome, 2 December:** Gexp was stopped at the screen (+0.783 at epoch 100). G2 − native is negligible at 120/140/160 (−0.078, +0.841, +0.649). [Result](../docs/celeba128-gate-20261202/README.md#g2-at-epoch-160-negligible-against-native-swiglu-2-december)

## Addendum 6, 2 December: the shell without its operator (N1), and a conditional SwiGLU arm (N2)

Registered before any code or run. The grounds are propositions P1 and P7 in [derivations.md](../docs/report4/ode-properties/derivations.md): a linear flow adds no function and can only change training.

### N1: ungated MLP of width 1200

- **Operator.** `FFN_N1(x) = W_out SiLU(W_in x)`, width 1200, no biases. It removes P from R1's shell, so it is a control, not a new design.
- **Parameters.** 1,843,200 per block (K1 and R1: 4,723,200); 95,842,560 in total (130,402,560 minus 12 × 2,880,000). The W_in and W_out initial tensors equal R1's, and the training RNG stream equals R1's.
- **Run.** From scratch to epoch 160, recipe, seed 0, staging and evaluation of R1. FID50k every 20 epochs. E0 with the new source.
- **No epoch-100 stop.** The claim under test is equivalence at epoch 160, which a screen cannot show. A non-finite loss or FID stops the run. Expected cost: below R1's 5.085 GPU-h.

| Contrast | Reference at 120 / 140 / 160 |
|---|---|
| D = N1 − R1 | 31.806 / 29.029 / 27.038 |
| N1 − K1 | 32.502 / 29.629 / 27.789 |

Readings, fixed now, with the plan's rule (margin 1.0 FID):

- **D negligible:** the dense operator is removable without measurable loss. By P1 the linear-flow block and the plain MLP compute the same functions, so the operator's 2.88M parameters per block buy nothing at epoch 160.
- **D a difference, N1 worse:** the linear operator helps training and costs nothing at inference (P7). N2 follows.
- **D a difference, N1 better:** the operator hurts. It is reported as such.
- **Anything else:** inconclusive.

**Launched 2 December** from `e420d62` as jobs 25419016 to 25419031 (8 training, 8 FID50k), account `torch_pr_637_tandon_advanced`. Projected 9.220 GPU-h by the timing model, which overestimated R1 by a factor of 1.9.

**Outcome, 3 December:** D = N1 − R1 is a **difference, N1 worse**: +4.646, +3.635, +3.814 at 120, 140 and 160. N1 − K1 is also a difference (+3.950, +3.035, +3.063). 4.703 GPU-h. [Result](../docs/celeba128-n1-20261202/README.md#results-at-epoch-160). By the registered reading the linear operator helps training and costs nothing at inference. **N2 follows.** Two simpler explanations, initialization scale and effective learning rate, are tested in Addendum 7, and the reading is not final before that.

### N2: SwiGLU with a collapsible linear flow (conditional)

Runs only if D is a difference with N1 worse. Not implemented before that.

- **Operator.** `h = g ⊙ v` as in native SwiGLU, then `W₃ (I + P) h` with P of size 2048 × 2048. At inference `W₃′ = W₃ (I + P)` gives exactly native SwiGLU's architecture and parameters.
- **Novelty.** Collapsible linear layers in FFNs are published ([audit](../docs/report4/ode-properties/literature.md), references 10 to 13). N2 would be a known kind of reparameterization, tested in this model, not a new method.
- **Grounds.** Strict derivation (P1), and the project's own evidence that the same linear operator helped the shell (D).
- **Fairness stated in advance.** The comparison with native SwiGLU is at equal inference parameters. Training parameters are larger, 4,194,304 more per block, and this is reported.
- **Screen.** Epoch 100 against native 35.918. Continue to 160 only if N2 − native ≤ −1.0, otherwise stop. A later change of this rule is registered before the next FID and disclosed.

## Addendum 7, 3 December: why does the linear operator help? Controls for N1, and N2

Registered after N1's epoch-160 result and before any code or run. It tests whether R1's advantage over N1 has a simpler cause than the training dynamics of P7.

**Two alternatives.**
- *Initialization.* R1's effective weights at initialization, `(I + P₁) W_in` and `W_out (I + P₂)`, are larger and differently correlated than N1's Xavier weights.
- *Effective learning rate.* P adds a second path through which AdamW changes the effective weights, so R1 may simply move faster. FFN learning rates are not tuned in this recipe.

**Arms**, all the ungated MLP of width 1200, 1,843,200 parameters per block, seed 0, recipe of N1:

| Arm | Change against N1 |
|---|---|
| N1i | initialized at `W_in′ = (I + P₁) W_in` and `W_out′ = W_out (I + P₂)` of R1's seed-0 initialization, so it computes R1's initial function exactly |
| N1i-2x | N1i with the learning rate of the two FFN projections multiplied by 2 |
| N1i-4x | N1i with it multiplied by 4 |

- **Screen at epoch 100.** R1 is 51.322 at 80 and 37.119 at 100; N1 is 56.288 and 41.852.
  - Continue an arm to 160 only if X − R1 ≤ +1.0 at both 80 and 100. Then judge X − R1 with the plan's rule.
  - Otherwise stop. The arm is reported as not explaining R1's advantage.
- **Readings.** If N1i is within 1.0 of R1 at 160: the advantage was initialization. If only N1i-2x or N1i-4x is: it was effective learning rate, for the factors tested. If none is: neither explains it at these settings, and P7's dynamics remain the hypothesis. A different learning rate or schedule could still explain it.
- **Ordinary control rule.** If an arm other than R1 closes the gap, the same factor is also tried on native SwiGLU before anything is claimed about ODE operators.

**N2** runs in the same M0 and screen, as registered in Addendum 6: native SwiGLU with `W₃ (I + P) h`, P of size 2048 × 2048 (PyTorch default initialization, no bias), collapsed to native parameters at inference. Trainable parameters 8,917,760 per block and 180,737,280 in total, native 4,723,456 and 130,405,632. Screen: continue to 160 only if N2 − native ≤ −1.0 at epoch 100 (native 35.918), otherwise stop. A comparison with native SwiGLU at larger training parameters is a comparison at equal inference cost only, and it is stated that way.

**Budget.** Four screens, at most about 4 GPU-h each, at most 18 GPU-h together. Stop on a non-finite loss or FID. No seeds beyond 0.

**Budget, clarified before any preflight was read (3 December).** The inherited timing model gives a lower bound of 19.336 GPU-h for the four screens, and it overestimated N1 to epoch 100 (5.763 projected, 3.233 used). The cap of 18 GPU-h is unchanged and applies to the GPU-hours that Slurm actually allocates. For the launch gate, a projection calibrated on completed runs and on each arm's preflight speed is used, and it must be at most 15 GPU-h for the four screens together. The inherited estimate is kept beside it and still sets the per-job time limits. Remaining stages are cancelled before the actual use reaches 18 GPU-h.

**Launched 3 December** from `4be8ddf`: 40 jobs (20 training, 20 FID50k, first 25441170, last 25441272), account `torch_pr_637_tandon_advanced`, epoch-100 screens only. The empirical projection was 14.225 GPU-h.

**Screen outcome, 3 December:** N1i, N1i-2x and N2 stopped, N1i-4x continues to 160. [Table](../docs/celeba128-overparam-20261203/README.md#screen-at-epoch-100-3-december). Actual use to epoch 100: 12.184 GPU-h.

**Outcome at 160, 3 December:** N1i-4x 25.721. Against R1 a difference, better (−1.530, −1.373, −1.317 at 120, 140 and 160). By the registered reading R1's advantage over N1 was an effective learning rate, for the factors tested. 13.431 GPU-h in total. [Result](../docs/celeba128-overparam-20261203/README.md#n1i-4x-at-epoch-160-3-december)

## Addendum 8, 3 December: the same learning-rate factor on the gated baseline and on R1

Registered after the epoch-100 screen of Addendum 7 and before N1i-4x's epoch 120. It carries out the ordinary control rule of Addendum 7 early, because N1i-4x was already ahead of R1 and of native SwiGLU at epoch 100 (35.624 against 37.119 and 35.918).

**Why.** Every CelebA comparison in this plan uses one learning rate, 5e-5, for all blocks. If FFN learning rate alone moves the ungated MLP by 9.6 FID at epoch 100, differences between blocks may partly be differences in how well 5e-5 suits them. The factor must be tried on the baseline and on R1 before any of those differences is read as architecture.

| Arm | Change |
|---|---|
| S4 | native SwiGLU, `lr_scale` 4 on all FFN parameters of every block (`w12` and `w3`, weights and biases) |
| R1-4x | R1, `lr_scale` 4 on all four FFN matrices of every block (`W_in`, `W_out`, `P₁`, `P₂`) |

Everything else is the existing recipe, seed 0, with the existing initialization of each arm.

- **Screen at epoch 100.** S4 continues to 160 only if S4 − native ≤ −1.0 (native 35.918). R1-4x continues only if R1-4x − (N1i-4x) ≤ −1.0 (N1i-4x 35.624). Otherwise the arm stops.
- **Readings.**
  - S4 better by the plan's rule at 160: the fixed baseline was under-tuned, and every earlier contrast against native is stated as "at learning rate 5e-5".
  - S4 stopped: this factor does not help the gated baseline by the margin. Other factors remain untested.
  - R1-4x stopped: at this factor the linear operator gives no gain of 1.0 over the same MLP without it. Together with N1i-4x this would mean that R1's advantage at 5e-5 was an effective learning rate, for the factors tested.
  - R1-4x better: the operator helps beyond the learning rate.
- **Limit.** One factor on one parameter group. It is a control, not a learning-rate search. A fair comparison of tuned baselines would need a search on every arm, which is not registered.
- **Budget.** Two screens, at most 10 GPU-h of actual allocation. Seed 0.

**Launched 3 December** from `9f51f9d`: 20 jobs (10 training, 10 FID50k, first 25485110, last 25485157), epoch-100 screens only. Empirical projection 7.656 GPU-h.

**Outcome, 3 December:** both stopped at the epoch-100 screen. S4 − native +0.559, so the factor does not help the gated baseline by the margin. R1-4x − (N1i-4x) +0.070, so the linear operator gives no gain at this rate. 4.111 GPU-h. [Result](../docs/celeba128-lr-controls-20261203/README.md#screen-at-epoch-100-3-december)

## Addendum 9, 3 December: K1 at the larger FFN learning rate (epoch-100 screen)

Registered before any code or run, after N1i-4x's epoch-140 FID was seen (27.657, against 29.029 for R1 and 25.986 for native).

- **Why.** Every ODE block was compared at a learning rate of 5e-5, and the plain MLP gains 9.6 FID at epoch 100 from a larger FFN rate. The fair test of the ISRU response is at a rate where the MLP of the same width is strong.
- **Arm.** K1-4x: K1 (one Euler step, dense P, width 1200, order 1) with `lr_scale` 4 on all four FFN matrices of every block. Initialization, recipe and seed 0 as K1.
- **Screen at epoch 100.** Continue to 160 only if K1-4x − N1i-4x ≤ −1.0 (N1i-4x 35.624). Otherwise stop.
- **Readings.** Stopped: at this rate the ISRU response gives no gain of 1.0 over the MLP without operators. Better: the ODE response helps beyond the learning rate, which no earlier result shows. In both cases the operator norms and the folds (E3) are measured on the saved checkpoints.
- **Budget.** At most 5 GPU-h of actual allocation to epoch 100. Seed 0. M4 at this rate is not registered.

**Launched 3 December** from `edbbb63`: 10 jobs (5 training, 5 FID50k, first 25491611, last 25491627), epoch-100 screen only. Empirical projection 4.132 GPU-h.

**Outcome, 3 December:** K1-4x reaches 34.688 at epoch 100, −0.936 against N1i-4x. The limit is −1.0, so the arm stops. 2.113 GPU-h. [Result](../docs/celeba128-k1-4x-20261203/README.md#screen-at-epoch-100-3-december). Continuing it to 160 would be a deviation from the registered stop rule, so it is **not** done unless the user decides so.

## Addendum 10, 5 December: continue K1-4x and R1-4x to epoch 160 (deviation)

Registered on 5 December, before any FID of either arm after epoch 100 exists. The user asked to push the ablations once more or to close; this is the coordinator's choice.

- **Deviation, stated first.** Both arms stopped at their registered epoch-100 screens: K1-4x missed its limit by 0.064 (Addendum 9), R1-4x by 1.070 (Addendum 8). Both now continue from their epoch-100 checkpoints. The decision was taken after seeing epoch 100. The hypothesis below was formed after seeing the screens of seven arms (Addenda 7 to 9), so a positive result tests a post-hoc hypothesis and is reported as such.
- **Why.** Every conclusion on the ISRU response rests on the base rate 5e-5, where removing it changed nothing (R1 against K1, T against W3). At four times the FFN rate, K1-4x was 1.006 below R1-4x at epoch 100 and 1.230 below native. This is the only result in the project that could show the ODE response helping beyond the learning rate, and the final report calls K1-4x's epoch-160 FID unknown.
- **Hypothesis H10.** At the FFN rate factor 4, the ISRU response improves FID: K1-4x is better than R1-4x by the plan's rule.
- **Runs.** K1-4x (`k14x`, arm `isru_d_4x`) and R1-4x (`lrcontrols`, arm `linear_shell_4x`), each from its frozen launch checkout and epoch-100 checkpoint, recipe and seed 0 unchanged, three training stages and FID50k at 120, 140 and 160. The launchers' own continuation path is used. Its screen check is bypassed for these two arms only, by `scripts/continue_after_deviation.py`, which refuses to run unless this addendum names the arm.
- **Contrasts** with the plan's rule (margin 1.0 FID, epochs 120, 140 and 160):
  - **A = K1-4x − R1-4x**, primary: the ISRU response at factor 4.
  - **B = K1-4x − N1i-4x**, the plain MLP at factor 4 (N1i-4x 30.275 / 27.657 / 25.721).
  - **C = K1-4x − native**, SwiGLU at the base rate (29.476 / 25.986 / 24.304). S4 was worse than native at epoch 100 and other SwiGLU rates are untested, so C compares each block at its better tested rate only.
  - R1-4x − N1i-4x is reported with the same rule as a check of the learning-rate reading of Addendum 8.
- **Readings, fixed now.**
  - A a negative difference: the ISRU response helps at factor 4. The report's statement that the response adds nothing then holds only at the base rate.
  - A negligible: K1-4x's epoch-100 lead came from the learning rate, as R1's did, and the report's reading extends to factor 4.
  - A a positive difference or inconclusive: reported as such.
  - C a negative difference: an ODE block beats native SwiGLU at epoch 160 with SwiGLU at its better tested rate. C negligible or positive: Section 1's answer holds at the rates tested.
- **Also measured, descriptive.** Folded maps and median ‖P‖₂ of K1-4x at 120, 140 and 160 with the E3b code, if its operator snapshots exist.
- **Budget and stopping.** About 2.5 GPU-h projected (K1-4x used 2.113 for five stages and five FIDs). Cap 3.5 GPU-h of actual allocation for both. Stop at epoch 160 or at an execution failure, with no rerun under changed settings. No other arm, seed or rate.

**Launched 5 December** with `scripts/continue_after_deviation.py` (SHA-256 `ae9e0e23…`) from the frozen checkouts `edbbb63` (K1-4x) and `9f51f9d` (R1-4x), account `torch_pr_637_tandon_advanced`: 12 jobs, K1-4x 25683200 to 25683211, R1-4x 25683282 to 25683294. Both launch ledgers were backed up as `training/launch.before-addendum10.json` on Torch.

**Budget amendment, 5 December 04:55 Shanghai time, before the coordinator read any FID after epoch 100.** Actual allocation reached 3.518 GPU-h with 7 of 12 jobs complete, above the cap of 3.5. The projection used the screen's mean cost per stage pair (about 0.42 GPU-h), while these stages used about 0.75 (about 1,700 s per training stage and 1,000 s per FID). Cancelling now would leave no epoch-160 FID, so the registered rule could not be applied. The cap is raised to 5.0 GPU-h for the remaining five jobs. Stop rule, contrasts and readings are unchanged. This is a deviation from the registered budget.

**Outcome, 5 December.** All 12 jobs completed, 4.480 GPU-h (amended cap 5.0). FID50k at 120 / 140 / 160: K1-4x 28.953 / 26.526 / 24.586, R1-4x 29.070 / 26.209 / 24.234. The FIDs ran on A100 cards, the epoch-100 FIDs on H100.

| Contrast | 120 | 140 | 160 | Rule | (100) |
|---|---:|---:|---:|---|---:|
| A = K1-4x − R1-4x | −0.117 | +0.317 | +0.352 | negligible | −1.006 |
| B = K1-4x − N1i-4x | −1.322 | −1.131 | −1.135 | difference, K1-4x better | −0.936 |
| C = K1-4x − native | −0.523 | +0.540 | +0.282 | negligible | −1.230 |
| R1-4x − N1i-4x | −1.205 | −1.448 | −1.487 | difference, R1-4x better | +0.070 |
| R1-4x − native | −0.406 | +0.223 | −0.070 | negligible | −0.224 |

- **A negligible:** H10 is not supported. At factor 4 the ISRU response adds nothing measurable, as at the base rate. K1-4x's epoch-100 lead over R1-4x did not last.
- **C negligible:** no ODE block beats native SwiGLU at epoch 160. Native was trained at the base rate only; S4 was stopped at epoch 100.
- **R1-4x − N1i-4x is a difference.** This check fails for Addendum 8's reading: at an equal factor of 4 the linear factors still gain 1.487 over the same MLP from the same initial function. The epoch-100 screen (+0.070) pointed the other way. The four runs N1, R1, N1i-4x and R1-4x are ordered as their effective step would be if the factors multiply the step by about 3 (E7c), which is consistent with the effective-learning-rate reading but does not establish it: no MLP was trained at R1-4x's effective rate.
- **Screens.** For the second and third time, a contrast changed sign or size after epoch 100 (R1-4x − N1i-4x, K1-4x − R1-4x). The stopped arms N1i, N1i-2x, N2, S4, T2 and Gexp have unknown epoch-160 results.
- R1-4x, an ungated MLP of 95.8M inference parameters after collapse, is negligible against native SwiGLU (130.4M).

## Addendum 11, 8 December: the plain MLP at the factored models' effective rates

Registered on 8 December, before any run. The user asked for this test.

- **Why.** Addendum 10 left one question open. R1-4x beats N1i-4x by 1.487 at an equal factor of 4. One update of the linear factors moves the output about three times as far (E7c), so R1-4x behaves roughly like the plain MLP at 12 times the base rate, and R1 like it at 3 times. No MLP was trained at those rates.
- **Hypothesis H11.** The factors' gain is only a larger scalar step. A plain MLP from R1's initial function, with its FFN projections at 3 or 12 times the base rate, then matches the factored model of the same effective rate.
- **Runs.** N1i-3x (`mlp_init_3x`, projection `lr_scale` 3, 1.5e-4 after warmup) and N1i-12x (`mlp_init_12x`, `lr_scale` 12, 6e-4). Everything else as N1i-4x: recipe, seed 0, width 1200, R1's initial function, 95,842,560 parameters. Both run straight to epoch 160 without a screen, with FID50k every 20 epochs. New study `steplr`, account `torch_pr_637_tandon_advanced`.
- **Contrasts** with the plan's rule (margin 1.000 at 160, same sign at 120 and 140):
  - **D = N1i-12x − R1-4x**, primary.
  - **E = N1i-3x − R1**.
  - N1i-12x − N1i-4x and N1i-3x − N1i-4x, descriptive.
- **Readings, fixed now.**
  - D negligible: at the matched effective rate the plain MLP does as well. The factors act as a larger learning rate, and H11 holds.
  - D a positive difference (N1i-12x worse): the factors do more than scale the step. The candidate reading is their direction-dependent preconditioning of the merged weights, (I+P)(I+P)ᵀG + G WᵀW, which no scalar rate reproduces. If N1i-12x diverges or has non-finite loss, the plain MLP cannot use that rate at all; this is reported as such.
  - D a negative difference: the plain MLP at 12 times the rate beats R1-4x, and the factors are a weaker substitute for a larger rate.
  - E is read the same way at the base effective rate.
- **Budget and stopping.** About 6 GPU-h per arm, projected from N1i-4x; cap 14 GPU-h of actual allocation for both. Cancel an arm only on non-finite loss or an execution failure, with no rerun under changed settings. No other rate, arm or seed. Report4 is final and is not revised; results go to `STATUS.md` and a new docs folder.

**Launched 8 December** from the frozen checkout `653e9e0` (M0: `handoffs/20261208-steplr-m0/`), account `torch_pr_637_tandon_advanced`: 32 jobs, 25941815 to 25941853 (8 training and 8 FID50k stages per arm, epochs 20 to 160).

**Outcome, 8 December.** All 32 jobs completed, 7.727 GPU-h (cap 14). FID50k at 120 / 140 / 160: N1i-3x 30.455 / 28.289 / 26.450, N1i-12x 28.638 / 25.971 / 24.445. [Results](../docs/celeba128-steplr-20261208/results.csv)

| Contrast | 120 | 140 | 160 | Rule |
|---|---:|---:|---:|---|
| D = N1i-12x − R1-4x | −0.432 | −0.238 | +0.211 | negligible |
| E = N1i-3x − R1 | −1.351 | −0.740 | −0.588 | inconclusive |
| N1i-12x − native | −0.838 | −0.015 | +0.141 | negligible |
| N1i-12x − N1i-4x | −1.637 | −1.686 | −1.276 | difference, N1i-12x better |

- **D negligible: H11 holds at the larger rate.** A plain MLP trained directly at 12 times the FFN rate does as well as the linear factors at 4 times. The factors' gain over N1i-4x (Addendum 10) was a larger effective step.
- **E inconclusive, never against H11.** The plain MLP at 3 times led R1 by more than 1 FID at 120 and by less afterwards; it was never worse.
- **N1i-12x matches native SwiGLU** (95.8M against 130.4M parameters). SwiGLU was trained to 160 only at the base rate; at 4 times it was worse at epoch 100.
- Report4 stays as finalized. Its open question (Section 3, effective step) is answered here.

## Cut from revision 2

- R0 (native SwiGLU retraining): replaced by the native-path check and E0.
- R2 (SwiGLU with midpoint gate feedback) and its control R5: dropped on 30 November because R2 meets neither ground of the design rule below.
  - No ODE is stated whose discretization gives R2. The map that feeds the half-step product back into the gate, a⊙q(·), is ad hoc.
  - Its synthetic evidence is mixed: it helped Ring8 (0.078 → 0.058) and hurt Product16 (0.022 → 0.026).
- The G1/G2 gates, which existed only for R2.
- Paired-bootstrap intervals: replaced by the three-milestone consistency rule.
- R3 (SwiGLU as a midpoint drift): needs its own compute-matched control.
- Further synthetic search, step reduction at inference and any multi-seed run.

## Design rule for any later candidate

Set by the user on 30 November 2026. A new operator enters a plan only on one of two grounds:

1. It is derived strictly from the ODE, and the derivation is coherent and free of internal contradictions.
2. The project's own earlier experiments indicate that it works.

A candidate that meets neither is not proposed. Controls that remove one component from an existing model, such as R1 and R4, are not new designs.
