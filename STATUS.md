# Current project status

## 30 November – 1 December: professor's sharing question and the CelebA width/shell controls

**Report4 draft (1 December).** [reports/report4](reports/report4/README.md) writes up the sharing question, equal compute, R1/R4 and W1–W3 in three main pages, and proposes W3's response-removed twin (an ungated SiLU MLP at width 3071) as the next control. It is not final; the user asked on 1 December to keep pushing.

**ODE insight, Part 1 (2 December).** Dense and low-rank hidden flows are active (update size 0.485 to 1.481 of the state). W3's are near the identity (0.015), so the W3 twin is weak evidence about ISRU and W3's gain is a width result. K1, trained as a one-step map, collapses under a finer solve at inference (FID10k 29.174 to 358.237). The model trained with four midpoint steps is solver-consistent: from 4 to 16 steps at inference the velocity changes by 0.781% and FID10k by −0.555. Its 24 hidden flows are active (median displacement 0.927). A blind review by two agents confirmed every registered reading and found that the consistency may be generic: K1's P was never tested under the same solver (Amendment 3). Its FID50k is still 3.377 behind native. The generative flow shows no clear difference between any ODE block and native SwiGLU (Part 2). [Results and corrections](docs/report4/ode-insight/README.md)

**SwiGLU's gate integrated as an ODE (2 December): no gain.** SwiGLU's g ⊙ v is one Euler step of z′ = (g − 1) z from z(0) = v. G2 (two Euler steps, ((g+1)/2)² ⊙ v) led native SwiGLU at epoch 100 (−0.954) but is negligible at 120/140/160 (−0.078, +0.841, +0.649). Gexp (exact, exp(g − 1) ⊙ v) was worse at epoch 100 (+0.783) and was stopped. G2 continued past its screen under a deviation recorded in advance. [Result](docs/celeba128-gate-20261202/README.md#g2-at-epoch-160-negligible-against-native-swiglu-2-december)

**Professor's question, follow-up (1 December): the apparent shrinkage of the sharing advantage does not replicate.** Medians over 16k/18k/20k suggested the advantage shrinks with broken symmetry. Registered and tested on the never-sampled 15k/17k/19k checkpoints, Shared has no Ring8 advantage over Stage, Stage0 or FreeISRU (−0.009, −0.017, −0.003), and its advantage over SwiGLU persists on all laws. [Result](docs/report4/sharing-late/README.md)

**W2's response-removed twin: stopped at the epoch-100 screen (1 December).** T2 keeps W2 and replaces each flow y + U Vᵀ q(y) by y + U Vᵀ y, an ungated SiLU MLP of width 2048. T2 − W2 was −0.092 at epoch 80 and −0.346 at 100, so the remaining stages were cancelled. With R1 (width 1200) and the W3 twin (width 3071), removing the ISRU response has now made no measurable difference at three widths and three operator classes. [Result](docs/celeba128-twin2-20261201/README.md#screen-result-1-december-stopped)

**The Ring8 lead at matched compute does not hold across late checkpoints (1 December).** Scored at every late checkpoint with the equal-compute banks, the four-step midpoint model's median SW2 is 0.101 against 0.109 (Free ISRU) and 0.085 (SwiGLU64). Under the registered rule the lead is mixed against Free ISRU and reverses against SwiGLU64; the published 0.071 is the midpoint model's best late checkpoint. [Result](docs/report4/late-checkpoints/README.md)

**W3's response-removed twin is complete (1 December).** The twin keeps W3 and replaces each flow y + p ⊙ q(y) by y + p ⊙ y, an ungated SiLU MLP of width 3071. It stopped at the epoch-100 screen and was then continued to 160 under Addendum 3. At epochs 120/140/160: T − W3 = −0.129 / +0.390 / +0.179 (negligible) and T − native = +0.825 / +1.597 / +1.199 (a difference). The ISRU response contributes nothing measurable at width 3071 either, and the remaining gap to SwiGLU belongs to its gate. [Result](docs/celeba128-twin-20261201/README.md#results-at-epoch-160-addendum-3)

**Professor's question (main line).** Does repeating a shared operator bias the FFN toward C8-equivariant fields? The [registered protocol](docs/report4/sharing-equivariance/protocol.md) tests it with five existing cells on Ring8 and three broken-symmetry laws (W25, W50, G30), on Mac mini.
- **Result (30 November): the registered rules do not support the equivariance-bias hypothesis against the independent-stage model.**
  - Q1 is mixed: Shared has the lower equivariance error at 11 of 16 checkpoints (5k–20k); the rule needs 13.
  - Q2 diminishes: at 20k the Stage-minus-Shared SW2 gap goes from +0.024 to −0.003 after C8 projection.
  - Q3 is mixed for mass breaking (the gap reverses at W25 and returns at W50) and equivariance-specific for placement breaking (G30).
  - The Ring8 endpoint advantage is not stable: Shared leads all four comparators in every bank only at 6k, 18k and 20k. Against independent stages it is zero or negative from 10k to 16k.
- All 20 runs and 400 evaluations completed with no failed job. The five Ring8 20k checkpoints reproduce the archived ones bit for bit.
- [Results and reading](docs/report4/sharing-equivariance/README.md) · [execution record](docs/report4/sharing-equivariance/execution.md) · [review](handoffs/20261130-sharing-equivariance/REVIEW.md)

**CelebA128 R1 and R4 are complete.** All 32 jobs completed (source `9bb73f5`).
- R1 is the K1 shell with the ISRU response removed. R4 is SwiGLU at inner width 1200.
- Epoch-160 FID50k: R1 27.038, R4 28.001. For comparison, native SwiGLU is 24.304 and K1 is 27.789.
- Under the plan's rule (margin 1.0 FID at 120/140/160):
  - **Q1, R1 − K1, is negligible:** −0.696, −0.600 and −0.751. The ISRU response adds nothing measurable inside the width-1200 shell.
  - **Q2 is a difference:** narrowing SwiGLU to 1200 costs A = 3.698 at epoch 160, against the full K1 gap D = 3.485 (A/D = 1.061).
- [Results and limitations](docs/celeba128-ablation-20261130/README.md#results-at-epoch-160) · [plan](refine-logs/EXPERIMENT_PLAN.md) · [review](handoffs/20261130-celeba-ablation-m0/REVIEW.md)

**CelebA128 W1–W3 are complete (1 December).** Three restrictions of K1's operator that spend the saved parameters on width, registered in the plan's Addendum 1. All 48 jobs completed with exit 0 (source `b038c8a`, account `torch_pr_637_tandon_advanced`).
- Epoch-160 FID50k: W1 (one shared P, width 1536) 28.800, W2 (rank 192, width 2048) 26.253, W3 (diagonal, width 3071) 25.323. For comparison, K1 is 27.789 and native SwiGLU 24.304.
- Under the plan's rule (margin 1.0 FID at 120/140/160):
  - **W2 and W3 beat K1 and still trail SwiGLU.** W3 − K1 is −2.073, −2.436, −2.465 and W3 − native +0.954, +1.207, +1.020. W2 − K1 is −0.743, −1.148, −1.536 and W2 − native +2.283, +2.496, +1.949. Plan reading: width helps the ODE shell, and something else remains (the gate or the product of two projections).
  - **H_W's prediction is not met:** no arm reaches native SwiGLU within the margin. W3 removes 71% of K1's gap, W2 44%.
  - **W1 is worse than K1** despite the wider state: +2.498, +2.142, +1.012. The plan's readings do not cover this case.
- W1 − K1 and W3 − native at epoch 160 sit 0.012 and 0.020 above the margin, inside the 0.05 card-to-card evaluator difference. On another card either could become inconclusive, never negligible.
- 18.442 GPU-h in total. Operators are saved at initialization and at the eight milestones; not analysed yet.
- [Results, reading and limitations](docs/celeba128-width-20261130/README.md#results-at-epoch-160) · [plan, Addendum 1](refine-logs/EXPERIMENT_PLAN.md#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3) · [review](handoffs/20261130-celeba-width-m0/REVIEW.md)

## Autoresearch on Mac mini, 22 November

The selected three-call Adams–Bashforth variant improves short-budget Product16 to 0.055 versus two-step midpoint at 0.062 on confirmation. Full-budget four-step Ring8 and two-step Product16 remain the best midpoint recipes. The Ring8 checkpoint average reduces the late two-step SW2 to 0.104. [Results and code](docs/report4/efficient-solvers/README.md).

## Midpoint solver ablations and reduced-state transfer, 22 November

Six Mac mini seed-0 trajectories and all 24 held-out evaluations completed. Two-step training at matched FLOPs improves Product16 to 0.042 SW2 and reduces CPU sampling time by 37%. Ring8 retains the original four-step training checkpoint. The rank-32 operator is cheaper but trails full-width four-step midpoint in both tasks. [Results, timing and code](docs/report4/reduced-state/README.md).

## CelebA128 midpoint on Torch, 22 November

The seed-0 CelebA training resumed from the epoch-95 checkpoint. FID50k and native timing now have separate GPU allocations from training. On a dedicated A100 the corrected Heun50 sampler reproduced all 256 images exactly for two-step midpoint, four-step midpoint and SwiGLU. [CUDA timings, checkpoint and jobs](docs/report4/celeba128-midpoint/README.md#detached-evaluation-on-torch).

## Report 4 equal-compute comparison, 22 November

All four seed-0 continuations and confirmation evaluations completed on Mac mini. At matched cumulative training FLOPs, native midpoint wins Ring8 (0.071 versus 0.085 SwiGLU and 0.091 Free ISRU). Free ISRU wins Product16 (0.043 versus 0.047 SwiGLU and 0.052 midpoint). [Results and budget](docs/report4/equal-compute/README.md).

## Report 4 results, 21 November

Both new shared-residual models completed 20,000 updates on Mac mini. Use the four-step midpoint training recipe with two internal midpoint steps at inference as the current ODE candidate. Ring8 / Product16 pooled SW2 is 0.069 / 0.050, versus 0.077 / 0.055 for the new eight-update residual block and 0.091 / 0.034 for SwiGLU. Mac CPU sampling took about 40% less time with two midpoint steps than with four. [Results and configuration](docs/report4/tied-residual/README.md).

## Report3 finalized

The user finalized [Report3](reports/report3/report3.pdf) on 18 November 2026:
three pages of main text and four supporting pages. It separates the
sharing/coefficient/solver controls, includes the professor-response evidence
and Ring8case examples, and retains the completed common-bank/image results.
Detailed tables and figures are outside the main text, following the professor's
readability feedback. [Source and evidence](reports/report3/README.md).
No experiment was launched for this report; Reports1/2remain unchanged.
The PDF, TeX, figures and evidence are preserved by
[the finalization record](reports/report3/finalization.json).
Subsequent research belongs to Report4. Finalization launches no experiments.

18 November revision: the penultimate report now leads with the shared-iteration
hypothesis and ends with one decisive compute-matched comparison on Ring8 and
Product16: midpoint, tied residual iteration, Free ISRU and SwiGLU. The proposed
outcomes select midpoint, a simpler recurrence, or an ordinary FFN. No new run
is launched; numerical evidence and finalized Reports1/2remain unchanged.
The readability revision specifies fixed-width ordinary continuation to the
20k midpoint model's total training-FLOP budget. It does not add wider models,
gating or linear bypasses to this experiment.

## User-requested pause and handoff

17 November: the user requested closing the current code/evidence changes.
Autonomous development and new experiment decisions are paused. The user then
moved subsequent synthetic work to Mac mini.145dispatcher1477869is stopped
withSIGSTOP(stateTs): its104pending jobs cannot launch. The user then explicitly
canceled its four remaining workers. All four exited bySIGTERM(exit15); their
CUDAcontexts on physical4-7are released. Completed and partial outputs remain
intact. The canceled banks do not establish a completed fine-mesh analytic test.
General research resumption does not authorize resuming this145dispatcher.
[Resource-policy receipt](docs/research-assessments/2026-11-16-ode-mechanism/resource-policy-20261117.json).
[Cancellation receipt](docs/research-assessments/2026-11-16-ode-mechanism/user-canceled-four-workers-20261117.json).
Existing Macqueues remain running: all-source controller15486,
while ordinary-control controller19767and its cached-comparison follower20623
have now completed. All four ordinary producers/checks pass; the comparison
terminates0with source unchanged. Both generated figures have been reviewed.
The all-source reference cohort remains incomplete. No canceled145task was
resumed. [Report3 working outline](reports/report3/outline.md).

The [whole-project review and full experiment ledger](docs/research-assessments/2026-11-17-project-review/README.md)
now collect the legacy and later evidence. This read-only retrospective launches
no experiment and leaves finalized Reports1/2unchanged.

## Analytic target forecast: complete Heun128 diagnostic, Heun2048 incomplete

Both primary Heun128 streams retain all eight original banks and independent
reconstructions. The ODE-derived forecast has the correct sign and beats
predicting zero change on both complete 32,768-sample pools.

| Product16 RK4 weights | Actual squared-loss change | Analytic forecast | Forecast score |
|---|---:|---:|---:|
| Selection |-4.122e-4|-4.878e-4|0.966|
| Confirmation |-2.789e-4|-4.161e-4|0.758|

Score is one minus squared forecast error relative to predicting zero change.
This is the Heun128 diagnostic; the registered Heun2048 decision remains pending.
The old four-lambda caches also reproduce: analytic scores rise to 0.998/0.951
at lambda 0.125, without a fitted amplitude or another sampling run.
[Complete diagnostic data](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-128-diagnostic.json),
[cached continuation](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-cached-continuation.json).

Actual-endpoint geometry now independently reconstructs all16banks and both
pools. The top10analytic particle residuals hold62.173%/95.167%of squared
error but12.274%/22.079%of absolute target-gradient contributions. The actual
projected-displacement quadratic is6.947e-3/6.778e-3; optimal one-dimensional
rematching cancels98.841%/99.056%of it. Remaining nonlinear terms are
8.053e-5/6.396e-5. These exact decompositions explain why particle and scalar
forecast errors differ without asserting an ODE-specific performance gain.
Independent dense-array reconstruction agrees within3.34e-16and full-gradient
ADwithin1.44e-20. All original flags remain unchanged.
[Cached geometry](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-endpoint-geometry.json).

Original bank numerical gates pass 15/16. Confirmation bank 0 retains its failed
epsilon 1e-4 metric check. Independent AD agrees with the derivative within
5.43e-19; the exact sorting correction reconstructs that finite-difference
error. Smaller four epsilons pass. The original flag remains unchanged.
[Cached diagnosis](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-retained-metric-failure.json).

145completed20of128bank tasks; the next four were intentionally canceled.
Dispatcher1477869remains paused under the Mac-only synthetic policy.
The first four primary Heun2048banks and independent verifiers finish0and
qualify numerically; selection banks4-7were canceled. The four completed
fine-mesh banks are not a pooled quality decision.
[First fine-mesh controls](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-first2048-banks.json).
Mac CPU controller 15486 follows
completed banks with four one-thread all-source reference workers. Both
queues are monitored. The first four all-source banks and their independent
verifiers have finished; all four qualify. The complete all-source cohort
and primary2048prediction remain open.
[First four completed controls](docs/research-assessments/2026-11-16-ode-mechanism/trajectory-reference-readiness/first-completed-banks.json).

## Ordinary controls on the same current banks: complete

The current-bank ordinary-control evaluation completed on MacCPU.
It reuses four original20kseed0checkpoints: Ring8FreeISRU/SwiGLU64and
Product16FreeISRU/SwiGLU192, all original optimizer/capacity settings retained.
The same current sources/targets/directions are evaluated at128and2048steps;
older-bank ordinary scores are not used to rank this cohort. Fresh exact five
commands pass, historical anchors replay exactly, and independent witness
metric errors are<=4.45e-16. All four cases and independent checks complete.
The cached comparison independently reconstructs48rows/32primary contrasts,
maximum scalar discrepancy1.74e-18. The earlier
[job snapshot](docs/research-assessments/2026-11-17-project-review/job-status.json)
is a historical snapshot taken before the final two controls completed.
[Protocol](docs/research-assessments/2026-11-16-ode-mechanism/ordinary-population-protocol.md),
[fresh check](docs/research-assessments/2026-11-16-ode-mechanism/ordinary-population-fresh.json),
[launch](docs/research-assessments/2026-11-16-ode-mechanism/ordinary-population-launch.json).

A frozen cached postprocessor waited for all producers and verifiers, then
joined the complete model/stream/mesh rows and primary paired contrasts.
The separate recursive verifier checks source joins, bootstrap intervals and
exact sign/Holm arithmetic. Both figures are now visually checked.

| Heun2048, confirmation | Ring8 pooled SW2 | Product16 pooled SW2 |
|---|---:|---:|
| State flow, midpoint training/inference |0.068|0.047|
| Free ISRU / AdamW |0.091|0.051|
| SwiGLU64/Muon, SwiGLU192/AdamW |0.105|0.034|

All native/crossed solvers and both streams remain in the
[completed comparison](docs/research-assessments/2026-11-16-ode-mechanism/ordinary-population-results/analysis-report.md).
Ring8pooled ordering favorsODEin16/16primary comparisons;3adjusted upper
bank-bootstrap bounds are negative. Product16favorsODEin4/16,none with a
negative upper bound. State flow uses about4.1timesFreeISRUdense forward matrix
work; this is not a total training FLOPs comparison or a new image candidate.
[Analysis follower](docs/research-assessments/2026-11-16-ode-mechanism/ordinary-comparison-launch.json).

## The analytic ODE correction predicts the complete field change

All four frozen models and both 4,096-input field streams are complete. Both
primary Product16 RK4 streams pass the unfitted prediction criterion. The
correction uses both solver defects and the unchanged full network.

| Weights | Selection score | Confirmation score |
|---|---:|---:|
| Ring8 midpoint |0.982|0.982|
| Ring8 RK4 |0.983|0.982|
| Product16 midpoint |0.957|0.957|
| Product16 RK4 |0.962|0.962|

Score compares squared prediction error with predicting zero change. Product16
RK4 relative RMS error is 0.196 and alignment 0.987 on both streams. Its
oracle-field MSE increase is also predicted, although generation improves.
All eight refined numerical cells qualify; original coarser-reference flags
remain unchanged. Producer/NumPy exits 0/0, independent error <=2.17e-18.
[Full results and two figures](docs/research-assessments/2026-11-16-ode-mechanism/learned-defect-field-results/analysis-report.md),
[source/protection audit](docs/research-assessments/2026-11-16-ode-mechanism/learned-defect-field-results/audit.json).

## The generation benefit survives outer-resolution changes

Four weights, two streams and all Heun127/128/129/512/2048 meshes complete.
All 720 metrics and 32 adjusted contrasts independently reproduce. Product16
RK4 weights improve with midpoint inference on every prescribed mesh.

| At Heun2048 | Native SW2 | Midpoint SW2 | Banks improving |
|---|---:|---:|---:|
| Selection |0.053|0.049|8/8|
| Confirmation |0.048|0.045|8/8|

The registered finer-mesh criterion passes. This is a same-weight solver effect;
ordinary architecture rankings require controls on these same banks.
[Complete generation results](docs/research-assessments/2026-11-16-ode-mechanism/population-resolution-results/analysis-report.md).

## Partially executed analytic correction through the sampler and target loss

The remaining link is the distributional response predicted from the analytic
correction, rather than the already measured field difference. The original
eager256-step observer took median7.232s per4,096 inputs, projecting about132
GPUhours for primary Heun2048 transport. The validated faster implementation
partially executed that study on145. Its four remaining workers are canceled,
and subsequent GPUdispatch stays paused under the new resource policy.
Original compilation gives1.240x. Exact algebraic factorization and power
reuse now pass all8x4096input comparisons and independent reconstruction,
with4.475xresident speedup. Both fresh documented invocations exit0and
all5,213source hashes remain unchanged. FP64,256steps, every bank and the
scientific equations stay fixed. Selected observer projection:28.008GPUhours
for the primary test, excluding the remaining native sampler overhead.
[Measured execution comparison](docs/research-assessments/2026-11-16-ode-mechanism/analytic-runtime-results/analysis-report.md).

The joint analytic/measured sampler kernel passes all eight learned CPUprefix
checks and linear8/128/2048controls. Both fresh documented GPUentrypoints and
independent reconstructions pass, all5,229frozen source hashes unchanged.
The original monitored queue used145physical4-7, controller1477869,
sourcefd04994. Its dispatcher is now paused; the final four active workers
were subsequently canceled by the user. Primary128banks are complete;
four2048banks are complete.
All128bank/mesh tasks and independent outputs remain required, with a future
CPUcontinuation needed. The full-source CPUfollower is source46a9f7a/5244files, with a
fresh five-command pass and unchanged packages. No final primary decision yet.
[Launch](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-launch.json),
[fresh readiness](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-fresh-summary.json),
[registered all-source trajectory follow-up](docs/research-assessments/2026-11-16-ode-mechanism/analytic-target-full-probe-control.md).
[Registered runtime preparation](docs/research-assessments/2026-11-16-ode-mechanism/analytic-transport-runtime-protocol.md).

## Runtime and preserved artifacts

Full field52369/NumPy7963 and analyses90318/56920 terminate0. Source055a860,
5,175 hashes unchanged; physicalGPU4 released after186.177s. Population29874
and all eight children terminate0; its failed collector analysis and cached
repair remain preserved. No original evaluation restarted on a timeout.

Mac04f11f75 and14541450454 environments unchanged. Only empty physical145
GPUs4-7;0-3prohibited, no foreign job touched. Reports1/2(97protected files,
11final bindings) and five native image files unchanged. CelebA160 FID50k
remains native24.304/K1 27.789/K8 28.083. No new image architecture promoted.
