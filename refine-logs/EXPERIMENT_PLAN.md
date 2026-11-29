# Experiment Plan: where the ODE-FFN gap on CelebA128 comes from

**Revision 3, 30 November 2026.** This one-week version replaces revision 2 of 25 November, which was reviewed by Codex and is kept only in the local archive (`local-archive/workspace/ODE-FFN/refine-logs/`). It follows three user decisions:

- Native SwiGLU is not retrained. The new runs are compared with the existing baseline trajectory.
- The baseline is not continued past epoch 160. The main comparison is at epoch 160, with epoch 100 as a screen.
- The goal is a result that can support an independent-study write-up within one week.

**Main line, 30 November**: the professor's question on sharing and equivariance, registered in [docs/report4/sharing-equivariance/protocol.md](../docs/report4/sharing-equivariance/protocol.md) and run on Mac mini. The CelebA runs below (R1, R4) continue on Torch as the image-scale complement.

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
