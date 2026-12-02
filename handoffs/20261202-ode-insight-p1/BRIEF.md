# ODE insight, Part 1: P and the hidden flow in the trained CelebA blocks

2 Dec 2026 · Implementer: Codex · Reviewer: Claude · Protocol: [docs/report4/ode-insight/protocol.md](../../docs/report4/ode-insight/protocol.md), Part 1 (A, B and C)

## Goal

Every measurement of Part 1 exists for every listed model, in one results table per part, with the readings' inputs computed. Claude applies the readings; you do not interpret.

## Context

- The protocol fixes the models, weights, inputs and measurements. Do not change it.
- Checkpoints on Torch under `/scratch/zz5070/ODE_FFN/runs/celeba/`:
  - K1 `20261114-b16-isrud-w1200-k1-s0/` (milestones 20–160, and an `operators/` folder of earlier per-epoch snapshots);
  - R1 `20261201-linear-w1200-s0/`; W1 `20261201-shared-w1536-s0/`; W2 `20261201-lowrank-w2048-r192-s0/`; W3 `20261201-diag-w3071-s0/`; W3 twin `20261201-diag-linear-w3071-s0/`; W2 twin `20261201-lowrank-linear-w2048-r192-s0/` (milestones to 120 only).
  - Initial operators: `operators-0000.pt` where present; for K1 and R1, rebuild the initial model from the recipe with seed 0 (construction is deterministic; verify against any recorded initial fingerprint you find) or use K1's earliest operator snapshot, and say which.
- Model construction and EMA loading: `util/celeba_ablation.py` (`recipe`), `util/midpoint_eval.py` (`ema_model`), `ffn.py`. FID: `scripts/celeba_ablation_stage.py` (`score`) and `engine_jit.evaluate`; for FID10k pass 10,000 images with the same sampler, seed and reference.
- Training inputs: the data pipeline used in `main_jit.py`/`engine_jit.py` (CelebA center crop, noise scale 0.5); build x_t at the fixed t values listed in the protocol rather than sampling t.

## Scope

Create, in your worktree:
- `studies/ode_insight_20261202/` (analysis code and a small check), or under `scripts/` if it must import the trainer modules; keep it separate from the training code and do not change `ffn.py`, `model_jit.py`, `engine_jit.py` or `main_jit.py`.
- `docs/report4/ode-insight/`: `operators.csv`, `flow.csv`, `consistency.csv` (or JSON equivalents), `results.json` (hashes, configuration) and `execution.md`, plus up to three descriptive figures (operator norms and eigenvalue real parts against epoch; update size r against t; consistency against K). Do not edit `protocol.md`.

Raw outputs go under `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/` on Torch. Read existing checkpoints only; write nothing into any run directory.

## Requirements

- Use the EMA 0.9999 weights for all measurements, and record each checkpoint's SHA256.
- **A** at initialization and every available milestone, per block (12) and flow (2; W1 has one shared operator per block): the protocol's operator statistics, in float64.
- **B** at epochs 100 and 160: the protocol's activation statistics per block, flow and t, from 2,048 fixed training images (fixed list, fixed noise seed).
- **C** for K1 and W3 at epoch 160: K ∈ {1, 2, 4, 8} Euler substeps and RK4 with 8 steps at inference. Check that K = 1 reproduces the stored model's outputs exactly. Report relative output changes per block and for the network's velocity prediction, and FID10k for K1 at K = 1 and K = 8.
- One GPU per job, account via `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`, time limits from a short measured probe plus 50%. List every job ID and its GPU time in `execution.md`.

## Limits

- No training, no change to any existing run or record, no other job touched.
- Do not commit, push or merge.

## Stop conditions

`STATUS: BLOCKED` with numbered questions if a checkpoint is missing or fails its hash or identity check, K = 1 does not reproduce the stored model, or a requirement conflicts with the code or the records.
