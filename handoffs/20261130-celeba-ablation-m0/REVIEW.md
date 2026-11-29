# Review: CelebA128 ablation M0 (R1 and R4)

30 Nov 2026 · Reviewer: Claude · **Verdict: accept**

Round 1 was interrupted at the user's request before any change was final. Round 2 narrowed the scope to R1 and R4 after the user dropped R2 and R5. The diff contains no R2 or R5 code.

## What I checked

- **`ffn.py`:**
  - `LinearLayer` computes y + Py with the same single `nn.Linear` as `ISRU_DLayer`. Inside `TwoFlowFFN` it is built in K1's order, so its initial tensors equal K1's.
  - `swiglu_narrow` builds JiT's `SwiGLUFFN` with constructor argument 1800, giving an inner width of 1200. It applies Xavier-uniform weights and zero biases inside `fork_rng`, matching `initialize_weights`.
  - `--ffn swiglu` is untouched.
- **`main_jit.py`:** the resume checks moved unchanged into `check_resume_ffn`, which the stage script reuses.
- **`scripts/celeba_ablation_stage.py`:**
  - Training runs without online evaluation and leaves `checkpoint-last.pth` after each 20-epoch stage. The stage hard-links it to an immutable `checkpoint-NNNN.pth`, and the trainer's atomic replace leaves that link intact.
  - FID loads EMA 0.9999 through `util/midpoint_eval.ema_model` with the single-branch Heun50 sampler, seed 0 and 50,000 images.
- **`scripts/submit_celeba_ablation.py`:** refuses to submit unless:
  - the checkout is clean and committed;
  - every source hash matches `readiness.json`, and readiness passes for native, R1 and R4;
  - E0 passed within 0.3 for both arms;
  - each arm's projection is ≤ 15 GPU-h.

  The graph has 2 × 8 chained training stages, and each FID job depends only on its own milestone.
- **Recipe** (`util/celeba_ablation.recipe`): identical to the `celeba128` branch of `slurm/celeba.slurm`. That is noise scale 0.5, base LR 5e-5, batch 256, five warmup epochs then constant LR, EMA 0.9999/0.9996, CFG 0, Heun50 and seed 0.
- **Records:**
  - E0: native 24.303465 against 24.303568 on an H100; K1 27.784140 against 27.788681 on an L40S. Both use the historical GPU types.
  - CUDA preflights passed on A100s.
  - Projected cost: R1 9.892 GPU-h, R4 9.461 GPU-h.

## Reruns

On Mac mini I reran `tests/check_celeba_ablation.py --device cpu` and `tests/check_celeba_ablation_schedule.py`:
- every check passed;
- the CPU record equals Codex's `cpu.json` apart from timing.

## Notes

- **P trajectories.** `util/misc.save_operators` saves per-epoch P only for `isru_d` and `midpoint`. R1's P is therefore recorded at the eight full milestone checkpoints and at initialization, not every epoch. Extending it would change a hashed source file and void the readiness proof, so I left it as is.
- **Time limits.** Stage limits come from A100 timing plus 50%. On an L40S, a 20-epoch native stage takes about 38 minutes plus setup, inside the 77-minute limit. If a stage times out, dependents are cancelled (`--kill-on-invalid-dep`), and the ledger needs a manual resubmission.
- **Approval.** The user approved both 160-epoch runs on 30 Nov ([plan](../../refine-logs/EXPERIMENT_PLAN.md)).
