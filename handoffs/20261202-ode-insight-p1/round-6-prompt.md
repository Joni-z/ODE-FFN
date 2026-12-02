# Round 6: the solver-trained control (Amendment 1)

Part 1 is accepted, committed on your branch and merged. Read Amendment 1 at the end of `docs/report4/ode-insight/protocol.md` in your worktree. It fixes the measurement and the readings. Do not interpret the result.

1. Find the CelebA model trained with four midpoint steps at epoch 160 (`docs/report4/celeba128-midpoint/paired-results.json` records its checkpoint and SHA256). Verify the hash and use EMA 0.9999.
2. Uncompiled, on the Part B inputs: 2, 4, 8 and 16 midpoint steps and RK4 with 8 steps. Give the relative change of each FFN output and of the velocity against 4 steps, in float32, within one job. Four steps must reproduce the stored model exactly.
3. FID10k at 2, 4, 8 and 16 steps, with the sampler, seed, reference and precision of the K1 pair. Run all four on one GPU type and record it.
4. Use any GPU type and `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. Set time limits from a short probe plus 50%. If the projected total exceeds 5 GPU-hours, stop and report.
5. Write `docs/report4/ode-insight/midpoint-consistency.csv`, extend `results.json`, `execution.md` and `verify_export.py`. Do not edit `README.md` or `protocol.md`.

All limits of the brief still hold: existing checkpoints are read only, no training, no commit, no push, no other job touched.
