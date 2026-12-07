# Review: steplr M0 (N1i-3x, N1i-12x)

8 December 2026 · Reviewer: Claude · Verdict: **accept**

- I read the diff in the worktree. The two arms reuse `mlp_init` construction; `ffn_param_groups` scales only the 24 projection matrices by 3 or 12. `OVERPARAM` now pins its three MLP arms, so earlier studies keep their definitions. The `steplr` study has no screen gate and runs epochs 20 to 160. The wrapper and the inventory edits are additive, as approved.
- Worker evidence: 25 CPU checks pass (state and RNG equal to `mlp_init`; only projection updates scale, by 3 or 12; earlier arms unchanged against `4e1e964`). On H200 the preflights had finite losses at the full rates (1.5e-4 and 6e-4). E0 was rerun and passed (24.305, 27.836). Timing reuses N1i-4x's stage seconds (speed ratios within 1 %). M0 used 0.385 GPU-h.
- I reran `submit_celeba_ablation.py --study steplr --dry-run` on the committed branch: 16 training and 16 FID50k stages, epochs 20 to 160.
- Launch: from a frozen checkout of the merged commit on Torch, under Addendum 11's 14 GPU-h cap.
