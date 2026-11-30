# Round 2: Torch preflight and E0 for the twin

Your round-1 relay process on the Mac mini died when my Claude session restarted, so I could not read your report through the script. I read your final message from the Codex log instead. If anything in round 1 was left unfinished, finish it first and say so.

## What changed

On 1 December the user removed the approval step for training on Torch and asked for short trend screens (see the new 1 December line in `AGENTS.md` and the revised Addendum 2 in `refine-logs/EXPERIMENT_PLAN.md`, both on `main`; read them there, your worktree was cut earlier). The CPU-only limit of the brief is lifted for the items below. Everything else in the brief stands.

## What to do

1. Copy your worktree to `/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201/src/` and check that its source hashes match your `cpu.json`.
2. **Preflight** for `diag_linear`, as for W1–W3: one GPU, at most 30 minutes and 50 optimizer steps, nothing kept. Record steady seconds per update, peak memory at batch 256, single-branch Heun50 seconds per batch and the GPU type.
3. **E0 with the twin source:** rescore the native and K1 epoch-160 EMA checkpoints. Each must land within 0.3 of 24.304 and 27.789.
4. Submit every Torch job with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced` in the environment. Do not edit the wrappers' `#SBATCH --account` line; the variable overrides it. Any GPU type is acceptable.
5. Write `docs/celeba128-twin-20261201/{readiness,timing,E0}.json` with the collector's `--study twin preflight` and `e0` phases, and add the exact launch commands to the README, using `SBATCH_ACCOUNT` as above.
6. Run `python -B scripts/submit_celeba_ablation.py --study twin --dry-run` again.

## Limits

- **Do not submit the training chain.** I launch it after reviewing your diff.
- Touch no other Torch job and no existing run or operations directory.
- If a job waits more than 2 hours in the queue, stop with `STATUS: BLOCKED` and the queue state.
- If E0 misses by more than 0.3, diagnose first, then stop with `STATUS: BLOCKED`.
- Do not commit, push or merge.
