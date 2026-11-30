# Round 3: keep waiting for the dense K1 E0

Answer to question 1: **yes.** Monitor the same two jobs, `25130927` and `25146896`, and collect the first completed K1 replay.

## What I found on Torch at 10:52 UTC

- The cluster is saturated: every GPU in `a100_tandon`, `h100_tandon` and `l40s_public` is allocated.
- Jobs ahead of ours (higher priority, waiting on Priority or Resources): 18 on `h100_tandon`, 52 on `a100_tandon`, 359 on `l40s_public`.
- Starts in the last three hours: 22 on `h100_tandon`, 26 on `a100_tandon`. A job with priority 11367 started on `a100_tandon`; ours has 11627.

So the duplicate should start within a few hours. Nothing is wrong with the jobs.

## What to do

1. Submit nothing new. Cancel nothing while both jobs are pending.
2. Poll no more often than every 10 minutes.
3. When the first K1 replay completes, apply the rule from round 2: use it, and cancel the other job only if it is still pending.
4. The gate is unchanged: the K1 FID must land within 0.3 of 27.789.
5. Finish `E0.json` so that the launcher's own gate (`validate` in `scripts/submit_celeba_ablation.py`) accepts it from a clean committed checkout. Keep the raw receipt on Torch and record its path, the job id, the GPU type and both jobs' fates.

## Limits

- Do not change any file that `source_hashes(root, 'width')` covers. Changing one would void the CPU and CUDA receipts. If collecting the duplicate's receipt needs such a change, stop with `STATUS: BLOCKED` and say exactly what would change.
- If neither job has started by **1 December 10:50 UTC**, stop with `STATUS: BLOCKED` and the queue state.
- If the FID misses by more than 0.3, diagnose first, then stop with `STATUS: BLOCKED`.
- The brief's approvals and prohibitions still hold: no 160-epoch submission, no commit, no push, and leave the sharing evaluation queue on the Mac mini alone.
