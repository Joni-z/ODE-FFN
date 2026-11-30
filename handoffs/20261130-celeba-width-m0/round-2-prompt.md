# Round 2: finish the dense K1 E0

Answer to question 1: **yes, continue.** Everything else in round 1 stands; do not redo it.

## What to do

1. Keep job `25130927` in the queue.
2. Submit one duplicate of the dense K1 E0 that is not pinned to L40S. Use the same source copy, checkpoint, seed, sampler and reference, and the general GPU constraint that `slurm/celeba_width.slurm` already carries (`a100|h100|h200|l40s|rtx6000|b200`). The earlier E0 showed at most 0.005 FID between card types, so the card type does not need to match the old replay.
3. Use whichever of the two jobs finishes first. Then cancel the other one **only if it is still pending**. If both have started, let both finish and record both.
4. The gate does not change: the K1 FID must land within 0.3 of 27.789. Record the job id, the GPU type and both jobs' fates in `E0.json`, and set its status.
5. Update `readiness.json` and the README if they refer to the E0 state.

## Limits

- You may cancel only `25130927` or its duplicate. Touch no other job.
- If neither job has started 6 hours after you submit the duplicate, stop with `STATUS: BLOCKED` and the queue state.
- If the FID misses by more than 0.3, diagnose first, then stop with `STATUS: BLOCKED`.
- Change no code in this round unless the E0 collection itself needs it. If it does, list every changed file.
- The approvals and prohibitions of the brief still hold: no 160-epoch submission, no commit, no push, and leave the sharing evaluation queue on the Mac mini alone.
