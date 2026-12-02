# Round 5: release the GPU type for the float32 control

I interrupted round 4 while it was only waiting on the queue. The user asked to release the GPU type now. Slurm refused to change the pending jobs in place, so they need resubmission.

## What to do

1. Look at jobs `25387149` (K1) and `25387151` (W3) first.
   - A job that is already running or finished stays. Use its result.
   - A job that is still pending: cancel it, then resubmit it with `--constraint='a100|h100|h200|l40s|rtx6000|b200'` and the account you already use. Scale the time limit for the slowest card type (your timing is from an A100; an L40S is about 1.6 times slower).
   - Keep the old ledger files: rename them and record the cancelled IDs and the reason in `execution.md`. Cancel no other job.
2. Stop or restart your own waiting processes as needed, so that nothing submits or exports twice.
3. `precision_export.py` requires the new bfloat16 denominators to equal the accepted Part C values exactly. Those came from A100s, so that check cannot hold on another card type.
   - On an A100, keep the exact check.
   - On another card, record the GPU type and the relative difference of each denominator, require it to be at most 1e−2, and report the largest one. If it is larger, stop.
   - Say in `execution.md` that this check was relaxed, why, and for which model.
4. These checks do not change on any card: float32 K = 1 equals the stored model under float32 exactly, and every float32 solver comparison is made within one job.
5. In the tables, do not compare a float32 number from one card with a bfloat16 number from another without naming both cards. The bfloat16-against-float32 K = 1 difference is measured inside each job, so it is the clean precision effect.

Then finish round 4: export, update `results.json`, `execution.md` and `verify_export.py`, and report.

All limits of the brief still hold.
