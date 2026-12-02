# Round 4: a precision control for Part C

Parts A, B and C are accepted as measured. One result needs a control before I can read it.

**What I saw.** For W3 the velocity change is the same to three decimals at K = 2, 4, 8 and RK4 (0.002 to 0.013 by t, 0.007 pooled). With |p| mostly below 0.05, the true difference between one Euler step and the exact solution should be far smaller and should shrink toward a limit as K grows. A constant value across K suggests a bfloat16 rounding floor, not the solver.

**What to do.** Re-run Part C in **float32, uncompiled** (no autocast to bfloat16), on the same inputs, for:
- W3 at K = 1, 2, 4, 8 and RK4 with 8 steps;
- K1 at K = 1, 2, 4, 8 and RK4 with 8 steps.

Report the same relative changes (FFN outputs and velocity), each relative to the float32 K = 1 model, next to the bfloat16 values. Check that float32 K = 1 equals the stored model under float32 exactly. Also report, for both models, the relative difference between the bfloat16 and float32 K = 1 outputs (the pure precision effect).

Add the new numbers to `consistency.csv` (with a `precision` column, existing rows marked `bf16`) or to a new `consistency-fp32.csv`, update `results.json` and `execution.md`, and extend `verify_export.py` to cover them. No FID in this round. Keep the GPU time to a minimum; the earlier C probes took one to four minutes each.

All limits of the brief still hold.
