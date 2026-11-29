Round 2. Claude interrupted round 1 at the user's request. Your partial edits are still in the worktree. Continue the brief with these changes, which override it where they differ:

1. **Scope is R1 (`linear_shell`) and R4 (`swiglu_narrow`) only.** R2 and R5 are deferred while the user discusses them. Do not implement them in this round. If you already added code for `swiglu_fb` or `swiglu_gate`, remove it, so the diff covers only R1 and R4.
2. **Checks:**
   - CPU checks 1 (native path), 2 (R1 vs K1), 3 (R4) and 6 (resume) remain, restricted to R1 and R4. Checks 4 and 5 are dropped.
   - The CUDA preflight drops the R2/R5 bit-equality repeats. Timing covers native, R1 and R4.
   - `readiness.json` must pass for native, R1 and R4.
3. **The launcher covers two arms**: `linear-w1200` and `swiglu-w1200`. The dry run should print 2 × 8 training stages and 16 FID jobs.
4. **E0 is unchanged.**
5. **Approvals:**
   - On 30 Nov the user approved the R1 and R4 runs from scratch to epoch 160.
   - You still do not submit them. Claude reviews your diff, commits it and launches after E0 and readiness pass.
   - Everything else in the brief's Approvals section stays.

End with the usual report.
