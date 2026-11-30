# Round 4: collect, check, draw and report

Round 3 was interrupted by me while it was only waiting on the evaluation queue. The queue ran detached and has now finished. Nothing was lost.

## State I verified at 18:55 on 30 November (Mac mini time)

- `queue/events.jsonl` has 418 `start` and 418 `exit` records, every exit code is 0, and a final `collection` record with code 0.
- 400 `result.json` files exist under `evaluation/`.
- No dispatcher or `evaluate_cell.py` process is running.

Check this yourself before relying on it.

## What to do

Finish the brief. Its requirements and the protocol are unchanged.

1. **Completeness.** Confirm that all 20 runs reached 20,000 updates and that every scheduled evaluation exists (field metrics every 1,000 updates; original and projected SW2 at the cadence you ran). List every gap.
2. **Collect.** Write or verify `docs/report4/sharing-equivariance/results.csv` and `results.json` as the brief specifies: one row per (law, model, step), full precision, bank-level SW2 columns, and hashes for checkpoints, arrays and source files. If the dispatcher's automatic collection already wrote them, verify them against the raw receipts instead of trusting them.
3. **Acceptance checks.** Run every check in the brief and report each result with its number:
   - the Ring8 arrays are reproduced bitwise, each oracle matches `GaussianMixture.velocity`, and the Ring8 oracle is C8-equivariant to 1e-9;
   - the decomposition residual is below 1e-10 relative at every evaluation (report the largest);
   - the Ring8 20k endpoints against `comparison.json` (bitwise, or the largest parameter difference and the SW2 next to the archived value);
   - the independent NumPy recomputation of the pooled SW2 for the five Ring8 20k endpoints and one checkpoint of each broken law, to within 1e-12.
4. **Figures.** The three descriptive figures of the brief, under `docs/report4/sharing-equivariance/figures/`.
5. **`execution.md`.** Commands, timing, host, the float32 rounding order from round 3, the interruption of round 3, and every deviation.

Do not interpret the results and do not apply the protocol's decision rules. I do that.

## Limits

- Mac mini only, at most three CPU workers. Nothing on Torch or 145.
- No new run, law, model or evaluation setting. If an evaluation is missing, report it; do not rerun it without asking.
- Never overwrite a completed raw output.
- The round 3 standing rule still holds: handle and record pure numerical-representation issues that reproduce the archived Ring8 values exactly; stop and ask about anything that changes what is measured or judged.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
- Another task's jobs are queued on Torch (`25130927`, `25146896`). Leave them alone.

End with the usual report.
