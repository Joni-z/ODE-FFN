# Review: Report4 verifier robustness

1 Dec 2026 · Reviewer: Claude · **Verdict: accept**

## What I checked

- **Diff:** only `verify_report.py` and its `verification.json`. Tracked paths absent from the working tree are recorded before any evidence is read, skipped in the temporary build and listed as `missing_tracked`. The check still fails when a missing path is a non-Markdown file under `reports/report4/`, a source in `data/evidence.json`, an evidence file cited in `data/claims.json`, or the early K1 FID curve the verifier reads.
- **Codex's three cases:** unchanged worktree passes; deleting `outline.md` passes and lists it; moving `docs/report4/equal-compute/results.json` aside fails with that file named.
- **Rerun in the main checkout**, where `reports/report4/outline.md` is deleted but not committed: `missing_tracked` lists it, 160 of 160 numbers match, the temporary build passes, `RESULT PASS`. Before this fix the same run failed with `FileNotFoundError`.
- The other checks and counts are unchanged from round 2 of [20261201-report4-verify](../20261201-report4-verify/REVIEW.md).
