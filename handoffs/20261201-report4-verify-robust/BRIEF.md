# Report4 verifier: tolerate unrelated working-tree deletions

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Follows [20261201-report4-verify](../20261201-report4-verify/REVIEW.md)

## Goal

`python3 reports/report4/verify_report.py` passes in a checkout where an unrelated tracked file has been deleted but not committed. It still fails when a file that the report build actually reads is missing.

## Context

- In the main checkout, `reports/report4/outline.md` is tracked in `HEAD` but deleted in the working tree by someone else. That change is not ours: leave it alone.
- The verifier's temporary build (`temporary_build`, around line 630) copies every path from `git ls-files` with `shutil.copy2`, so it raises `FileNotFoundError` on that deleted file and the whole check fails. In a clean checkout of `3e503c9` everything passes.

## Scope

You may change, in your worktree only: `reports/report4/verify_report.py`, and `reports/report4/verification.json` as written by the verifier.

Do not touch anything else, including `report4.tex`, `report4.pdf`, `make_artifacts.py`, `build.sh`, `data/` and `figures/`.

## Requirements

- When copying tracked files into the temporary tree, skip a tracked path that is absent from the working tree (and is not a symlink). Record the skipped paths in `verification.json` under the build check as `missing_tracked`, and print them.
- If a skipped path is one the build reads, the check must still fail with a clear message. The build reads at least: everything under `reports/report4/` except `outline.md`, every source listed in `data/evidence.json` (`sources`), and every evidence file referenced in `data/claims.json`. Use those lists; do not hard-code `outline.md`.
- Nothing else in the verifier's behaviour changes. The main-text, table, manifest and operator checks give the same results as before.

## Acceptance checks

Paste each command and its output:
1. In your worktree, unchanged: `python3 reports/report4/verify_report.py` exits 0.
2. Delete `reports/report4/outline.md` in your worktree (do not commit), run the verifier: exit 0, and `missing_tracked` lists that file. Then restore it with `git checkout -- reports/report4/outline.md`.
3. Move `docs/report4/equal-compute/results.json` aside temporarily, run the verifier: non-zero exit with a message naming that file. Restore it.
4. `git status --short` at the end shows only `verify_report.py` and `verification.json`.

## Stop conditions

Stop with `STATUS: BLOCKED` if the change would alter any check other than the temporary build, or if a requirement conflicts with the code.

## Approvals

No training, Slurm or Torch access. Do not commit, push or merge.
