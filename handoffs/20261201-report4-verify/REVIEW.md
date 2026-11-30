# Review: Report4 independent number check

1 Dec 2026 · Reviewer: Claude · **Verdict: accept**

Two rounds. Round 1 built the verifier and stopped correctly on six main-text statements that did not match their raw sources, plus one wrong statement about saved operators. I confirmed the findings, revised the prose in the worktree, and round 2 mapped the revised text.

## What round 1 found, and what I changed

| Draft statement | Raw evidence | Revision |
|---|---|---|
| The Ring8 sharing advantage "appears only at the last two sampled checkpoints" | `results.csv`: Shared leads all four comparators in every bank at 6k, 18k and 20k (I recomputed this from `original_banks_above_shared` and `original_pooled_sw2_minus_shared`) | "not stable across checkpoints"; 6k, 18k and 20k named. The same overstatement in the sharing README and STATUS is corrected too |
| Synthetic setup: width 64, 20,000 updates, eight banks of 4,096 | SwiGLU on Product16 is width 192; compute-matched controls train 35,049–83,609 updates; the sharing study pools four banks of 32,768 | Width 64 for the ODE variants; the midpoint reference trains 20,000 updates; both bank layouts stated |
| "Two controls each remove one component" | R4 keeps the full SwiGLU and only narrows it | "each change one thing" |
| "Three restrictions keep K1's parameter count" | W1 and W2 have 130,347,264 parameters, K1 130,402,560 | "stay within K1's parameter count" |
| R1 saved its operators at initialization | Only W1–W3 have `operators-0000.pt`; R1 has the eight milestones | Section 5 sentence corrected |

The CelebA FID caption now explains the dashes at epochs 60 and 80.

## What I checked

- **Reran** `python3 reports/report4/verify_report.py` in the worktree: exit 0. 160 of 160 main-text numbers match; 163 table cells match; the temporary build reproduces the three tables byte for byte and the CelebA figure pixel for pixel; 6 pages, 17 embedded fonts, no box or reference warnings.
- **Claim map:** spot-checked `0.402`, `0.213`, `71%`, `4,723,198`, the 10k–16k range and the 6k/18k/20k steps in `data/claims.json`. Each points to a raw JSON or CSV value with its formula.
- **Side effects:** the verifier writes only `verification.json`. Its build runs in a temporary copy made from `git ls-files`, so untracked files cannot leak in. No network, Torch or model code.
- **Scope:** only `reports/report4/` changed. Codex did not edit `report4.tex`; the prose edits are mine.

## Notes

- Three statements remain `readme_only` (the plan's one twin run and its two comparisons) and one is an estimate (6.5 GPU-h, from W3's measured 6.461). They describe the proposal, not a result.
- The draft is still a draft. Finalization is the user's decision.
