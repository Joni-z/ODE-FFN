# Round 2: update the claims for the revised prose

Thank you. I checked your main finding myself from `docs/report4/sharing-equivariance/results.csv`: Shared leads all four comparators in every bank at 6k, 18k and 20k only. You were right on all six mismatches and on the R1 initialization point.

I have edited the draft **in your worktree** (these edits are mine; do not revert them):

- `reports/report4/report4.tex`, seven changes:
  1. Section 1: "the advantage itself is not stable across checkpoints" (was "appears only at the last two sampled checkpoints").
  2. Section 1 setup: width 64 for the ODE variants; the midpoint reference trains 20,000 updates and compute-matched controls train longer; SW2 pooled over eight banks of 4,096 in Section 3 and four banks of 32,768 in Section 2.
  3. Section 2: against independent stages the advantage lies between −0.012 and +0.001 from 10k to 16k, and the shared model leads all four comparators in every bank only at 6k, 18k and 20k.
  4. Section 2 conclusion: "that result is not stable across the checkpoints of one seed".
  5. Section 4: "Two controls each change one thing".
  6. Section 4: "Three restrictions of P_i stay within K1's parameter count".
  7. Section 5: "the operators that W1–W3 saved at initialization and that all four runs saved at the eight milestones".
- `reports/report4/make_artifacts.py`: the CelebA FID caption adds "Dashes: not part of the matched comparison."
- I reran `build.sh`, so `data/celeba-tables.tex`, `figures/celeba-fid.pdf` and `report4.pdf` are regenerated.

Please:

1. Update `verify_report.py` and `data/claims.json` for the revised text. Map the new numbers to raw sources: "6k, 18k and 20k" and "all four comparators in every bank" to `results.csv` (`original_banks_above_shared` = 4 for all four comparators at exactly those steps, and fewer than four comparators at every other sampled step); "four banks of 32,768"; "eight banks of 4,096". The R1 initialization check should now pass against the revised Section 5 sentence: W1–W3 have `operators-0000.pt` (see `docs/celeba128-width-20261130/results.json`), and all four runs have the eight milestone checkpoints.
2. Rerun `python3 reports/report4/verify_report.py`. Everything must pass, with the readme-only and estimate claims listed as before.
3. Report as in round 1. If any number in my revised text is still wrong, stop with `STATUS: BLOCKED` and list it; do not edit `report4.tex` yourself.

The scope, approvals and stop conditions of the brief are unchanged. Do not commit.
