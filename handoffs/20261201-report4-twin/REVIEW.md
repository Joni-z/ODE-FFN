# Review: Report4 with the twin screen

1 Dec 2026 · Reviewer: Claude · **Verdict: accept**

- Round 1 stopped correctly: my brief said the continuation would cost about 2.5 GPU-h, but the evidence gives two training stages and three FIDs, 3.503 GPU-h on L40S. Round 2 uses 3.5 and binds the formula.
- The two new passages match my prose apart from that number. The twin equation and the Limitations paragraph are unchanged.
- I reran `verify_report.py` in the worktree: `RESULT PASS`, 171 of 171 main-text numbers, 188 table cells, six pages, hypothesis on page 3.
- Figure 3 gains a panel with the twin and W3 at epochs 20 to 100. On its linear axis the epoch-80 and epoch-100 points overlap visually; the numbers are in the text and the table.
- The README now says the Ring8 advantage "varies across checkpoints" instead of "appears only at the last two sampled checkpoints". This matches the main text, which lists 6k, 18k and 20k.
