# Review: Addendum 10 evidence and the Report4 update

5 Dec 2026 · Coordinator: Claude · Worker: Codex (Orca `ctx_5e6ba999a36a`) · **Accepted with edits**

- **Read:** the round report, the README additions of both evidence folders, the full text of the main pages and pages 3 and 5 as images. The collector and test diffs were not read line by line; the worker reports 34 passing collector tests.
- **Checked:** the FID receipts on Torch were read by the coordinator before this round and match the evidence (K1-4x 28.953 / 26.526 / 24.586, R1-4x 29.070 / 26.209 / 24.234), and all five contrasts match the plan's outcome table.
- **Edits by the reviewer:** a Section 1 sentence that put the midpoint fold scan on the synthetic tasks was split; the symmetry verdict of Section 2 and the AdamW caveat of P9 were restored; P8 and P9 are labelled as derived after the results where they are used; Section 5 now names contrast B (K1-4x better than N1i-4x by 1.135) and that R1-4x led N1i-4x by more. Five sentences were shortened to keep three main pages.
- **Not done:** the optional K1-4x fold scan at 120 to 160 needs an H100 allocation and was skipped. Figure 1 states that its K1-4x scan ends at epoch 100.
- **Rerun by the reviewer:** `build.sh` and `verify_report.py`: 3 + 4 pages, 167 of 167 main-text numbers, 34 supporting numbers, 538 table cells, 7 page renders.
- The report date is now 5 December, the date of its last result.
