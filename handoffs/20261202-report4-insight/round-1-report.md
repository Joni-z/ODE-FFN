STATUS: DONE

## Changes

- `reports/report4/report4.tex` qualifies the W3 twin comparison, credits the 71% gap recovery to width and reports Gexp’s +0.783 FID within the 1.0 margin. A 122-word paragraph at the end of Section 4 reports the five ODE findings. Section 5 retains the hypothesis and drops the promise to extract the operators.
- `reports/report4/verify_report.py` binds the new numbers to the ODE insight receipts, checks the registered readings and prints the matched count. `reports/report4/data/claims.json` lists the resulting 230 numerical claims.
- `reports/report4/make_artifacts.py` and `reports/report4/data/evidence.json` bind the seven ODE insight CSV and JSON inputs by SHA256.
- `reports/report4/report4.pdf` is the rebuilt draft. `reports/report4/verification.json` records the verification results. `reports/report4/README.md` indexes the findings and updated claim count.
- Created `handoffs/20261202-report4-insight/round-1-report.md` for this handoff.

## Checks

- `bash reports/report4/build.sh` exited 0. `pdfinfo reports/report4/report4.pdf` reported six letter-size pages. The TeX preamble matches the base revision byte for byte, with 11 pt body type and margins of 0.85 in horizontally and 0.65 in vertically.
- `python3 reports/report4/verify_report.py` exited 0. Its final line was `RESULT PASS (230/230 main-text numbers matched)`. All 310 table cells matched. The clean rebuild reproduced all three tables byte for byte, the CelebA figure pixel for pixel and all six pages of text. It reported 17 embedded fonts and no layout or reference warnings.
- `pdftoppm -r 116 -png reports/report4/report4.pdf reports/report4/.review-pages.EOH9GzWD/final` exited 0. Inspected all six rendered pages. The findings and hypothesis fit on page 3. Tables, figures, captions and page numbers fit on pages 4–6.
- `git diff --check` exited 0. The worktree contains the files listed above, all unstaged.

## Questions

None.

## Notes

The first build ran to seven pages. The permitted cut reduced the paragraph on the two near-margin verdicts to one sentence. It retains the failed width prediction, both contrasts and the measured GPU variation. It drops the repeated width comparisons and the discussion of how a different GPU could change either verdict. All six W3 twin continuation contrasts remain in Section 4. No deviation from the brief.
