STATUS: DONE

## Changes

The report now has three text pages and seven supporting pages, down from three plus ten in round 1. All eight figures remain. The final page is the bibliography. [Round 2 PDF](../../reports/report4/report4.pdf)

- Section 1 answers the three project questions in order and states which conclusions follow from a registered comparison, a measurement or a proof. Section 3.2 opens with the registered epoch-160 result. The linear-factor block R1 beat the plain MLP N1 by 3.814 FID at the base rate. The matched higher-rate advantage was 1.487. The algebra establishes the exact merger. The measured step amplification is consistent with the FID ordering, and the explanation still awaits H1.
- Section 3.3 gives the fold argument for a bounded smooth perturbation of the identity and its implications for a composition of steps. A negative determinant certifies a collision. M4 and W1 had no sampled fold. W2 folded in one of 24 maps at epoch 160.
- Pages A–D display the figures. Page E gives the model glossary and complete screen and final scores. Page F gives the training contrasts, a numeric fold table and the tuned ODE-to-ordinary ratios for both family-selection rules. Page G groups the references by topic and links the repository derivations and qualifications once.
- Removed the appendix comparison-and-qualification table, merger calculation, solver and rate-selection paragraphs, fold-scan explanation, glossary and recipe paragraphs, and commentary about sharing. Removed the full solver and rate grids and the four earlier sharing, follow-up and compute tables from the PDF. The figures retain the plotted observations. Replaced former Table 5 with counts for the five model/checkpoint combinations discussed in the text. The detailed tables, source records and qualifications remain accessible through the [evidence index](../../reports/report4/EVIDENCE.md).
- The verifier distinguishes the printed table cells and claim keys from the detailed repository tables and underlying numeric records. It checks the registered base-rate verdict, both new tables against independently summarized evidence, appendix contents, caption length in the rendered PDF, and page order.

### Round 2 file inventory

| Change | Directory | Files |
|---|---|---|
| Updated | `reports/report4/` | `report4.tex`, `report4.pdf`, `README.md`, `EVIDENCE.md`, `make_artifacts.py`, `verify_report.py`, `verification.json` |
| Updated | `reports/report4/data/` | `celeba-tables.tex`, `references.tex`, `claims.json` |
| Added | `reports/report4/data/` | `folds-table.tex`, `ratios-table.tex` |
| Added | `handoffs/20261205-report4-requirements/` | `round-2-report.md` |

## Checks

- `bash reports/report4/build.sh` and `python3 -B reports/report4/verify_report.py` exited 0. Final verifier output is reproduced below. The independent build matched 17 generated files, the extracted PDF text and all ten rendered pages.
- `pdftoppm -r 133 -png reports/report4/report4.pdf reports/report4/.round2/final/page` exited 0. I inspected all pages, including the equation, figure labels, faces, table values, captions, bibliography and footers. The four experiment sections have a purpose, method, observation and figure citation. H1 and H2 end page 3. Every exhibit caption occupies two or three lines.
- Seven in-memory rejection checks passed. The verifier rejected a changed 3.814 gap, an unbound main-text number, a paragraph between exhibits, prose inside a figure, a changed W2 fold count, a changed Ring8 ratio and a four-line caption.
- Compared the full-precision values, source paths and calculation descriptions with `git show HEAD:reports/report4/data/claims.json`. All 145 records in the pre-rewrite report are preserved. Of the 168 underlying quantitative records in this draft, 85 keys occur in its text, captions, references or explicitly bound table cells. Independent checks cover all 191 printed table cells. All 11 files in the figures directory matched their round-1 hashes.
- The local links in the README and evidence index resolve. `git diff --check` and `git diff --exit-code HEAD -- reports/report1 reports/report2 reports/report3` exited 0.

Final verifier output

~~~
3 main + 7 supporting pages; 29 embedded fonts
Main-page vertical fill: 100.0%, 98.3%, 95.8%
8 figures checked against the underlying observations and sample coordinates
44 appendix numeric occurrences match; all 12 captions fit within three lines
191 supporting table cells match; 10 clean-build page renders match
67 of 67 main-text numbers match.
~~~

Final PDF SHA-256 `56b10d28d87d982e0bd2a7b61c173564cf75e872c89d8237e208b5de90c30f6e`. [Machine-readable verification](../../reports/report4/verification.json)

## Questions

None.

## Notes

Round 2 used the existing observations and sample files and submitted zero Torch jobs. The worktree is uncommitted at base `82d25e0dd993d2e7ef252fce9899c4fb02b36819`. Independent review and user finalization are pending.
