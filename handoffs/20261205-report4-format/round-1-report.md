STATUS: DONE

## Changes

The [Report4 draft](../../reports/report4/report4.pdf) has three main pages and four lettered appendices. All nine tables and both figures keep their original numbers and captions.

| Changed or created file | Change |
|---|---|
| `reports/report4/report4.tex` | Adopted Report3’s preamble, four-line title block, section headings and lettered appendices. Set the P1 collapse and Euler map as short displays. |
| `reports/report4/report4.pdf` | Rebuilt the seven-page draft. |
| `reports/report4/README.md` | Added Report3’s reading guide and source/build structure, with draft status. |
| `reports/report4/EVIDENCE.md` | Created a 17-row claim-to-source map identifying the comparison behind each result. |
| `reports/report4/make_artifacts.py` | Emits captions below the tables and writes the image learning-rate table separately so it can appear on the page with its trajectories. |
| `reports/report4/data/celeba-tables.tex` | Full image scores in Appendix A. |
| `reports/report4/data/lr-table.tex` | Created from the second table formerly in `celeba-tables.tex`. |
| `reports/report4/data/synthetic-tables.tex` | Moved captions below the tables and moved the explanatory note into the main text. |
| `reports/report4/data/sharing-table.tex`, `reports/report4/data/compute-table.tex` | Moved captions and labels below the tables. |
| `reports/report4/data/references.tex` | Grouped the linear-factor literature with its references and retained the unverified textbook qualification. |
| `reports/report4/verify_report.py` | Checks the Report3 preamble, printed title, section locations, A–D page starts, appendix captions, and main-text references to the relocated ranking and fold scan. Checks the ranking and rate table in their new locations. |
| `reports/report4/data/claims.json`, `reports/report4/verification.json` | Regenerated occurrence locations, verification results and the PDF checksum. |
| `handoffs/20261205-report4-format/round-1-report.md` | This handoff. |

**What moved.** Section 5 now cites the ranked FID table in Appendix A. Section 4 cites the fold plot in Appendix B. The all-model FID table and the E4/E2 interventions share Appendix A. The learning-rate table moved to Appendix B with both plots and the K1-4x screen note. The synthetic shell definitions and the model-selection qualification moved from the supporting pages to Sections 3 and 5. The selected references moved from the image page to Appendix C, and the link to the derivations and experiment index moved to the end of Appendix D. The Addendum 10 result remains in Section 5.

## Checks

From the assigned worktree at `1eedde0d00f1d16507ea9d1a65ac8fd9098c5276`:

- `bash reports/report4/build.sh` exited 0 using Tectonic.
- `python3 -B reports/report4/verify_report.py` exited 0. Its final output was

  ```text
  3 main + 4 supporting pages; 22 embedded fonts
  Main-page vertical fill: 99.7%, 100.0%, 98.2%
  49 appendix numeric occurrences match
  538 supporting table cells match; 7 clean-build page renders match
  152 of 152 main-text numbers match.
  ```

- Compared the expanded TeX with `git show HEAD:reports/report4/report4.tex` and its original inputs. All nine table bodies and eleven captions match verbatim. Both figure paths match. All 204 marked occurrences match by key, printed value and multiplicity, including the three bibliography years. The 145 full-precision claim records, each with its source, are identical. Reclassification is 167 + 34 → 152 + 49 main/appendix occurrences.
- Rendered all pages with `pdftoppm -r 108 -png reports/report4/report4.pdf "$render_dir/final"` and inspected each. Read-only renders of Report3 pages 1 and 4 used `pdftoppm -f 1 -l 1` and `pdftoppm -f 4 -l 4` at the same resolution. The title, subtitle, affiliation and date have the same vertical positions in both reports. Section 1 begins at (61.200, 183.573) pt in both, and Appendix A begins at (61.200, 60.596) pt in both. All appendix captions appear below their tables or plots. The clean build also reproduced all seven page images and the extracted text.
- In-memory verifier checks rejected an injected main-text float, a caption above its graphic, an altered ranked FID and an unbound main-text number. All 14 README and 50 evidence-map links, including their local heading anchors, resolve.
- `git diff --check` and `git diff --exit-code -- reports/report1 reports/report2 reports/report3 docs refine-logs reports/report4/data/evidence.json reports/report4/data/k1-4x.tex reports/report4/figures reports/report4/report_data.py` both exited 0.

## Questions

None.

## Notes

The draft is ready for coordinator review. The PDF SHA-256 is `7ee746a1604098a8d40af61734dca216eb5629d32da31c9eb46e7d7f6a7eb290` in the [verification record](../../reports/report4/verification.json). The worker made no commit, push or merge.
