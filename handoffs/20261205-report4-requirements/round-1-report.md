STATUS: DONE

## Changes

Base was `82d25e0dd993d2e7ef252fce9899c4fb02b36819` in the assigned worktree. The report remains a draft for review.

- Rewrote the three narrative pages in `reports/report4/report4.tex`. The first section answers the image-quality, training-mechanism and flow questions in order. Each conclusion identifies its evidence and links to its figure. The reply to the professor covers the three symmetry tests and the matched-compute qualification. The four experiments state their purpose, method and observation. H1 and H2 end the text as prospective tests.
- Replaced the standalone ranking table with the sorted chart. Every endpoint remains in the glossary and complete score table. Moved screen exceptions, the continuation ledger, the sign-step calculation, solver qualifications and the diagnostic results beside their data. The older sharing and compute tables, measured image trajectories, proof qualifications and references are retained. All 145 original empirical/protocol keys, full-precision values, source paths and derivation descriptions agree with the base revision.
- Updated the glossary, quantitative bindings, figure recipes, source index, README and verification report. Paired Ring8 examples use a fixed prefix of the same confirmation bank. A fresh CPU replay of every sample in all four full banks exactly matched the archived coordinates.

### File inventory

| Change | Directory | Files |
|---|---|---|
| Added | `docs/report4/report4-figures/` | `K1-4x.png`, `N1.png`, `R1-4x.png`, `celeba-examples.json`, `native.png`, `ring-examples.csv`, `ring-examples.json` |
| Added | `handoffs/20261205-report4-requirements/` | `round-1-report.md` |
| Added | `reports/report4/figures/` | `faces.pdf`, `rank.pdf`, `rate-grid.pdf`, `rate.pdf`, `sharing.pdf`, `solver.pdf` |
| Added | `scripts/` | `report4_celeba_examples.py`, `report4_ring_examples.py` |
| Updated | `reports/report4/` | `EVIDENCE.md`, `README.md`, `make_artifacts.py`, `report4.pdf`, `report4.tex`, `verification.json`, `verify_report.py` |
| Updated | `reports/report4/data/` | `celeba-tables.tex`, `claims.json`, `compute-table.tex`, `evidence.json`, `k1-4x.tex`, `references.tex`, `sharing-table.tex` |
| Updated | `reports/report4/figures/` | `folded-flows.pdf` |

## Checks

- `bash reports/report4/build.sh` and `python3 -B reports/report4/verify_report.py` both exited 0. The clean build regenerated every included chart and table, compared PDF text and pixel renders, and checked embedded fonts. The main text uses the Report 3 typography with its original margins and type size.
- `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python -B -u scripts/report4_ring_examples.py /Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261202/ladder docs/report4/report4-figures` exited 0. Each of the four solver/depth combinations reproduced all 4,096 points in bank zero bit for bit. The figure uses the first 1,024 paired sources in each combination.
- `pdftoppm -r 115 -png reports/report4/report4.pdf reports/report4/.work/inspection-final/page` exited 0. I inspected pages 1–13, including the prose, equation, axis labels, plotted examples, glyphs, table captions, footers and references. Page 3 ends with the planned tests.
- Four in-memory negative checks altered a score, inserted an unbound main-text or appendix number, and removed an experiment's purpose label. The verifier rejected all four. Relative documentation links resolved. `git diff --check` and `git diff --exit-code HEAD -- reports/report1 reports/report2 reports/report3` exited 0.

Final verifier output

~~~
3 main + 10 supporting pages; 31 embedded fonts
Main-page vertical fill: 100.0%, 96.2%, 97.9%
8 figures checked against the underlying observations and sample coordinates
144 appendix numeric occurrences match
538 supporting table cells match; 13 clean-build page renders match
59 of 59 main-text numbers match.
~~~

Final PDF SHA-256 `a3a1729fde18c79ce03319177e2914720fd619a3c2b89522ed51a93b015a7526`.

## Questions

None.

## Notes

All seven requested figures are present, including the matched-noise face examples. The retained width/gate trajectories are Figure 8. For Figure 7, the first submitted batch (25723706) contained a shell quoting error and was canceled before allocation. The corrected batch (25723752) used one A100 for 108 seconds, or 0.030 GPU-hours in total across both submissions. It loaded each epoch-160 EMA checkpoint from its frozen runtime and called the authors' Heun sampler. All four rows share the same seed and initial-noise hash. The local sampling script matched the executed copy byte for byte. Job accounting, checkpoint hashes, sampler settings, seed, noise digest and row checksums are in [the sampling receipt](../../docs/report4/report4-figures/celeba-examples.json). No training was launched.

The coordinator's independent review and the user's finalization remain pending. This worker made no commit, push or merge.
