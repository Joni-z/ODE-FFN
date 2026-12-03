STATUS: DONE

## Changes

- `reports/report4/report4.tex`, Sections 1–2. Added the authors’ pinned JiT-B/16 implementation, CelebA training and evaluation settings, and the registered FID rule. The epoch-100 screen decides continuation. Linked the derivation and experiment labels to the evidence index. Limited the effective-learning-rate explanation to the factors tested. Sharing led at 11 of 16 checkpoints against a requirement of 13. The paragraph reports the mixed result and the registered verdict that the symmetry hypothesis is unsupported.
- Section 3 identifies the collapsed MLP as bias-free and defines κ before reporting it. The measured median was 2.648, compared with 2.622 for Gaussian gradients at the same weights. The median paired ratio was 1.027. The sign-step amplification persisted after replacing the learned gradient with a random one.
- Sections 4–6 explain why a detected fold rules out an ODE flow on the same space and credit Behrmann et al. and Rousseau and Fablet for the underlying results. K1-4x had the lowest epoch-100 FID and the most folded maps in the scan. The comparison covers one pair of runs and cannot establish a benefit from folding. Section 6 identifies the proof reviewer as one independent AI agent. The separate K1-4x screen paragraph in `reports/report4/data/k1-4x.tex` is byte-identical to round 1.
- Removed the forced breaks within the main text. Updated `reports/report4/make_artifacts.py` and `reports/report4/figures/folded-flows.pdf` to place the two-panel fold figure beside the fold test on page 2. Updated `reports/report4/README.md` for the new figure location.
- `reports/report4/data/references.tex` adds the pinned JiT code, Behrmann et al., Rousseau and Fablet, and Shazeer. The code link uses the full upstream commit. The printed reference uses its short hash.
- `reports/report4/verify_report.py` now checks the setup, decision thresholds, reviewer count, E7a medians, fold comparison, source links, new citation years, main-page fill, and figure placement. Regenerated `reports/report4/data/claims.json`, `reports/report4/verification.json`, and `reports/report4/report4.pdf`. The build also refreshed the ignored `reports/report4/report4.log`. This handoff is the only new round-2 deliverable. No files were deleted.

## Checks

From the assigned worktree, each command exited 0.

```sh
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
```

Final verifier output:

```text
3 main + 4 supporting pages; 22 embedded fonts
Main-page vertical fill: 97.7%, 99.7%, 97.8%
549 supporting table cells match; 7 clean-build page renders match
114 of 114 main-text numbers match.
```

- Rendered the PDF with `pdftoppm -r 112 -png reports/report4/report4.pdf reports/report4/.round2-qa-vl_yms4q/page` and inspected all seven pages. The three main pages fill the available height. Both fold plots have legible axes, distinct line styles, and legends clear of the data. The tables and captions fit on their supporting pages. The clean build also checked for overfull boxes, missing glyphs, and unresolved references.
- `pdfinfo -url reports/report4/report4.pdf` confirmed the pinned upstream link on pages 1 and 5, the repository evidence index on page 1, and the three added paper links on page 5.
- Compared the before/after `values` dictionaries in `data/claims.json` with Python. All 74 previous key values are identical, and 14 new main-text keys have source bindings. The verifier separately checked the three new citation years. The K1-4x paragraph retained SHA-256 `bb5ad68c10be9655bb8802c3f6b69f6b824e7c7eb750a4ca4c635a7313abf3f9`.
- `git diff --check` passed. Final PDF SHA-256 from `shasum -a 256 reports/report4/report4.pdf` is `2621d5bff5fae329712f2f891c44a47812a7c036c75182deb3548209dad895a3`.

## Questions

None.

## Notes

All requested edits fit. No unsupported requested claims or deviations. The report is a draft for user review. Compute was local Mac CPU for the build, verification and rendering. GPU use was zero hours. No training, remote jobs or job IDs.
