STATUS: DONE

## Changes

[Report 4](../../reports/report4/report4.pdf) has three text pages and seven supporting pages. Page 3 ends with the falsifiable native SwiGLU hypothesis. References are on page 10.

- Section 1 introduces the solver motivation and model names before the conclusions. The decision rule explains a real difference, a negligible tie and the continuation check. Section 2 answers the professor directly, gives the prediction and observation for each symmetry test and states the late matched-compute reversal.
- Section 3.1 leads with K1-4x versus native and identifies width as another difference in the ungated comparison. Section 3.2 explains the linear Euler steps on either side of SiLU before displaying the absorbed matrices. Sections 3.3 and 3.4 give the solver-consistency criterion, the tuned-score thresholds and the qualified conclusions.
- The limitations identify the four continued arms, their check outcomes, the shared compute-cap amendment, the stopped arms, hardware variation and the scope of proof review. H2 includes the observed 0.559 screen gap and the epoch-160 result that would refute the hypothesis.
- Figure 2 labels the MLP markers individually and leaves them unconnected because their initializations differ. Figure 3 identifies both maps per block, the K1-4x scan endpoint and the Euler norm bound. Figure 5 includes the optional third panel showing shared minus independent endpoint SW2 for Ring8, W25, W50 and G30. Its rotation-error definition follows the registered calculation on copies expressed in common coordinates. The gap changes sign on the unequal-mass targets and does not shrink steadily.
- Table 4 now includes the requested Ring8 solver evidence directly above its existing synthetic ratio data, preserving its number and both cross-references. The underlying inventory remains at 168 claim keys. All newly printed quantities use existing measurements or protocol bounds.

| Round 3 change | Files |
|---|---|
| Revised report and checks | `reports/report4/report4.tex`, `reports/report4/report4.pdf`, `reports/report4/make_artifacts.py`, `reports/report4/verify_report.py`, `reports/report4/verification.json` |
| Updated quantitative bindings and table | `reports/report4/data/claims.json`, `reports/report4/data/ratios-table.tex` |
| Regenerated figures | `reports/report4/figures/rate.pdf`, `reports/report4/figures/sharing.pdf` |
| Added handoff | `handoffs/20261205-report4-requirements/round-3-report.md` |

## Checks

- `bash reports/report4/build.sh` and `python3 -B reports/report4/verify_report.py` exited 0. The verifier checks the disconnected MLP markers and their label positions. It independently recomputes the four new bars from checkpoint-level measurements and the Table 4 solver entries from the saved ladder.
- `pdftoppm -r 120 -png reports/report4/report4.pdf reports/report4/.round3/release/page` exited 0. All ten final pages were visually inspected, including the hypothesis at the end of page 3, the MLP marker labels, the signed symmetry differences and the solver entries in Table 4.
- In-memory changes to H2's 0.559 score, the MLP connecting line, and the sign of the symmetry differences were each rejected by the verifier. All 145 pre-rewrite numeric records retain their full-precision values, sources and derivation descriptions. `git diff --check` and `git diff --exit-code HEAD -- reports/report1 reports/report2 reports/report3` exited 0.

Final verifier output

~~~
3 main + 7 supporting pages; 30 embedded fonts
Main-page vertical fill: 100.0%, 96.5%, 99.8%
8 figures checked against the underlying observations and sample coordinates
50 appendix numeric occurrences match; all 12 captions fit within three lines
200 supporting table cells match; 10 clean-build page renders match
86 of 86 main-text numbers match.
~~~

Final PDF SHA-256 `2dad8bb417402584590e0bf61a4d5226a920b6d881e501d2e7d4434e23bbb051`. [Verification record](../../reports/report4/verification.json)

## Questions

None.

## Notes

Round 3 used the existing evidence and submitted zero Torch jobs. The changes are uncommitted and ready for the coordinator's review.
