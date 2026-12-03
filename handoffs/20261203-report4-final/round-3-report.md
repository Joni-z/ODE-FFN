STATUS: DONE

## Changes

All 23 accepted points from the round-3 instructions are in the report.

- **Pages 1–2, question and screens.** Scoped the epoch-160 SwiGLU result to the common FFN rate. K1-4x led native at epoch 100, 34.688 against 35.918, and has no measured epoch-160 FID. G2 continued after missing its screen by 0.046 under an exception recorded before its later scores. N1i-2x and K1-4x stopped after misses of 0.031 and 0.064. The N1i-2x shortfall comes from epoch 80, since its screen used both 80 and 100. The evidence-index sentence now includes S2b, E3b and the post-hoc status of P8 and P9.
- **Page 1, sharing.** Defined Ring8 and the width-64 velocity MLPs. Identified the post-hoc C8 projection of the velocity field and the Muon optimizer used for Ring8 SwiGLU. Kept the registered symmetry verdict.
- **Pages 1–2, linear factors.** Wrote out both absorbed matrices and printed the maximum float32 velocity change as 2.605e-6. Scoped the R1/N1 finding to CelebA128 and added the base-rate synthetic S-R1/S-N1 ratios of 1.272 on Ring8 and 0.991 on Product16. Both R1-4x and S4 missed their continuation limits. Defined the P9 sign-step ratio and its assumptions, the role of the shapes and norms of the two matrices, the change in direction, the possibility of κ below one and the AdamW approximation. Printed the measured output-change range as 2.662–3.155 and stated that the post-reset loss changes of order 1e-4 do not predict FID.
- **Pages 2–3, folds and solvers.** Added the bounded smooth perturbation and surjectivity argument for single steps and compositions, algebraic multiplicity in P8, and the spectral norm subscript. Specified W1’s within-block sharing and W2’s rank and fold count. Gave S1’s 10% and no-fold rule, the single-step models’ worsening of more than 25%, and the attribution to Ott et al. E5 stays in the main text. The median orders met the tolerance, while 3 of 24 M4 flows for midpoint and 10 of 24 for RK4 fell outside it at epoch 160.
- **Pages 3–4, comparisons and limitations.** Added approximate parameter counts to Table 1 and inference counts to the separate K1-4x paragraph. That paragraph identifies the seven learning-rate arms and labels the R1-4x contrast as unregistered. E7b now gives the 1.5–2.5 range and the diagonal comparison. Figure 2 is cited for FID trajectories. Added the S2b decision thresholds and Ring8 SwiGLU’s lower-grid-edge result. The limitations identify partial coverage of FFN rate factors, mixed-GPU evaluator spread, and five FID10k blocks from one noise stream. The conclusion scopes the larger effective training step to R1.
- **Material moved or cut.** Shortened Sections 1 and 2. Moved E4 and E2 to supporting page 4 below the image tables, with a pointer from page 3. E4 reports both signed FID10k changes and the registered ceiling, with P4 stated for the exact flow. E2 distinguishes reliance on nonlinearity by the fitted weights from a quality gain over linear R1. Removed the old uncited solver/readout table and its data file. The subsequent sharing and compute tables are now Tables 6–9. Table 4 names the checkpoints in its median. The sharing caption includes the mean criterion, and the odd-checkpoint caption identifies H where it appears. All nine tables and both figures are cited.

Updated files under `reports/report4/` are `report4.tex`, `report4.pdf`, `README.md`, `verify_report.py`, `verification.json`, `make_artifacts.py`, `data/k1-4x.tex`, `data/claims.json`, `data/evidence.json`, `data/sharing-table.tex`, and `data/synthetic-tables.tex`. Deleted `data/solver-controls.tex` and removed its generation and verification code. Created this handoff. The build refreshed its ignored `report4.log`. The original figure files and LaTeX preamble are unchanged.

## Checks

Run from the assigned worktree. All commands exited 0.

```sh
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
```

Final verifier output:

```text
3 main + 4 supporting pages; 22 embedded fonts
Main-page vertical fill: 100.0%, 99.2%, 92.0%
10 supporting prose and caption numbers match
531 supporting table cells match; 7 clean-build page renders match
155 of 155 main-text numbers match.
```

- Rendered the final PDF with `pdftoppm -r 102 -png reports/report4/report4.pdf reports/report4/.round3-qa-02plMlyJ/page` and inspected every page. The main-page breaks fall between complete paragraphs. Both figures, including their labels and legends, are readable. All table captions and rows fit.
- Compared `data/claims.json` with `git show HEAD:reports/report4/data/claims.json` using Python. All 87 retained keys have identical full-precision values. The old rounded “twice” estimate was replaced by the observed dense-operator range. There are 37 new keys. The 18 fewer supporting table cells are exactly the cells in the deleted table.
- A Python in-memory check altered the RK4 outlier count, N1i-2x miss, sign of the M4 volume intervention, and Table 2 citation in turn. The verifier rejected each alteration. A separate comparison against `git show HEAD:reports/report4/report4.tex` confirmed a byte-identical preamble, including fonts and margins.
- `git diff --check` passed. `shasum -a 256 reports/report4/report4.pdf` returned `59fcbda4b2a80ad4419de2934c399fab993c423cf2829edf90399d48c98dd9a2`.

## Questions

None.

## Notes

All accepted points were supported. No deviations. Local Mac CPU only for evidence checks, compilation and rendering. GPU use was zero hours. No job IDs. The uncommitted draft is ready for review.
