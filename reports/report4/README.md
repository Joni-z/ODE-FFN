# ODE-FFN: Progress Report 4 (draft)

**Draft of 2 December 2026, for the independent-study write-up due 6 December. Author: Zhizhe Zhang. Not finalized: the user reviews and finalizes it.**

[Read the draft](report4.pdf). Like Report 3, the main text is **three pages**, followed by **three supporting pages** of tables and figures. Reports 1–3 are unchanged.

The main text covers five pieces of work since Report 3:

1. **The professor's sharing question.** Does repeating one shared operator bias the FFN toward C8-equivariant fields? Under the registered rules the hypothesis is not supported at this budget: sharing is associated with a slightly lower symmetry error, but that does not explain its Ring8 advantage, and the advantage varies across checkpoints. At the three newly scored checkpoints, Shared has no median Ring8 advantage over independent stages and retains an advantage over SwiGLU on all four laws. [Odd-checkpoint scores and decision](../../docs/report4/sharing-late/README.md)
2. **Report 3's proposal, equal training compute.** At matched training FLOPs, the shared state flow leads both ordinary controls at the Ring8 endpoint and trails them on Product16. Across the late Ring8 checkpoints, the registered verdict is mixed against Free ISRU and reverses against SwiGLU64. [Late-checkpoint scores and decision](../../docs/report4/late-checkpoints/README.md)
3. **The CelebA gap (R1, R4).** Narrowing SwiGLU to the ODE block's width reproduces the whole gap, and removing the ISRU response at width 1200 changes nothing measurable through epoch 160.
4. **Width-buying restrictions (W1–W3).** Spending the operator budget on width closes 44–71% of the gap, but no variant matches SwiGLU, and sharing one operator across the two maps (W1) is worse than K1.
5. **Learned ODE maps.** K1 depends on its trained Euler step. Four midpoint steps resolve the trained operators of K1 and M4. The orientation test finds reversals in K1, and the generative integration test finds no clear advantage over native SwiGLU. [Measurements and registered readings](../../docs/report4/ode-insight/README.md)

**Completed twin comparison.** W3’s response-removed twin stopped at the epoch-100 screen and resumed from its saved epoch-120 checkpoint under the registered continuation. Its epoch-160 FID of 25.502 put it 0.179 above W3 and 1.199 above native SwiGLU, with registered verdicts of negligible and difference, respectively. W3’s median relative update was only 0.015, so the twin says little about ISRU. The 71% of the K1 gap recovered by W3 is attributable to width. [Full FIDs and registered contrasts](../../docs/celeba128-twin-20261201/results.json)

**W2 twin screen.** Removing the rank-192 block's ISRU response at width 2048 changed FID by −0.092 at epoch 80 and −0.346 at epoch 100, meeting the registered stopping rule. [Screen receipts](../../docs/celeba128-twin2-20261201/screen.json)

**SwiGLU gate ODE.** Two Euler steps led native SwiGLU by 0.954 FID at the epoch-100 screen and finished within the registered margin at all three judged epochs. The exact solution scored 0.783 above native at the screen, inside the 1.0 margin, and stopped. [Screen](../../docs/celeba128-gate-20261202/screen.json) · [G2 continuation](../../docs/celeba128-gate-20261202/results-g2.json)

## Source and build

- [LaTeX](report4.tex)
- [Table and figure generation](make_artifacts.py) and [bound numeric data](data/evidence.json), with the SHA256 of every source file
- Evidence: [sharing study](../../docs/report4/sharing-equivariance/README.md), [equal compute](../../docs/report4/equal-compute/README.md), [R1/R4](../../docs/celeba128-ablation-20261130/README.md#results-at-epoch-160), [W1–W3](../../docs/celeba128-width-20261130/README.md#results-at-epoch-160), and the supporting synthetic controls ([tied residual](../../docs/report4/tied-residual/README.md), [reduced state](../../docs/report4/reduced-state/README.md), [midpoint refresh](../../docs/report4/midpoint-refresh/README.md))

`bash build.sh` regenerates the tables and the CelebA figure from committed results, copies the two sharing-study figures unchanged, and compiles with latexmk, Tectonic or pdflatex. It uses the system Python with Matplotlib. It loads no model and runs no training, sampling or metric.

## Verification

`python3 reports/report4/verify_report.py` was written by Codex independently of the generator ([handoff](../../handoffs/20261201-report4-verify/REVIEW.md)). It maps all 230 main-text numbers to raw JSON or CSV values in [data/claims.json](data/claims.json), recomputes the 310 table cells, rebuilds the report in a temporary copy (tables byte-identical, CelebA figure pixel-identical) and checks the PDF's pages, fonts and log. The latest result is in [verification.json](verification.json). Its first round led to seven corrections of the prose, listed in the review.
