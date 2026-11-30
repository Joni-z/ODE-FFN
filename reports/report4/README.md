# ODE-FFN: Progress Report 4 (draft)

**Draft of 1 December 2026, for the independent-study write-up due 6 December. Author: Zhizhe Zhang. Not finalized: the user reviews and finalizes it.**

[Read the draft](report4.pdf). Like Report 3, the main text is **three pages**, followed by **three supporting pages** of tables and figures. Reports 1–3 are unchanged.

The main text covers four pieces of work since Report 3:

1. **The professor's sharing question.** Does repeating one shared operator bias the FFN toward C8-equivariant fields? Under the registered rules the hypothesis is not supported at this budget: sharing is associated with a slightly lower symmetry error, but that does not explain its Ring8 advantage, and the advantage itself appears only at the last two sampled checkpoints.
2. **Report 3's proposal, equal training compute.** The shared state flow keeps its Ring8 lead at matched training FLOPs and trails ordinary FFNs on Product16.
3. **The CelebA gap (R1, R4).** Narrowing SwiGLU to the ODE block's width reproduces the whole gap, and removing the ISRU response changes nothing measurable.
4. **Width-buying restrictions (W1–W3).** Spending the operator budget on width closes 44–71% of the gap, but no variant matches SwiGLU, and sharing one operator across the two maps (W1) is worse than K1.

The main text ends with the hypothesis proposed for the next two weeks: one control run, W3 with its ISRU response removed. It computes an ungated SiLU MLP of width 3071 at W3's parameter count (its two diagonal scalings fold into the projections), so it tests both the ODE response at width 3071 and SwiGLU's gate. It is a proposal, not a launched run, and needs the user's approval.

## Source and build

- [LaTeX](report4.tex)
- [Table and figure generation](make_artifacts.py) and [bound numeric data](data/evidence.json), with the SHA256 of every source file
- Evidence: [sharing study](../../docs/report4/sharing-equivariance/README.md), [equal compute](../../docs/report4/equal-compute/README.md), [R1/R4](../../docs/celeba128-ablation-20261130/README.md#results-at-epoch-160), [W1–W3](../../docs/celeba128-width-20261130/README.md#results-at-epoch-160), and the supporting synthetic controls ([tied residual](../../docs/report4/tied-residual/README.md), [reduced state](../../docs/report4/reduced-state/README.md), [midpoint refresh](../../docs/report4/midpoint-refresh/README.md))

`bash build.sh` regenerates the tables and the CelebA figure from committed results, copies the two sharing-study figures unchanged, and compiles with latexmk, Tectonic or pdflatex. It uses the system Python with Matplotlib. It loads no model and runs no training, sampling or metric.

## Verification

`python3 reports/report4/verify_report.py` was written by Codex independently of the generator ([handoff](../../handoffs/20261201-report4-verify/REVIEW.md)). It maps all 160 main-text numbers to raw JSON or CSV values in [data/claims.json](data/claims.json), recomputes the 163 table cells, rebuilds the report in a temporary copy (tables byte-identical, CelebA figure pixel-identical) and checks the PDF's pages, fonts and log. The latest result is in [verification.json](verification.json). Its first round led to seven corrections of the prose, listed in the review.
