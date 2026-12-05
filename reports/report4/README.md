# ODE-FFN: Progress Report 4

**Draft for user review, 5 December 2026. Author: Zhizhe Zhang.**

[Read the report](report4.pdf). Three main pages are followed by four appendix pages.

The report asks whether an ODE inside an FFN improves flow-matching image quality and whether the learned hidden map is an ODE flow. A negative Jacobian determinant rules out such a flow for some trained Euler maps. The four-step midpoint model had no fold at the sampled inputs.

At the common FFN learning rate of 5e-5, native SwiGLU had the lowest epoch-160 FID50k (24.304). K1-4x (24.586) and R1-4x (24.234) continued after failed screens under Addendum 10. Both were negligible against native, and the ISRU response gave no measurable gain at the fourfold rate. R1 collapses exactly into an ordinary MLP. Raising the MLP rate alone beat base-rate R1 by 1.317, while R1-4x beat that MLP at the same nominal rate by 1.487. The ordering is consistent with effective step size. An MLP trained at R1-4x’s effective rate remains untested. The synthetic pair with the same shell did not reproduce the CelebA pattern.

The main text uses two short equations and refers readers to the appendices for the image scores (A), folds, image trajectories and rate controls (B), synthetic solver and rate tests with references (C), and earlier sharing and equal-compute tests (D).

## Source and build

- [LaTeX](report4.tex) and [continuation paragraph](data/k1-4x.tex)
- [Evidence map](EVIDENCE.md), [numerical bindings](data/claims.json) and [source data](data/evidence.json)
- [Derivations](../../docs/report4/ode-properties/derivations.md), [registered protocol](../../docs/report4/ode-properties/protocol.md) and [literature audit](../../docs/report4/ode-properties/literature.md)
- [Continuation evidence and budget](../../docs/celeba128-k1-4x-20261203/README.md#continuation-to-epoch-160-addendum-10-5-december). The hypothesis followed the screens. The contrasts were registered before the later FIDs.
- [Table and figure generation](make_artifacts.py), [build script](build.sh), [verifier](verify_report.py) and [verification result](verification.json)

From the repository root, use Python 3 with Matplotlib, Poppler, and latexmk, Tectonic or pdflatex.

```sh
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
```

The verifier recomputes the marked values and table cells from the recorded runs, checks the page layout, and compares every rendered page with a clean build.
