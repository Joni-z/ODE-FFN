# ODE-FFN: Final Report

**Draft for user review, updated 5 December 2026.** Zhizhe Zhang, NYU Shanghai. The report has three main pages and four supporting pages. [Read the PDF](report4.pdf)

The report asks what an ODE inside an FFN contributes to a flow-matching image model. At the common FFN learning rate of 5e-5, native SwiGLU had the lowest epoch-160 FID50k (24.304). Under Addendum 10, K1-4x and R1-4x continued past their failed screens. At epoch 160 their FIDs were 24.586 and 24.234. Both were negligible against native under the registered rule, and the ISRU response provided no measurable gain at factor four. R1 collapses exactly into an ordinary MLP. Raising the MLP rate alone beat base-rate R1 by 1.317, while R1-4x beat the same MLP at an equal nominal rate by 1.487. Their ordering is consistent with effective step size. An MLP trained at R1-4x’s effective rate remains untested. The synthetic pair with the same shell did not reproduce that pattern. A negative Jacobian determinant ruled out an ODE flow for some Euler-trained hidden maps. The four-step midpoint model had no fold at the sampled inputs. [Measurements](../../docs/report4/ode-properties/README.md) · [Derivations](../../docs/report4/ode-properties/derivations.md) · [Registered protocol](../../docs/report4/ode-properties/protocol.md)

The fold counts and operator norms appear beside the fold test in Section 4. The supporting pages contain all epoch-100 and epoch-160 image scores, the learning-rate controls, the volume and nonlinearity tests, the image trajectories, the synthetic solver and rate tables, and the earlier sharing and equal-compute comparisons. The paired continuation tested a hypothesis formed after the screens, with contrasts registered before the later FIDs. [Continuation paragraph](data/k1-4x.tex) · [Continuation evidence and budget](../../docs/celeba128-k1-4x-20261203/README.md#continuation-to-epoch-160-addendum-10-5-december)

## Build and check

From the repository root, use Python 3 with Matplotlib, a TeX engine supported by the build script, and Poppler.

```bash
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
```

The verifier recomputes the printed empirical quantities from the committed receipts, checks the supporting prose, captions and table cells, then rebuilds the document in a temporary directory and compares every rendered page. It records the main-text occurrences and full-precision values separately from the verification result. [LaTeX](report4.tex) · [Numerical bindings](data/claims.json) · [Verification result](verification.json) · [Literature audit](../../docs/report4/ode-properties/literature.md)
