# ODE-FFN: Final Report

**Draft for user review, dated 4 December 2026.** Zhizhe Zhang, NYU Shanghai. The report has three main pages and four supporting pages. [Read the PDF](report4.pdf)

The report asks what an ODE inside an FFN contributes to a flow-matching image model. At the common FFN learning rate of 5e-5, native SwiGLU had the lowest epoch-160 FID50k (24.304). The higher-rate Euler model K1-4x led native at epoch 100 and stopped at its registered screen. Its epoch-160 FID is unknown. The linear operator could be absorbed exactly into an ordinary MLP. A larger FFN learning rate explained its measured training advantage on CelebA128. The synthetic pair with the same shell did not reproduce that pattern. A negative Jacobian determinant ruled out an ODE flow for some Euler-trained hidden maps. The four-step midpoint model had no fold at the sampled inputs. [Measurements](../../docs/report4/ode-properties/README.md) · [Derivations](../../docs/report4/ode-properties/derivations.md) · [Registered protocol](../../docs/report4/ode-properties/protocol.md)

The fold counts and operator norms appear beside the fold test in Section 4. The supporting pages contain all epoch-100 and epoch-160 image scores, the learning-rate controls, the volume and nonlinearity tests, the image trajectories, the synthetic solver and rate tables, and the earlier sharing and equal-compute comparisons. The K1-4x screen has a separate source paragraph. Its registered comparison is against N1i-4x. The comparison with R1-4x was calculated after the results were seen. [Screen paragraph](data/k1-4x.tex) · [Screen evidence](../../docs/celeba128-k1-4x-20261203/README.md)

## Build and check

From the repository root, use Python 3 with Matplotlib, a TeX engine supported by the build script, and Poppler.

```bash
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
```

The verifier recomputes the printed empirical quantities from the committed receipts, checks the supporting prose, captions and table cells, then rebuilds the document in a temporary directory and compares every rendered page. It records the main-text occurrences and full-precision values separately from the verification result. [LaTeX](report4.tex) · [Numerical bindings](data/claims.json) · [Verification result](verification.json) · [Literature audit](../../docs/report4/ode-properties/literature.md)
