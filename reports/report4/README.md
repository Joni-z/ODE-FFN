# ODE-FFN Progress Report 4

Zhizhe Zhang · 5 December 2026 · Draft for user review

No tested hidden ODE beat native SwiGLU on CelebA. Removing the nonlinear response had no measurable cost. With linear factors, the model beat the plain MLP by 3.814 FID at the base rate and by 1.487 at four times the rate. The factors merge exactly into the MLP after training. A larger effective step fits the measurements, and its causal role remains open. Some trained Euler maps provably fold despite good image quality. [Read the report](report4.pdf)

| Pages | Contents |
|---|---|
| 1–3 | Project conclusions, response to the professor, four experiments, limitations and the two planned tests |
| A–D | Image rankings, learning-rate curves, fold counts, paired Ring8 samples, symmetry tests, synthetic rate sweeps and matched-noise CelebA examples |
| E | Glossary and complete screen and final scores for all 21 image models |
| F | Training contrasts, sampled folds and synthetic scores under both rules for choosing a family winner |
| G | References and the repository index for derivations and experimental qualifications |

From the repository root, use Python 3 with NumPy, Matplotlib and Pillow, Poppler, and a LaTeX installation supported by the build script.

~~~sh
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
~~~

The build uses local evidence. The verifier checks prose values, tables and plotted observations, then compares every rendered page with a clean build. The sample provenance links generation inputs to the curated figure data. [Source](report4.tex) · [evidence map](EVIDENCE.md) · [plot and table generator](make_artifacts.py) · [curated examples](../../docs/report4/report4-figures/) · [verification](verification.json)
