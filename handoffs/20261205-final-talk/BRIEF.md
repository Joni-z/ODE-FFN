# Brief: a 7-minute final presentation in LaTeX (beamer)

5 Dec 2026 · Coordinator: Claude · Worker: Claude (Fable)

The user gives a 7-minute talk on the finished project. The coordinator writes the speaker script in a Google Doc; this task builds the slides. Requirements from the user: a clear line of argument, compact content, the data shown as charts and tables drawn in LaTeX. Use the `paper-slides` skill (and `paper-figure` if useful) for beamer conventions, but follow the storyline below exactly.

## Sources

`reports/report4/report4.tex` and `report4.pdf` (the final report), `reports/report4/data/claims.json` (every number with its source), `docs/report4/sharing-equivariance/results.csv`, `docs/report4/ode-properties/ladder.csv`, `docs/report4/ode-properties/geometry.csv`, `docs/report4/report4-figures/` (CelebA samples). Use no number that is not in these files. Scores to three decimals.

## Storyline (8 slides + 2 backup, about 6.5 minutes)

Every slide title is a full-sentence message. At most about 25 words of text per slide; the chart carries the content.

0. **Title.** "What does a hidden ODE add to an FFN?" ODE-FFN final presentation, Zhizhe Zhang, NYU Shanghai, December 2026.
1. **The idea and the test.** TikZ block diagram: SwiGLU block versus ODE block (x → W_in → SiLU → solve y′ = P q(y) with Euler or midpoint steps → W_out). Setup line: JiT-B/16 flow matching on CelebA 128, FID50k every 20 epochs, seed 0. Decision rule in one line: a difference needs |gap| ≥ 1.000 at epoch 160 with the same sign at 120 and 140, otherwise a tie. Three questions: Q1 quality, Q2 what the ODE contributes, Q3 is the trained map an ODE flow.
2. **Q1: No ODE block beats SwiGLU.** pgfplots horizontal bar chart of epoch-160 FID50k for all 15 models in Report 4 Figure 1, colored by family (SwiGLU family, ODE, linear/MLP), the native line and the native + 1.000 line, -4x models marked. Callout: K1-4x 24.586 vs native 24.304, a tie.
3. **Q2a: The ODE's nonlinearity adds nothing.** Dumbbell chart at epoch 160: three pairs with ISRU versus identity (K1 vs R1, W3 vs T, K1-4x vs R1-4x), all gaps below 1.000. Second element: T vs native, +1.199, the gate is the likely cause (T also differs in width).
4. **Q2b: The linear factors help training, like a larger step.** One-line merge equation f(x) = [W_out(I+P₂)] σ([(I+P₁)W_in] x). Chart: epoch-160 FID against FFN learning-rate factor (1×, 4×) for the plain MLP (N1, N1i-4x as separate labeled markers, they differ in initialization) and the linear-factor model (R1, R1-4x), with the gaps 3.814 and 1.487 annotated. Small table: parameters per block 4,723,200 → 1,843,200 after merging, max velocity change 2.605e-6, measured step multiplier 3.018, κ 2.648 measured vs 2.622 random gradients. Message: consistent with a larger effective step; not yet proven.
5. **Q3: One-step ODE blocks often are not ODE flows.** Small TikZ sketch of a fold (two inputs mapped to one output, det < 0). Chart 1: folded maps out of 24 over epochs for K1 (3, 9, 12, 12 at 100–160) and K1-4x (22 at 100). Chart 2: Ring8 SW2 against hidden solver steps (1 to 32) for the Euler-1 model (0.109 → 0.319) and the midpoint-4 model (flat), from Table 4. Message: good FID does not need an ODE flow; four-step midpoint passes both tests.
6. **Synthetic tasks and the professor's question.** Booktabs table, three rows, columns: test, prediction if sharing gives equivariance, observation, verdict: equivariance error during training (11 of 16 checkpoints, 13 required), C8 projection (shared lead 0.024 → −0.003), broken symmetry (no steady shrink at 20k). Small bar chart: best ODE / best ordinary SW2 ratio, Ring8 0.848 and 1.008 depending on selection, Product16 1.182 and 1.188, with the 0.9 and 1.1 thresholds.
7. **Conclusion and next test.** Three answers, one line each (Q1 no; Q2 nonlinearity nothing, linear factors help training; Q3 one-step maps often provably not flows). Next: H1, a plain MLP at about 12× the FFN rate should tie R1-4x if the gain is only step size; H2, native SwiGLU at 4× should not gain.
- **Backup A.** Limitations and deviations, plain: one seed; G2, T, K1-4x, R1-4x continued after stopped epoch-100 checks, recorded before later scores; six stopped runs without final scores; native trained to 160 only at the base rate.
- **Backup B.** CelebA samples from matched noise (native, K1-4x, R1-4x, N1) from `docs/report4/report4-figures/`.

## Build

- Folder `presentations/final-talk/`: `talk.tex` (beamer, 16:9, a clean theme such as metropolis if installed, otherwise a plain custom theme, readable at the back of a room: body ≥ 14 pt in chart labels and text), `make_data.py` that writes every plotted value and every printed number into `data/*.dat` and `data/numbers.tex` macros from the sources above, `check_numbers.py` that fails if any macro differs from its source, `build.sh`, `README.md`.
- Charts in pgfplots/TikZ, tables in booktabs, consistent colors: SwiGLU family dark gray, ODE blue, linear/MLP teal (as Report 4 Figure 1).
- Render every slide to PNG at 150 dpi into `presentations/final-talk/slides/slide-NN.png` (the coordinator inserts these into the Google Doc).
- Look at every rendered slide: no overflow, no overlapping labels, readable fonts.

## Rules

Edit only `presentations/final-talk/` and your round report `handoffs/20261205-final-talk/round-1-report.md`. Do not edit reports, docs or code. Do not commit, push or merge. No GPU. Time limit 75 minutes. Report the slide count, the build and check commands with exit codes, and anything you could not do.
