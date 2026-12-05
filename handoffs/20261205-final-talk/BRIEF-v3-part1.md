# Brief v3, Part 1: how we validate the ODE-FFN (replaces slides 3–5 of BRIEF-v3-design)

6 Dec 2026 · Coordinator: Claude · Worker: Claude Opus

The user's feedback: slide 3 (the ranking "fair test") has no clear purpose there. Part 1 must explain **how we validate the ODE-FFN**: the logic of the four design axes, the setup of every ablation, and consistent, readable figures. Part 1 ends by pointing to a direction that leads into the synthetic stage (Part 2). **Do Part 1 first and finish it to a high standard.** Slides after Part 1 keep the content of round 3 and only take the new visual template of BRIEF-v3-design; if time runs short, leave them as they are.

All design rules of `BRIEF-v3-design.md` apply (pptxgenjs structured deck, theme, no title underlines or color bars, section label + title + lead line + evidence + takeaway box on each content slide, QA with LibreOffice renders; LibreOffice is installed at `/Applications/LibreOffice.app`).

## Part 1 slides

**Slide 2, Motivation** — as in BRIEF-v3-design.

**Slide 3, "How we test the ODE-FFN".** Section label "PART 1 · TAKING THE BLOCK APART".
- Left: the ODE block diagram with four numbered markers on the parts each axis changes: ① order K / solver steps, ② nonlinearity q, ③ structure of P (dense, diagonal, low-rank; volume constraint), ④ sharing P across steps or maps.
- Right: a compact 4-row table, one row per axis: *Question* · *Ablation (what we change)* · *Held fixed*. Example rows: ① "Does a more accurate ODE solve help?" · K1 vs K8 vs four midpoint steps; RK4 vs midpoint · shell, width, init, data. ② "Does the ODE nonlinearity matter?" · ISRU vs identity (image), ISRU vs matched tanh (synthetic) · everything else. ③ "Which operator structure pays off at matched parameters?" · dense vs low-rank vs diagonal P, each at the widest width the budget allows; remove diag(P) · total parameters. ④ "Does sharing one operator help?" · shared vs independent stage matrices (synthetic); one P for both maps (image) · computation, init, data.
- Bottom strip, two boxes: **Image test** — the authors' official JiT-B/16 recipe from their code (AdamW, batch 256, EMA 0.9999, 50-step Heun), CelebA 128, 160 epochs, seed 0, parameter-matched blocks (about 130.4M), FID-50K; a difference needs ≥ 1.000 at epoch 160 with the same sign at 120 and 140, otherwise a tie. **Synthetic test** — Ring8 (2D ring of eight Gaussians) and Product16, 20k updates, sliced Wasserstein distance SW2 (lower is better).
- Takeaway: "Each axis is one controlled ablation: change one ingredient, keep the rest."

**Slides 4–7, one per axis, identical template.**
- Left third: a **setup card** with four labelled lines: *Question*, *We vary*, *Held fixed*, *Data*.
- Right two thirds: the evidence in the **common chart style**:
  - CelebA chart: horizontal bars, FID-50K at epoch 160, **same x-axis 22–30 on all four slides**, native SwiGLU as a dashed line at 24.304 and native + 1.000 dotted, bars colored ODE variant blue `2D6492`, ablated variant teal `007E78`, SwiGLU gray `363E47`, value labels at bar ends; where two bars form a pair, annotate the gap and the verdict ("tie" or "real").
  - Synthetic chart (where the axis has one): paired vertical bars, SW2, **same y-axis 0–0.16 on every slide**, same colors (ODE variant blue, ablation teal), value labels.
  - Same fonts, font sizes, gridlines and legend position on every chart.
- Bottom: takeaway box.
- Content:
  - **① Order / accuracy.** CelebA: K1 (order 1) 27.789, K8 (order 8) 28.083, M4 (four midpoint steps) 27.681, native 24.304. Synthetic: four midpoint steps vs two RK4 steps (8 operator applications each; RK4 cuts hidden error 46× on Ring8): Ring8 0.091 vs 0.091, Product16 0.064 vs 0.065; learned vs fixed Taylor coefficients: Ring8 0.088 vs 0.089, Product16 0.056 vs 0.055. Takeaway: "Solving the ODE more accurately changes nothing."
  - **② Nonlinearity.** CelebA pairs ISRU → identity: K1 27.789 → R1 27.038; W3 25.323 → T 25.502; K1-4x 24.586 → R1-4x 24.234 (all ties). Synthetic: ISRU vs scaled tanh matched in slope and saturation: Ring8 0.133 vs 0.140, Product16 0.072 vs 0.070. Takeaway: "The nonlinearity can be removed; without it the block is a product of matrices that merges exactly into an MLP."
  - **③ Operator structure.** CelebA at matched parameters: dense P width 1200 (K1) 27.789; low-rank P rank 192 width 2048 (W2) 26.253; diagonal P width 3071 (W3) 25.323; reference SwiGLU narrowed to width 1200 (R4) 28.001 and native (width 2048) 24.304. Small second panel: removing diag(P), which makes the flow volume-preserving, changes FID10k by −1.208 (K1) and −0.366 (M4) at inference. Takeaway: "A cheaper operator buys width, and width explains most of the gap; the volume constraint is free."
  - **④ Sharing.** Synthetic: shared vs independent stage matrices (four midpoint stages, same computation and init): Ring8 0.091 vs 0.111, Product16 0.064 vs 0.073, sharing wins all 8 sample banks on both tasks. CelebA: one shared P for both maps (W1, width 1536) 28.800 vs independent (K1) 27.789. Takeaway: "Sharing helps only on the synthetic tasks."
- Every number from the source files (`reports/report4/data/claims.json`, `reports/report3/data/evidence.json`), checked by `check_numbers.py`.

**Slide 8, "What the four axes leave us with" (bridge to Part 2).**
- A 4-row verdict graphic (one row per axis, icon or symbol plus one line): ① accuracy — no gain; ② nonlinearity — removable; ③ structure — only through width; ④ sharing — helps on synthetic data only.
- Two leads as two cards: **Lead A** "Without q, the ODE block is linear factors that still train better than a plain MLP" → Part 3. **Lead B** "Sharing helps on Ring8, whose target is rotation-symmetric: is the benefit symmetry?" → Part 2.
- Takeaway: "Next: study sharing and symmetry where we know the answer, on Ring8."
- Move the 15-model ranking chart to the backup slides.

Deliver as in BRIEF-v3-design: `presentations/talk.pptx`, `deck-spec.json`, `slides/slide-NN.png` from the LibreOffice render; validate, slide_text and `check_numbers.py` pass; look at every Part 1 slide and fix layout defects. Edit only `presentations/`, `.gitignore` and `handoffs/20261205-final-talk/round-4-report.md`. Do not commit. Time limit 75 minutes; Part 1 first.
