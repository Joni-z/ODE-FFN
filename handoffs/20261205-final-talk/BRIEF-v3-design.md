# Brief v3: redesign the talk deck (layout, in-slide logic, Motivation slide)

6 Dec 2026 · Coordinator: Claude · Worker: Claude

The user finds the current deck poorly designed. Keep the storyline, the numbers and the LaTeX charts of round 3 (`presentations/`); redo the design and the slide-internal logic. Load and follow the `anthropic-skills:pptx` skill: build with **pptxgenjs as a structured deck** (theme, layouts, sections), then its QA (slide_text, validate, LibreOffice render, look at every slide). `pptxgenjs` is not installed: `npm install pptxgenjs` inside `presentations/` and add `presentations/node_modules/` to `.gitignore`. LibreOffice is being installed with Homebrew; use `scripts/office/soffice.py` from the skill once `/Applications/LibreOffice.app` exists.

## Single source

Keep `presentations/deck-spec.json` as the one description of every slide (inches on 10 × 5.625). Generate it with `make_deck_spec.py` as now. Element types may be extended only with `round_rect` (x, y, w, h, fill, optional text with the same fields as `text`). Write `presentations/make_pptx.js` (pptxgenjs) that renders the spec; the coordinator renders the same spec into Google Slides, so do not put anything in the PPTX that the spec does not hold (except theme, layouts and sections). Keep `make_data.py` and `check_numbers.py`; every printed number stays checked.

## Design rules (from the skill, applied here)

- White content slides; **dark title and conclusion slides** (ink background, white text).
- Theme fonts: Cambria headings, Calibri body. Charts keep their LaTeX look.
- Palette: ink `1E2329` dominant text, ODE blue `2D6492`, teal `007E78` (linear / our scheme), orange `B55B21` accent only for the key word or number, light tint `EEF3F7` for boxes. No other colors.
- **No accent line under titles, no color bars or stripes anywhere.** Remove the current teal underline.
- Title at the same position, font and size on every content slide: 28 pt bold, top-left, one line.
- **Motif:** a small section label above the title (e.g. "PART 1 · TAKING THE BLOCK APART", 11 pt, letter-spaced, teal) and a **takeaway box** at the bottom of each content slide (rounded, light tint, one sentence, 15–16 pt, key phrase in orange).
- **Slide-internal logic on every content slide:** section label → title (the message) → one lead line in 14–15 pt that states the question the slide answers → the evidence (charts) → takeaway box. Charts laid out on a consistent grid, at least 0.3 in apart, 0.5 in margins.
- Body 14–16 pt, captions 11–12 pt, nothing below 11 pt except chart-internal labels.
- Vary layouts: two-column, chart + side callouts, three-chart row, comparison.

## Slides

1. **Title (dark).** "What Does a Hidden ODE Add to an FFN?" · "ODE-FFN · Independent Study" · Zhizhe Zhang · NYU Shanghai · December 2026.
2. **Motivation** (title exactly "Motivation"). Two columns.
   - Left, "Why an ODE inside the FFN?", three icon rows (numbered circles are fine): (1) Flow matching generates images by solving an ODE. (2) A residual block y + f(y) is one Euler step of an ODE. (3) Idea: make the FFN's hidden map an ODE flow and borrow solver theory: accuracy, structure, weight sharing.
   - Right, "Design: a truncated ODE solution": the equation chart (`ode-equations.png`) and the block diagram, then the four design axes as four small chips: order / accuracy · nonlinearity · operator constraints · sharing.
   - Takeaway: "Question: which ODE ingredient actually improves generation?"
3. **Fair test** (Part 1). Ranking chart; side callout with the recipe (official JiT-B/16 recipe from the authors' code, AdamW, batch 256, EMA 0.9999, 50-step Heun; CelebA 128, 160 epochs, seed 0, FID-50K every 20 epochs; parameter-matched, identical evaluation; decision rule). Takeaway: best ODE block ties SwiGLU (24.586 vs 24.304).
4. **Axes 1–2** (Part 1). Dumbbell + synthetic bars. Takeaway: without q the block is a product of matrices and merges exactly into an MLP.
5. **Axes 3–4** (Part 1). Constraints, volume, sharing charts. Takeaway: lead: on symmetric data, sharing helps. Why?
6. **Ring8: symmetry breaking** (Part 2). Samples, error decomposition, C8 bars.
7. **Sharing and equivariance** (Part 2). Three-test table + rotation-error chart.
8. **ODE behaviour is learned** (Part 2). Folds, solver refinement, Muon geometry.
9. **Linear factors precondition training** (Part 3). Equations, rate chart, kappa chart, prediction checklist.
10. **Our scheme** (Part 3). Diagram, comparison chart, fairness box and the three advantage numbers. No drawbacks.
11. **Conclusion (dark).** Three numbered findings, next step.
- Backup A limitations, B samples, C all scores, as now (light).

Speaker notes: keep the current notes; rewrite slide 2's notes for the new Motivation content (70–100 words).

## Deliver

`presentations/talk.pptx` rebuilt, `deck-spec.json` regenerated, `slides/slide-NN.png` from the LibreOffice render. Run the skill's validate and slide_text checks and `check_numbers.py`. Look at every slide image and fix overflow, overlap, uneven gaps. Edit only `presentations/`, `.gitignore` and `handoffs/20261205-final-talk/round-4-report.md`. Do not commit. Time limit 75 minutes.
