# Round 4 report: v3 redesign, Part 1 first

6 Dec 2026 · Worker: Claude (Opus) · Briefs: BRIEF-v3-design.md, BRIEF-v3-part1.md

STATUS: PARTIAL (deck built and all automated checks pass; visual QA not done because the LibreOffice render hung)

## What changed (presentations/, uncommitted)

- **Kept** the previous worker's partial changes: `deck_text.py` (Calibri/Cambria metrics), column-width versions of `ode-equations`, `block-diagram`, `precondition-eq`; `node_modules/` with pptxgenjs (now in `.gitignore`).
- **Data** (`make_data.py`, `check_numbers.py`): Part 1 tables `axis{1,2,3,4}_celeba.dat`, `axis{1,2,4}_syn.dat`; macros `gap-*` (ablation minus reference, epoch 160, full precision) and `verdict-*` (tie/real from the registered rule: |gap| ≥ margin at 160 and same sign at 120 and 140, read from `reports/report4/data/evidence.json`). `check_numbers.py` recomputes the verdict independently. Result: 66 macros, 266 table cells OK.
- **Charts**: one common style in `charts/preamble.tex` (`\celebachart`, `\synchart`): CelebA horizontal bars on 22–30, native dashed at 24.304, native + 1.000 dotted, blue reference / teal ablation / gray SwiGLU, values in the bar ends, a "gap, verdict" column; synthetic paired bars on SW2 0–0.16. New: `axis1..4-celeba`, `axis1/2/4-syn`, `block-axes` (block with markers 1–4); `volume` restyled. All Part 1 charts are placed at the same scale (0.7).
- **Spec** (`make_deck_spec.py` → `deck-spec.json`): new element `round_rect`; text carries `role`, `font`, `valign`; slides carry `section` and `layout`. Every content slide: section label → title → lead line → evidence → takeaway box. No rules or stripes.
- **Render**: `make_pptx.js` (pptxgenjs structured deck: theme Cambria/Calibri with the brief's palette as scheme colors, layouts CONTENT / TITLE_DARK / CLOSING_DARK with title placeholders and slide numbers, sections, notes, `applyTheme`). `make_pptx.py` deleted; its layout check is now `check_layout.py`. `build.sh` and README updated.

## Slides (18)

1 Title (dark) · 2 Motivation · 3 How we test the ODE-FFN · 4–7 Axis 1–4 (setup card + CelebA chart + synthetic/volume chart + takeaway) · 8 What the four axes leave us with (verdict rows, Lead A → Part 3, Lead B → Part 2) · 9–13 Part 2/3 content of round 3 in the new template · 14 Conclusion (dark) · Backup A–C as before, Backup D = the 15-model ranking chart. Notes rewritten for slides 2–8; others kept.

## Checks

- `check_numbers.py`: OK. `check_layout.py`: layout OK. Skill `validate.py`: All validations PASSED.
- **Not done**: LibreOffice conversion (`soffice.py` and a direct `soffice --headless --convert-to pdf` with a fresh profile) produced no PDF in 5+ minutes, twice; `slides/slide-NN.png` are therefore still the round-3 images, and no slide was inspected visually. The chart PNGs themselves were inspected.

## Points for the coordinator

1. Verdicts from the rule: K8, M4, R1, T, R1-4x, R4 (vs K1) are ties; W2 (−1.536), W3 (−2.465) and **W1 (+1.012) are real** (W1 worse at 120, 140, 160).
2. Taylor coefficients: the brief wrote "learned vs fixed 0.088 vs 0.089"; the source has fixed 0.088 / learned 0.089 (Ring8) and fixed 0.056 / learned 0.055 (Product16). The chart follows the source.
3. Gaps use full precision, so K8 − K1 shows +0.295 (not 0.294 from rounded scores).
4. `make_gslides_requests.py` was not updated for `round_rect`, `role` or sections.
5. The "20k updates" figure uses the `sharing-end` claim (20000, final update of the rotation study).
6. Remaining work: render with LibreOffice (or PowerPoint), regenerate `slides/slide-NN.png`, look at every slide for overflow and gaps, especially slide 3 (dense table at 11 pt) and the axis cards.
