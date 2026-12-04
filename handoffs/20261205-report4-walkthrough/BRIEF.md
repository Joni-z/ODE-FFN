# Brief: a Chinese walkthrough of Report4 for the user

5 Dec 2026 · Coordinator: Claude · Worker: Antigravity

## Goal

The user asked to have Report4 explained to them ("给我讲一遍report4"). They have little time. Write one self-contained HTML page in **Chinese** that walks through the report from start to end, so that the user can present it and answer questions about it.

## Read

- `reports/report4/report4.tex` and `reports/report4/report4.pdf`: the report. It is the only source for claims.
- `reports/report4/data/claims.json`: every printed number with its source.
- `docs/report4/ode-properties/README.md` and `derivations.md`: only to explain what P1–P9 and E1–E7, S1, S2 mean.
- `refine-logs/EXPERIMENT_PLAN.md`, Addendum 10 (end of the file): one running ablation whose result is not in the report yet.

## Deliverable

`handoffs/20261205-report4-walkthrough/walkthrough.html`, under 300 KB, plus `report.md` in the same folder in the report format of `handoffs/README.md`.

Content, in this order:

1. **一句话结论** and the question the report asks.
2. **实验设置** in a few lines: model, data, recipe, FID50k, the registered rule (margin 1.000 at epoch 160 with the same sign at 120 and 140; the epoch-100 screens decide continuation only).
3. One part per main section (Sections 1 to 6 of the report): what was asked, the derivation in plain words (with the formula where the report has one), the experiment, the number, what it means, and what it does **not** show. Keep the report's scope words (for example "at the common FFN learning rate of 5e-5", "on CelebA128", "post hoc").
4. The supporting pages in a short list: what each table or figure shows.
5. **可能被问到的问题**: 6 to 10 likely questions from a professor with short answers taken from the report, including the deviations (G2 and T continued after their screens, K1-4x's unknown epoch-160 FID) and the limitations.
6. **正在跑的消融**: Addendum 10 in three lines, marked as not yet in the report.

Figures: at least two simple inline SVG charts drawn from the report's numbers (for example the epoch-160 FID50k of all models in Table 1 with native marked, and the learning-rate story R1 / N1 / N1i-4x / R1-4x). No external images.

## Rules

- Every number must appear in the report or in `claims.json`. Print scores to three decimals as the report does. Do not compute new results and do not add claims the report does not make.
- Model names, P/E labels and technical terms stay in English. The explanation is in Chinese, short sentences.
- The HTML is shown inside an Orca chat:
  - one complete file with inline styles and scripts, no network requests (inline SVG only);
  - nothing sized to `100vh`;
  - colours from Orca's theme variables with fallbacks, e.g. `background:var(--background,#fff);color:var(--foreground,#171717)`; charts use `var(--chart-1,#2563eb)` to `var(--chart-5,...)`;
  - never redefine those variables on `:root`; use other names for local colours;
  - readable in light and dark themes and in a normal browser.
- Edit nothing except the two files above. Do not commit, push or touch `main`. No GPU, no Torch.
- Time limit 60 minutes. If something in the report seems wrong, list it in `report.md` instead of changing it.
