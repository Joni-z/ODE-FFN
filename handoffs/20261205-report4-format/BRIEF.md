# Brief: give Report4 the format of Reports 2 and 3

5 Dec 2026 · Coordinator: Claude · Worker: Codex

The user asked that Report4 have the same format as the earlier reports. `reports/report3/` is the template. Do not edit anything under `reports/report1/`, `reports/report2/` or `reports/report3/`; read them only.

## What must match Report3

Read `reports/report3/report3.tex`, `report3.pdf`, `README.md` and `EVIDENCE.md` first.

1. **Preamble.** Use Report3's preamble exactly: `margin=0.85in` on all sides, `\parskip` 5pt, `\linespread{1.035}`, the same caption setup, plain `\section` for main sections and `\appendix` before the supporting sections, so that they are lettered A, B, C, D. Keep only the macros Report4 needs (`\ev`, `\jitcode`, `\evidenceindex`, `\prooflink`) and set `pdftitle` to the new title. Remove `\mainsection` and the tightened spacing.
2. **Title block** as in Report3: `ODE-FFN: Progress Report 4`, subtitle `What does a hidden ODE add to an FFN?`, then `Zhizhe Zhang | NYU Shanghai` on one line and `5 December 2026` on the next.
3. **Section 1** is called `Project and main progress` and opens, as Report3 does, with a short description of the project before the results.
4. **No tables or figures in the main text.** Report3's README records the professor's readability feedback: connected main text, short equations, and references to supporting material instead of tables embedded between paragraphs. Move Table 1 and Figure 1 to the appendix pages and cite them from the text. Keep the two short displayed equations (P1 collapse and the Euler map) if they fit.
5. **Captions** as in Report3, below each table and figure.
6. **Pages.** Three main pages and at most four appendix pages, like Report3. Each appendix section starts on a new page.
7. **README.md** in Report3's structure: title, a status line (draft for the user, not finalized), the read link and page layout, the central question, the main result in a short paragraph, a sentence on the layout, and a "Source and build" list. Add **EVIDENCE.md** in Report3's form: a table "Report claim | Source | Comparison represented" with one row per main claim, linking to the evidence folders already cited by Report4 (`docs/report4/ode-properties/`, `docs/celeba128-*`, `refine-logs/EXPERIMENT_PLAN.md`).

## What must not change

- Every number, claim, scope word, deviation and limitation in the current text. You may shorten wording or move a paragraph to an appendix page to fit three main pages; say what moved. If something cannot fit without dropping a claim, stop and ask.
- Every printed number stays bound by `\ev` and recomputed by `verify_report.py`. Update the verifier's page, section and layout checks for the new structure (lettered appendices, no main-text floats, three main pages) and keep all its number and table checks.

## Checks and report

Run `bash reports/report4/build.sh` and `python3 -B reports/report4/verify_report.py`, render every page and compare pages 1 and 4 with Report3's pages 1 and 4. Report as `handoffs/20261205-report4-format/round-1-report.md` in the format of `handoffs/README.md`: files changed, what moved, the verifier's final lines, the page count.

Edit only `reports/report4/` and the round report. Do not commit, push or merge. No GPU, no Torch. Time limit 75 minutes.
