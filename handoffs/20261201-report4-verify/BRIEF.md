# Report4 draft: independent number check and build verification

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Plan: [task_plan.md](../../task_plan.md), "User review and finalization of Report4"

## Goal

`reports/report4/verify_report.py` exists and passes. It checks, without trusting `make_artifacts.py`, that every number in the draft's main text and tables equals its raw evidence, that the build reproduces the committed tables and figures, and that the PDF is clean. Every main-text number is mapped to its source in `reports/report4/data/claims.json`.

## Context

- The draft: `reports/report4/report4.tex` and `report4.pdf` (commit `2d2708b`), with `README.md`, `build.sh`, `make_artifacts.py`, `data/` and `figures/`. Claude wrote the prose, the generator and the build. This task is the independent engineering check of all three.
- Model to follow: `reports/report3/verify_report.py` (page, font, log and table-cell checks, `verification.json`).
- Raw evidence. Use these JSON and CSV files, not the Markdown READMEs, wherever a raw file holds the value:
  - sharing question: `docs/report4/sharing-equivariance/{decision.json,results.json,results.csv}`;
  - equal compute: `docs/report4/equal-compute/results.json`;
  - supporting synthetic controls: `docs/report4/tied-residual/*.json`, `docs/report4/reduced-state/*.json`, `docs/report4/midpoint-refresh/*.json` (the confirmation-stream values are in `archived-confirmation.json`, `bounded-*.json` and `same-readout-swiglu.json`; find the right file and key);
  - Report 3's sharing numbers: `reports/report3/data/evidence.json`;
  - CelebA: `docs/celeba128-width-20261130/{results.json,results.csv,E0.json}`, `docs/celeba128-ablation-20261130/results.json`, `docs/celeba128-wide-20261114/continuation-160/matched-FID.csv`, and the midpoint/K8 values at epoch 160 in `docs/report4/celeba128-midpoint/` or `docs/celeba128-wide-20261114/`.
- The main checkout has unrelated uncommitted edits. Your worktree is cut from `main` and does not see them. Leave them alone.

## Scope

You may create or change, in your worktree only:
- `reports/report4/verify_report.py` (new)
- `reports/report4/data/claims.json` (new)
- `reports/report4/verification.json` (new, written by the verifier)
- `reports/report4/make_artifacts.py` and `reports/report4/build.sh`, **only** to fix a defect you find. Report each fix with the reason.

Do not touch:
- `reports/report4/report4.tex`, `report4.pdf` and `README.md`. If the prose has a wrong or unsupported number, report it; Claude edits the prose.
- `reports/report1/`, `reports/report2/`, `reports/report3/` (finalized), `docs/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, any model or training code.

## Requirements

### Main-text numbers

- Extract every decimal number from the main text: the part of `report4.tex` before the first `\clearpage`. Skip layout values in the preamble (`0.85in`, `1.035`, `1.14`, `1.5em`) and numbers that are part of names or definitions (`Ring8`, `Product16`, `C8`, `W25`, `W50`, `G30`, `JiT-B/16`, `CelebA128`, `FID50k`, `Heun50`, `1.2` in the ISRU definition, `0.25`/`0.5`/`0.3` in the law definitions). List every skipped kind in `claims.json`.
- For each remaining number, `claims.json` records: the number as printed, the sentence it is in, the source file, the key path or CSV cell, the full-precision source value, and whether the printed value equals the source rounded to the printed precision. A derived value (a difference, a ratio, a percentage such as "44–71%", "3.0- to 4.9-fold", "15%", "1.5 times", counts such as "11 of 16") records its formula and inputs.
- Integer counts that carry a claim (for example "11 of 16", "13", "five of eight", "4,723,198") are checked the same way.
- A number whose only source is a Markdown README, a plan or an estimate (for example "about 0.05", "about 6.5 GPU-hours") is marked `readme_only` or `estimate` with the file it comes from. It does not fail the check, but it is listed in the report.

### Tables and figures

- Recompute every cell of `data/sharing-table.tex`, `data/compute-table.tex` and `data/celeba-tables.tex` from the raw files with your own code, and compare with the committed files.
- Run `build.sh` in a temporary copy of the repository (not in your worktree's `reports/report4/`) and check that `data/*.tex` come out byte-identical. Compare `figures/celeba-fid.pdf` by rendering both to PNG with `pdftoppm` at the same resolution, or by any check that ignores PDF timestamps; state which one you used.
- `figures/asymmetry.png` and `figures/ring8-sw2.png` equal their sources in `docs/report4/sharing-equivariance/figures/` by SHA256.
- The SHA256 values in `data/evidence.json` match the current source files.

### PDF

- `pdftotext -layout`: 6 pages. "Hypothesis for the next two weeks" is on page 3; "The sharing question" starts page 4; no table caption ("Table 1:") on pages 1–3.
- No `??`, `[?]` or undefined reference. `pdfinfo` names Zhizhe Zhang. Every font is embedded (`pdffonts`).
- The build log has no Overfull or Underfull box and no undefined-reference warning. Use the log from your temporary build.

### Output

- `verification.json`: date, commit checked, the check results and the counts (numbers checked, matched, derived, readme-only, estimates).
- The verifier exits non-zero on any failed check.

## Acceptance checks

- `python3 reports/report4/verify_report.py` exits 0 in your worktree, run with the system `python3` (it has Matplotlib). Paste the command and its output.
- Paste the list of `readme_only` and `estimate` claims and the list of any mismatches.
- `git status` in the worktree shows only files in scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if:
- any main-text number or table cell does not equal its raw source at the printed precision (list each one: printed value, source value, file, key);
- the temporary build does not reproduce the committed tables;
- a requirement conflicts with the files.

## Approvals

- No training, no Slurm and no access to Torch. Everything runs on Mac mini from committed files.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
