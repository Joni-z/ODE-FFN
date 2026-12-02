# Report4: corrections and the ODE insight findings

2 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · Plan: [task_plan.md](../../task_plan.md)

## Goal

The Report4 draft no longer overstates what the W3 twin shows, credits W3 to width, and reports the ODE insight findings. The PDF builds and the verifier passes.

## Context

- `reports/report4/` (`report4.tex`, `make_artifacts.py`, `verify_report.py`, `build.sh`).
- Findings and numbers: `docs/report4/ode-insight/README.md` and its CSV tables. Read its "What the data do not show" section before you write anything.

## Scope

`reports/report4/` only. Do not touch `reports/report1` to `report3`, the evidence folders, `STATUS.md` or `task_plan.md`.

## Required text changes

1. **Introduction, third finding.** Replace "Removing the ODE's nonlinear response changes nothing measurable at width 1200, 2048 or 3071" with: at width 1200 (to epoch 160) and at 2048 (epoch-100 screen) it changes nothing measurable; at 3071 the test says little, because W3's flows change their input by only 1.5%.
2. **Section 4, W3 twin paragraph.** Keep the measured contrasts. Replace "at width 3071, as at 1200, the ISRU response contributes nothing measurable" by the same caveat, with the measured update size (median 0.015). Keep the statement that an ungated MLP at matched parameters trails SwiGLU.
3. **Section 4, W3 result.** The 71% is a width result. W3 behaves as an ungated SiLU MLP of width 3071.
4. **Gexp.** It was "not better" than native SwiGLU (+0.783 at epoch 100, inside the 1.0 margin), not "worse". This also applies in the introduction, the hypothesis section and the caption if they imply the stronger claim.
5. **Section 5.** Remove the sentence that promises to extract the operators. Keep the hypothesis itself.
6. **New paragraph, at the end of Section 4 or as its own short section,** at most 130 words and with these findings only:
   - K1, trained as a one-step map, depends on that exact step: its FID10k goes from 29.174 to 358.237 under eight Euler steps.
   - M4 is consistent from 4 to 16 midpoint steps (velocity 0.781%). K1's trained P is equally well resolved by four midpoint steps (flow output 0.269% for K1, 0.606% for M4), so by the registered reading this is generic.
   - In K1, R1 and M4 training enlarges the updates about 2.6 times and makes the flows contract volume. Neither is specific to the solver-trained model.
   - At least 12 of K1's 24 trained maps reverse orientation at some tokens, so they are not the flow of any ODE. None of M4's 6,144 sampled Jacobians does.
   - No ODE block makes the generative flow clearly easier to integrate than native SwiGLU.
   Do not add other interpretation.

## Requirements

1. Every new number is checked by `verify_report.py` against a CSV or JSON in `docs/report4/ode-insight/`, and the count in the verifier's final line is updated accordingly.
2. At most 6 pages. Margins stay as they are or grow. Do not shrink fonts or margins. If the text does not fit, cut the paragraph about the two verdicts at the margin to one sentence, and report what you cut.
3. Plain factual English, three decimals for scores. No claims beyond the evidence.
4. `bash reports/report4/build.sh` and `python3 reports/report4/verify_report.py` pass. Look at the rendered pages, not only the exit codes.

## Limits

Mac only. No training, no SSH, no new experiments. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a number in this brief disagrees with the evidence, or the page limit cannot be met by the allowed cut.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
