# Report4: fold in the twin screen and the new next-step section

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Evidence: [twin screen](../../docs/celeba128-twin-20261201/README.md#screen-result-1-december-stopped), [screen.json](../../docs/celeba128-twin-20261201/screen.json)

## Goal

`reports/report4/report4.pdf` reports the completed twin screen at the end of Section 4 and carries the new hypothesis section below. The verifier passes: every main-text number is bound to raw evidence, all table cells are recomputed, and the PDF still has three main pages and three supporting pages (six in total, the hypothesis on page 3).

## Context

- The draft, its generator and its verifier: `reports/report4/` (`report4.tex`, `make_artifacts.py`, `data/`, `figures/`, `verify_report.py`, `README.md`, `build.sh`). Earlier rounds: `handoffs/20261201-report4-verify/` and `handoffs/20261201-report4-verify-robust/`.
- The twin: W3 with each flow y + p ⊙ q(y) replaced by y + p ⊙ y. It ran as an epoch-100 screen and was stopped under the rule in `refine-logs/EXPERIMENT_PLAN.md`, Addendum 2. Receipts for epochs 20 to 100, verified against launch commit `65dab59`, are in `docs/celeba128-twin-20261201/screen.json`.
- `tectonic` is the available LaTeX engine (`build.sh` picks it).

## Scope

Change only files under `reports/report4/`. Reports 1–3 and every other path stay untouched.

## Requirements

### Main text (the prose below is Claude's; keep its content, adjust only line breaks or minor wording if the page limit needs it, and list every change in the report)

1. **End of Section 4** (after the paragraph that ends "and the readings above do not change."), add this paragraph and move the twin equation (`eq:twin`) here from Section 5:

> W3's operator couples no hidden units, so its ISRU response can be removed as R1 removed K1's. Each flow becomes $(1+p_i)\odot y$, and both scalings fold into the projections:
> [equation eq:twin, unchanged]
> This is an ungated SiLU MLP of width 3071 with W3's parameter count and initial weights. We ran it as a screen fixed in advance: stop at epoch 100 if it lies within 1.0 FID of W3 at epochs 80 and 100. It did, at $+0.026$ and $-0.755$, and the remaining stages were cancelled. At width 3071, as at 1200, the ISRU response contributes nothing measurable, and the best ODE block on CelebA behaves as an ungated MLP of its width. At epoch 100 the twin is also level with SwiGLU (35.783 against 35.918). W3 was within the margin of SwiGLU at that epoch too (+0.620) and fell behind only later, so whether SwiGLU's gate explains the remaining gap is still open.

2. **Section 5, "Hypothesis for the next two weeks"**: replace the whole section body before the Limitations paragraph with:

> \textbf{Hypothesis.} At matched parameters, the gap that remains between the best ODE block and SwiGLU at epoch 160 belongs to SwiGLU's multiplicative gate. The twin is the direct test: it has neither a gate nor an ODE response, and it has W3's width and parameter count. Its epoch-120 checkpoint is saved, so continuing it to epoch 160 costs about 2.5 GPU-hours with the unchanged recipe and seed~0. With the same rule, the prediction is that the twin minus SwiGLU is a positive difference at epochs 120--160. If it is negligible instead, the gate is not the cause, an ungated MLP matches SwiGLU at matched parameters, and W3's remaining deficit is a cost of its ISRU response.
>
> At image scale the ODE response has now been removed at both widths without measurable loss. The remaining positive evidence for the ODE structure is the shared state flow's Ring8 lead at matched compute (Section~3), and Section~2 shows that this lead is not explained by an equivariance bias. We will also extract the operators that W1--W3 saved at initialization and that all four runs saved at the eight milestones, to record how $P$ evolves during training.

   Keep the existing Limitations paragraph unchanged.

3. Every number in the new prose must be bound in the verifier to raw evidence (`screen.json` for the twin; the existing sources for W3 and SwiGLU). The 2.5 GPU-hours is an estimate: bind it to the twin's `timing.json` (three remaining stage pairs, or the stages from 120 to 160 that its projection implies) and say in the claims record how it was computed. The epoch-120 checkpoint claim needs a binding too; take it from the Torch run directory read-only, or, if you cannot reach Torch, from the ledger state recorded in `screen.json` and say so.

### Supporting pages

- Add the twin to the CelebA supporting table and to the CelebA figure for the epochs it has (20 to 100), labelled as a screen stopped at epoch 100. Empty cells for 120 to 160. Recompute it in the verifier like the other cells.

### README

- Update `reports/report4/README.md`: the twin is a completed screen, not a proposal; describe the new next step in one or two sentences.

### Build and verify

- `bash reports/report4/build.sh`, then `python3 reports/report4/verify_report.py` must end with `RESULT PASS`: six pages, the hypothesis on page 3, the supporting section starting on page 4, all main-text numbers matched, all table cells recomputed.

## Acceptance checks

- `RESULT PASS` from the verifier, with its full summary in the report.
- The rendered text of the two new passages (from `pdftotext`) in the report, so that Claude can check the wording.
- `git status` shows only files under `reports/report4/`.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if the prose cannot fit three main pages without cutting content, if a number in the prose does not match the evidence, or if the verifier cannot bind a claim.

## Approvals

- Read-only SSH to Torch is allowed for the epoch-120 checkpoint check. Submit or cancel no job.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
