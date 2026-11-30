# Report4: the twin to epoch 160 and the late-checkpoint check

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Evidence: [twin results](../../docs/celeba128-twin-20261201/README.md#results-at-epoch-160-addendum-3), [late checkpoints](../../docs/report4/late-checkpoints/README.md)

## Goal

`reports/report4/report4.pdf` reports two new completed results and the revised conclusion that follows from them, with the verifier at `RESULT PASS`, six pages in total and the hypothesis on page 3:

1. The twin ran to epoch 160 (Addendum 3): T − W3 is negligible and T − native is a difference.
2. The Ring8 lead at matched compute does not survive scoring every late checkpoint: it reverses against SwiGLU64 and is mixed against Free ISRU.

## Context

- Draft, generator and verifier: `reports/report4/`. Earlier rounds: `handoffs/20261201-report4-verify/`, `handoffs/20261201-report4-verify-robust/`, `handoffs/20261201-report4-twin/`.
- Twin evidence: `docs/celeba128-twin-20261201/results.json` and `results.csv` (all eight epochs, collected with `--study twin results`, launch commit `65dab59`).
- Late-checkpoint evidence: `docs/report4/late-checkpoints/results.csv`, `results.json` and `decision.json`, with the rule in `protocol.md`.

## Scope

Only files under `reports/report4/`.

## Requirements

The prose below is Claude's. Keep its content. Adjust only line breaks or minor wording if the page limit forces it, and list every change in your report. If the main text no longer fits three pages, you may shorten the "Three further controls point the same way" paragraph of Section 3 by moving its numbers to a supporting table; say exactly what moved.

### Section 1: replace the paragraph that begins "There are three findings." with

> There are three findings. First, sharing is associated with a slightly lower rotation-symmetry error on Ring8, but the registered tests do not support an equivariance bias as the explanation of its advantage. Second, that advantage does not survive the choice of checkpoint: at matched training compute the shared state flow leads on Ring8 at its endpoint, but scored at every late checkpoint its lead reverses against SwiGLU, and on Product16 it trails ordinary FFNs. Third, on CelebA128 the gap between the parameter-matched ODE block and native SwiGLU comes from width and from SwiGLU's gate. Narrowing SwiGLU to the ODE block's width reproduces the whole gap, spending the operator's parameters on width closes 44--71\% of it, and an ungated MLP at matched parameters leaves the rest. Removing the ODE's nonlinear response changes nothing measurable at width 1200 or 3071.

### Section 3: after the paragraph that ends "that Report~3 traced to symmetry breaking.", add

> The endpoint, however, is one draw from a noisy trajectory. Scored on the same banks at every late checkpoint (the last 20\% of each run), the midpoint model's SW2 ranges from 0.071 to 0.237 with median 0.101, against medians of 0.109 for Free ISRU and 0.085 for SwiGLU. Under a rule fixed before scoring, the lead is mixed against Free ISRU (3 of 5 midpoint checkpoints below its median) and reverses against SwiGLU (1 of 5).

and replace the last sentence of the section ("The ODE block's synthetic advantage is real ... is established.") with

> On Ring8, then, the ODE block's lead at matched compute holds at its endpoint but not across its late checkpoints, and Section~2 shows that an equivariance bias does not explain it.

### Section 4: in the twin paragraph, replace everything after "This is an ungated SiLU MLP of width 3071 with W3's parameter count and initial weights." with

> A screen fixed in advance stopped it at epoch 100, when it lay within 1.0 FID of W3 at epochs 80 and 100 ($+0.026$, $-0.755$). Because W3 had also been within the margin of SwiGLU at epoch 100, we then registered and ran its continuation to epoch 160 from the saved epoch-120 checkpoint. Against W3 the twin is negligible ($-0.129$, $+0.390$, $+0.179$ at epochs 120, 140 and 160): at width 3071, as at 1200, the ISRU response contributes nothing measurable. Against SwiGLU it is a difference ($+0.825$, $+1.597$, $+1.199$): an ungated MLP at matched parameters trails SwiGLU, so the remaining gap belongs to SwiGLU's gate.

### Section 5: replace the body before the Limitations paragraph with

> \textbf{Hypothesis.} At matched width, the ODE block computes no more than an ordinary FFN of that width, and at matched parameters it can only lose, because its operator spends parameters that the ordinary FFN spends on width. Every completed control agrees. At epoch 160, K1 and SwiGLU narrowed to K1's width differ by 0.213 FID, and W3 and its response-removed twin by 0.179; removing the response at width 1200 changed FID by less than 0.8 at every judged epoch. On Ring8 the shared state flow's one lead does not survive the choice of checkpoint. The hypothesis would be refuted by an ODE block that beats the ordinary FFN of its own width by the 1.0 margin at epochs 120--160. The remaining candidate is W2, whose rank-192 operator couples hidden units at SwiGLU's width; its response-removed twin is a single run like W3's. We will also extract the operators that W1--W3 saved at initialization and that all four runs saved at the eight milestones, to record how $P$ evolves during training.

Keep the Limitations paragraph unchanged.

### Supporting pages

- CelebA table and figure: the twin now has all eight epochs. Drop "screen stopped at epoch 100" from its label, and note in the caption that the screen stopped it at 100 and the registered continuation resumed from the epoch-120 checkpoint.
- Add the twelve late-checkpoint scores (model, update, pooled SW2) and the two verdicts to the equal-compute supporting table or a new small table next to it.
- Every new number in the main text and every new table cell is bound to the evidence files above and recomputed by the verifier.

### README

Update `reports/report4/README.md` to the new findings and the new next step, in one or two sentences each.

### Build and verify

`bash reports/report4/build.sh`, then `python3 reports/report4/verify_report.py` with `RESULT PASS`.

## Acceptance checks

- The verifier summary in full, and the `pdftotext` rendering of the four changed passages.
- `git status` shows only files under `reports/report4/`.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if a number in the prose does not match the evidence, if the text cannot fit three main pages even after moving the "Three further controls" numbers, or if the verifier cannot bind a claim.

## Approvals

Local work only. Do not commit, push or merge.
