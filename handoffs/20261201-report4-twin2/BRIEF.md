# Report4: add W2's twin screen

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Evidence: [W2 twin screen](../../docs/celeba128-twin2-20261201/README.md#screen-result-1-december-stopped), [screen.json](../../docs/celeba128-twin2-20261201/screen.json)

## Goal

`reports/report4/report4.pdf` reports the W2 twin screen, with the verifier at `RESULT PASS`, six pages and the hypothesis on page 3. Same machinery and conventions as `handoffs/20261201-report4-final-evidence/`.

## Scope

Only files under `reports/report4/`.

## Requirements

The prose is Claude's; keep its content, adjust only line breaks or minor wording for the page limit, and list every change.

1. **Section 1**, in the findings paragraph, change "changes nothing measurable at width 1200 or 3071." to

> changes nothing measurable at width 1200, 2048 or 3071.

2. **Section 4**, at the end of the twin paragraph (after "so the remaining gap belongs to SwiGLU's gate."), add

> The same screen applied to W2, whose rank-192 operator couples hidden units at SwiGLU's width, also stopped at epoch 100: its response-removed twin, an ungated MLP of width 2048, lay within 1.0 FID of W2 at epochs 80 and 100 ($-0.092$, $-0.346$).

3. **Section 5**, in the hypothesis paragraph, replace the sentences from "removing the response at width 1200 changed FID by less than 0.8 at every judged epoch." through "its response-removed twin is a single run like W3's." with

> removing the response changed FID by less than 0.8 at every judged epoch at width 1200, and by less than 0.4 at epochs 80 and 100 at width 2048 with a coupling operator. On Ring8 the shared state flow's one lead does not survive the choice of checkpoint. The hypothesis would be refuted by an ODE block that beats the ordinary FFN of its own width by the 1.0 margin at epochs 120--160; none of the blocks tested here does.

   Keep the following sentence about extracting the operators, and the Limitations paragraph, unchanged.

4. **Supporting pages:** add T2 (W2's twin) to the CelebA table and figure for epochs 20 to 100, labelled as a screen stopped at epoch 100, with its source in `docs/celeba128-twin2-20261201/screen.json` (receipts verified against launch commit `2911e0d`).

5. Bind every new number in the verifier and recompute every new cell. Update `README.md` in one sentence.

6. `bash reports/report4/build.sh`, then `python3 reports/report4/verify_report.py` with `RESULT PASS`. Report the full summary and the `pdftotext` rendering of the three changed passages.

## Stop conditions

`STATUS: BLOCKED` if a number does not match the evidence, the main text cannot fit three pages, or a claim cannot be bound.

## Approvals

Local work only. Do not commit, push or merge.
