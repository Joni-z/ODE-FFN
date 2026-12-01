# Report4: add the gate-ODE result

2 Dec 2026 · Implementer: Codex · Reviewer: Claude · Evidence: [gate README](../../docs/celeba128-gate-20261202/README.md), [screen.json](../../docs/celeba128-gate-20261202/screen.json), [results-g2.json](../../docs/celeba128-gate-20261202/results-g2.json)

## Goal

`reports/report4/report4.pdf` reports the gate-ODE study, with the verifier at `RESULT PASS`, six pages and the hypothesis on page 3. Same conventions as the earlier Report4 rounds.

## Scope

Only files under `reports/report4/`.

## Requirements

The prose is Claude's; keep its content, adjust only line breaks or minor wording for the page limit, and list every change. If the main text no longer fits three pages, first move the numbers of the "Three further controls point the same way" paragraph of Section 3 to a supporting table and shorten that paragraph to one sentence; say exactly what moved. Do not shrink the margins or the font further.

1. **Section 1**, at the end of the findings paragraph (after "changes nothing measurable at width 1200, 2048 or 3071."), add

> Integrating SwiGLU's gate as an ODE does not help either.

2. **Section 4**, after the sentence about W2's twin (ends "($-0.092$, $-0.346$)."), add

> Because the remaining gap belongs to the gate, we also treated the gate as an ODE. SwiGLU's $g\odot v$, with $g=\mathrm{SiLU}(W_1x)$ and $v=W_2x$, is one Euler step of $z'=(g-1)\odot z$ from $z(0)=v$. With native SwiGLU's parameters and initialization, two Euler steps, $((g+1)/2)^2\odot v$, led native SwiGLU at epoch 100 ($-0.954$) but were negligible at epochs 120, 140 and 160 ($-0.078$, $+0.841$, $+0.649$). The exact solution, $\exp(g-1)\odot v$, was worse at its epoch-100 screen ($+0.783$).

3. **Section 5**, in the hypothesis paragraph, after "none of the blocks tested here does.", add

> Nor does integrating SwiGLU's gate as an ODE.

4. **Supporting pages:** add G2 (epochs 20–160) and Gexp (epochs 20–100) to the CelebA table and figure, against native SwiGLU. The caption states that Gexp was stopped at its epoch-100 screen, and that G2 missed the screen's −1.0 threshold by 0.046 and continued to 160 under a deviation recorded in the plan before any later FID.

5. Bind every new number in the verifier to `screen.json` and `results-g2.json` (receipts verified against launch commit `8937d3a`), recompute every new cell, update `README.md` in one sentence, build, and run the verifier to `RESULT PASS`. Report the full summary and the `pdftotext` rendering of the new passages.

## Stop conditions

`STATUS: BLOCKED` if a number does not match the evidence, the main text cannot fit three pages after the allowed move, or a claim cannot be bound.

## Approvals

Local work only. Do not commit, push or merge.
