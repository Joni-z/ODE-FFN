# Report4: add the odd-checkpoint follow-up to the sharing section

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Evidence: [sharing-late](../../docs/report4/sharing-late/README.md), [decision.json](../../docs/report4/sharing-late/decision.json), [results.csv](../../docs/report4/sharing-late/results.csv)

## Goal

`reports/report4/report4.pdf` reports the registered odd-checkpoint follow-up in Section 2 and in the sharing supporting page, with the verifier at `RESULT PASS`, six pages and the hypothesis on page 3. Same conventions as the earlier Report4 rounds.

## Scope

Only files under `reports/report4/`.

## Requirements

1. **Section 2**, after the sentence that ends "and that result is not stable across the checkpoints of one seed.", add (Claude's prose; adjust only line breaks or minor wording for the page limit, and list every change):

> Medians over the 16k, 18k and 20k checkpoints suggested the predicted shrinkage, so we registered it and tested it on the never-sampled 15k, 17k and 19k checkpoints. There the shared model has no Ring8 advantage over independent stages ($-0.009$), and its advantage over SwiGLU persists on every law.

2. **Sharing supporting page:** add a small table of A_med (comparator median minus Shared median over 15k, 17k and 19k) for the four comparators and four laws, with the two verdict columns from `decision.json`, captioned as the registered odd-checkpoint follow-up. Recompute every cell in the verifier from `results.csv`.

3. Bind the new numbers in the verifier, update `README.md` in one sentence, build, and run the verifier to `RESULT PASS`. Report the full summary and the `pdftotext` rendering of the new passage.

## Stop conditions

`STATUS: BLOCKED` if a number does not match the evidence, the main text cannot fit three pages, or a claim cannot be bound.

## Approvals

Local work only. Do not commit, push or merge.
