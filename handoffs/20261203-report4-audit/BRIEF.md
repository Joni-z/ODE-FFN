# Independent audit of the final report draft

3 Dec 2026 · Auditor: one Antigravity worker that wrote none of it · Coordinator: Claude · **Due in 45 minutes.**

## Goal

Find every sentence in `reports/report4/report4.tex` (with `data/k1-4x.tex`, the tables and the captions) that is wrong, stronger than its evidence, ambiguous, or missing a caveat that changes its meaning. A finding is worth more than a confirmation.

## Read

- `reports/report4/report4.tex`, `data/*.tex`, `report4.pdf`.
- The evidence that the text names: `docs/report4/ode-properties/README.md`, `protocol.md`, `derivations.md`, `literature.md`, the CSV tables beside them, `docs/celeba128-*/` result folders, `docs/report4/sharing-equivariance/`, `sharing-late/`, `equal-compute/`, `late-checkpoints/`.
- Recompute at least ten numbers of the main text yourself from the CSV or JSON files, including 25.721, 1.317, 0.070, 2.648, 2.622, 22 of 24, 2,094, 0.848, 1.008 and 54.693.

## Questions

1. Is each sentence supported by what the evidence shows, with the right scope (one seed, the factors tested, epoch 100 or 160, the synthetic tasks)?
2. Does any sentence present as established something that the evidence calls a hypothesis, post hoc or unregistered? Does any claim of novelty remain? Is any reading of a registered rule stated without the rule or its outcome?
3. Is the mathematics of Sections 3 and 4 stated with the needed hypotheses, as in `derivations.md`?
4. Would a reader who sees only the three main pages be misled about anything? What is the single most important caveat that is missing?
5. Language: mark sentences that a professor would find unclear, with a rewrite in one line.

## Scope

Work in your own worktree. Write only `handoffs/20261203-report4-audit/report.md`. No SSH, no Torch, no training, no network. Change nothing else, do not commit, push, merge or start other agents.

## Report

`STATUS: DONE | BLOCKED | FAILED`, then a table with one row per problem: severity (must fix, should fix, optional), the quoted sentence, what is wrong, the evidence, and a one-line replacement. Then the numbers you recomputed with your value and the printed one. Then answers to the five questions in at most five lines each.
