# Adversarial check of the ODE property derivations

2 Dec 2026 · Reviewer: one Antigravity worker, independent of the author (Claude) · Theory: [docs/report4/ode-properties/derivations.md](../../docs/report4/ode-properties/derivations.md)

## Goal

For each proposition P1 to P7: is the statement correct as written, is the proof complete, and are the hypotheses needed? Try to break each one. A gap you find is worth more than a confirmation.

## Read

`docs/report4/ode-properties/derivations.md`, `ffn.py` (for the maps), and `docs/report4/ode-properties/protocol.md` (for what the propositions will be used for).

## Questions

1. Check every step of every proof. Say "correct", "correct with an added hypothesis" (give it) or "wrong" (give a counterexample).
2. P3 is the important one. Check the equivalence of (i), (ii) and (iii), the isotopy argument, properness, the degree argument, and the midpoint bound with its constant. Does the argument that det DF is positive somewhere hold? Is the degree of the proper homotopy right? Is the statement about time-dependent smooth ODEs the right one, and is anything in it too strong?
3. P4: check the Liouville step and the claim about the Euler map, including the condition under which the series converges.
4. P7: check the gradient-flow formula, and say what changes under Adam.
5. Run a numerical check of P1, P3 (sign of the determinant against the bound), P4 and P7 on random small systems with Python. Give the script and its output.
6. List every claim in the file that is stronger than its proof.

## Scope

Work in your own worktree. Write only `handoffs/20261202-odeprop-proofcheck/report.md`. No SSH, no Torch, no training, no network. Do not change `derivations.md`; the coordinator corrects it. Do not commit, push, merge or start other agents.

## Report

`STATUS: DONE | BLOCKED | FAILED`, then a table with one row per proposition (verdict, reason, fix), then the numerical script and output, then the list from question 6. At most three pages.
