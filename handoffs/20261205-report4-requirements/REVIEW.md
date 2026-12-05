# Review: Report4 rewritten to the professor's requirements

5 Dec 2026 · Coordinator: Claude · Implementer: Codex (Orca `ctx_9fa336419b18`, rounds 2 and 3 `ctx_b0864dbf2219`, `ctx_e7fae24e051d`) · Reviewer as the professor: Claude Fable (`ctx_41dd3ccbfae4`) · **Accepted**

- **Requirements:** three text pages with the project, the idea and the final conclusion first; a response to the Report 3 comment that answers it (not supported) test by test; purpose, method and observation for every experiment; eight figures including CelebA samples from matched noise (108 GPU-seconds on Torch) and Ring8 sample clouds; limitations in plain words; two falsifiable hypotheses for the next two weeks at the end. Seven pages of figures, tables, glossary and references follow.
- **Round 1** was checked by the coordinator; **round 2** added the R1-versus-N1 gap, the fold argument and a figure-only appendix; **round 3** applied the 12 findings of the Fable review (text in the coordinator's wording).
- **Read by the coordinator:** the three text pages of every round, all pages of rounds 1 and 3 as images.
- **Rerun:** `verify_report.py`: 3 text + 7 supporting pages, 86 of 86 main-text numbers, 50 appendix numbers, 200 table cells, 8 figures against their data, 10 page renders.
