# Review: adversarial check of the derivations

2 Dec 2026 · Coordinator: Claude · Reviewer: Antigravity (Orca `ctx_48d770ce8e68`, follow-up `ctx_c92c6922c042`) · **Accepted**

- **Scope.** Only `report.md` was written.
- **Rerun by the coordinator:** the numerical script in the report, with the project's test environment. Its output matches the report line by line.
- **Each verdict was judged on its argument, not only accepted.** All requested fixes are in `derivations.md`:
  - the title of P4 was wrong;
  - P5 and the P5 consequence were too strong;
  - the P3 proof details, the boundary case and the scope of the consequence were completed;
  - the hypotheses of P1, P2 and P7 are stated.
- **The composition lemma** is correct. "ODE" in P3 is defined as a smooth, possibly time-dependent ODE with solutions on [0, 1], which covers the requested hypothesis.
- **Effect on earlier pages.** The ODE insight page no longer says that consistency comes "from the solver, not from training".
- **Limit.** This is one independent reviewer. The proofs have not been formalized.
