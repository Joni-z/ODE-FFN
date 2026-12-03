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

## P8 (follow-up `ctx_a06ae75cf9eb`, 3 December)

**Accepted.** The coordinator's P8 was wrong as written. The reviewer's script was rerun with the same output. Corrected in `derivations.md`:

- the Euler parity needs algebraic multiplicity and excludes the eigenvalue −1;
- the frozen midpoint and even-degree Taylor statements hold for the linearized Jacobian only, and each even-degree polynomial has its own complex roots;
- the sentence about K8 is removed. K8 can fold, because its diagonal also depends on the input;
- "which no ODE flow can do" now says reverse orientation, not flip a direction. An ODE flow can flip directions in pairs.

The data check on the Euler states (36,864 states, zero mismatches) is unaffected, because none of them has an eigenvalue at exactly −1.

## P9 and E7 (follow-up `ctx_7d9c2cf6f635`, 3 December)

**Accepted.** The reviewer's script was rerun with the same output. The identity of P9 is right and its title and consequence were too strong. The E7 readings were worse: E7a would have passed on untrained random weights with a white-noise gradient (κ about 2.53 inside the registered range 1.5 to 3.0), and E7b's correlation was driven by the learning-rate sweep. Both were replaced in `protocol.md` before any E7 measurement, and a paired same-checkpoint control (E7c) was added. `derivations.md` was corrected.
