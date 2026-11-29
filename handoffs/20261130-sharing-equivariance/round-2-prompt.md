Round 2. Good catch: scoring the broken laws against orbit-expanded targets would have hidden exactly the effect under test. Both questions are answered below. They are recorded as Amendment 1 in `docs/report4/sharing-equivariance/protocol.md` on `main`; your worktree does not have that edit, so do not touch `protocol.md`.

1. **Approved: the law-aware target replicas.** For each base target, replay its mode uniform u and Gaussian noise n. For rotation j = 0…7 use (u + j/8) mod 1 and n rotated by jπ/4, then map through the law's own inverse CDF over modes, means and standard deviation.
   - Before using it, show that for Ring8 it reproduces the four archived target banks. Report the largest absolute difference: zero is expected, otherwise it should be at roundoff level (≤ 1e-12).
   - For the scored Ring8 results, keep using the archived bytes.
   - For each broken law, report per-bank mode counts against the law's weights.
   - Change only the generation target banks:
     - sources stay orbit-expanded, because the Gaussian source is C8-invariant;
     - field-bank inputs stay orbit-expanded, because the decomposition needs complete orbits, with the oracle evaluated exactly at every point.
2. **Approved: the Stage0 reference.** Score the archived Stage0 20k checkpoint (`contrast_operator_midpoint4`, the mean-preserving path you found) on the same four Ring8 banks, original and projected. Its retrained 20k endpoint is checked against this, as the other four are checked against `comparison.json`.

Everything else in the brief stands. That includes the profiling step, the 48-hour fallback and the approvals (Mac mini only). Continue with the queue once these checks pass, and end with the usual report.
