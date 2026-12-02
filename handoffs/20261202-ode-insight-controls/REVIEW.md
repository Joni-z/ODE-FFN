# Review: ODE insight controls (Amendment 3)

2 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_e84668a43dc5`) · **Accepted**

- **Scope.** `git status` shows only the files the brief allows. `README.md`, `protocol.md` and trainer files are untouched.
- **Code read:** `control_maps.py`, `controls_measure.py`, `controls_queue.py`, `controls_job.sh` and the change to `verify_export.py`. `controls_export.py` was not read line by line; its output was checked instead. The Jacobian of M4 is the product over the four discrete midpoint steps, as required.
- **Rerun by the reviewer:** `python3 -B studies/ode_insight_20261202/verify_export.py` (exit 0). All reading inputs were recomputed from the time, flow and token rows with a separate script and agree.
- **Not rerun:** the raw replay on Torch and the finite-difference check. The worker's logs report both as passed.
- **Independent cross-check.** M4's median log-determinant of the discrete map (−9.854) agrees with the integrated divergence measured separately in Part 2 (−9.986, tokens pooled over the five times).
- **Slurm:** `sacct` shows eight jobs completed with exit 0 under `torch_pr_637_tandon_advanced`, 1,340 s in total (0.372 GPU-hours, cap 2). No job of ours is left.
- **Aggregation.** Control 2 pools tokens over the five times. The M4 numbers printed in the insight page before this review took the median over the times first (0.927). The pooled value is 0.936. No reading depends on the choice.
