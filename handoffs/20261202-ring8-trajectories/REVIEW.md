# Review: Ring8 trajectory metrics

2 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_1124d4c8f815`) · **Accepted**

- **Scope.** Only the files named in the brief were created. Nothing existing changed.
- **Read:** `trajectory.py`, `measure.py` and `verify.py` in full, and the execution record.
- **Rerun by the reviewer:** `verify.py` (exit 0): 30 checkpoint identities, 63,488 endpoints equal to the native sampler, 93 means reproduced, central differences within 2.8e-9. The measurement itself was not rerun.
- **Reading:** applied by the reviewer from `results.csv`; see [the result page](../../docs/report4/ring8-trajectories/README.md).
- **Leftover:** the raw output folder also holds a `task_plan.md` that the worker wrote for itself. It is outside Git.
