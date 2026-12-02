# Review: E3 folds, E4 diagonal interventions, E5 solver order

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_8752a503c670`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Nothing existing changed.
- **Read:** `folds.py`, `measurements.py`, `order.py`, `fid.py` and `runtime.py` in full, and the first part of `verify.py`. `dispatch.py`, `export.py`, `gate.py`, `probe.py` and `reproduce.py` were not read.
- **Rerun by the reviewer:** `verify.py` on Torch against the raw files (3,072 rows, 245,760 determinants, 1,021 medians, 288 orders, 3 slopes, 4 FID pairs pass). The measurements were not rerun.
- **Slurm:** 27 jobs COMPLETED, 1.634 GPU-hours (cap 8).
- **Readings** were recomputed by the reviewer from `geometry.csv`: see [the results page](../../docs/report4/ode-properties/README.md).
- **Note for readers.** The check "no flow with h‖P‖ < 1 has a negative determinant" had no qualifying row (all Euler rows have h‖P‖ above 1), so E3 does not test that corollary.
