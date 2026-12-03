# Review: E7 effective step size

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_8921fe09bfab`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Two working notes (`task_plan.md`, `notes.md`) that the worker left in the study folder were removed by the reviewer. No evidence file refers to them.
- **Read:** `paired.py` in full and the first 150 lines of `measure.py`. `checkpoints.py`, `inputs.py`, `budget.py`, `tables.py`, `verify.py` and `execution.py` were not read line by line.
- **Rerun by the reviewer:** `verify.py` on Torch against the raw cells (exit 0, 87 cells, 16,752 rows). The medians of κ/κ₀ and the E7b ratios were recomputed from `stepsize.csv` by a separate script and agree. The measurements were not rerun.
- **Key checks by the worker:** one restored N1i-2x update equals the real trainer's bit for bit (951 tensors); F and the D arms start at the same function (FFN difference at most 1.4e−6, velocity at most 2.8e−6); the 50 update batches, the readout bank and the held-out set are disjoint.
- **Compute:** 8 H200 jobs, 0.391 GPU-h (cap 4).
- **Readings** were taken by the reviewer: see [the results page](../../docs/report4/ode-properties/README.md#e7-the-operator-is-a-step-size-amplifier-and-the-amplification-is-geometry).
- **Epoch 20 of E7c.** Both F and D1 increased the held-out loss, so the ratio of decreases has no meaning there. It is counted as "F worse" because F's increase is larger, and not as support.
