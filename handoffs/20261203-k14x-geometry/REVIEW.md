# Review: E3b, folds and norms of K1-4x

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_7dd945450aee`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Nothing existing changed.
- **Read:** `evidence.py` and `measure.py` up to the scan, and the first part of `export.py`. `verify.py` and the rest were not read line by line.
- **Rerun by the reviewer:** `verify.py` on Torch (exit 0). The epoch summaries were recomputed from `geometry-k14x.csv` by a separate script and agree. The table in the worktree has the same SHA-256 as the one on Torch. The scan was not rerun.
- **Key check by the worker:** the K1 epoch-100 replay reproduced all 6,144 tokens of E3 with zero sign mismatches and zero log-determinant difference before the first K1-4x cell.
- **Compute:** one H100 job, 0.050 GPU-h (cap 1).
