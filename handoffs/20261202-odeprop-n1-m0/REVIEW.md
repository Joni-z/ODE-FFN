# Review: N1 M0

2 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_fcf67848f4da`) · **Accepted**

- **Scope.** Only the files named in the brief changed. `model_jit.py` is untouched.
- **Read:** the full diff of `ffn.py`, `main_jit.py`, `util/`, `scripts/`, the wrapper and both new test files.
- **Rerun by the reviewer:** `tests/check_celeba_n1_results.py` and the pairing check of `tests/check_celeba_n1.py` (95,842,560 parameters, 159 tensors identical to R1, formula error 0, resume refused). The legacy replay of the other arms and the CUDA preflight were not rerun; their receipts are in `cpu.json` and `readiness.json`.
- **Cost.** The projection of 9.220 GPU-h comes from the conservative timing model, which put R1 at 9.892 GPU-h. R1 actually used 5.085, so N1 is expected to cost about the same or less. It is below the 15 GPU-h cap.
- **Operator saving.** `save_operators` returns early for this arm, so the absence of P is not a problem.
- **Next.** Merge, launch from a frozen Torch checkout of the merged commit, then register the launch commit.
