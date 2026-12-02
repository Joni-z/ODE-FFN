# Review: overparameterization M0 (N1i, N1i-2x, N1i-4x, N2)

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_8178dc237233`) · **Accepted**

- **Scope.** Only the files named in the brief changed. `model_jit.py` is untouched.
- **Read:** the diff of `ffn.py`, `main_jit.py`, `util/misc.py`, `util/ablation_proof.py`, `util/celeba_ablation.py`, `scripts/`, and the wrapper; and the first 190 lines of `tests/check_celeba_overparam.py`. The other test changes were not read line by line.
- **Rerun by the reviewer:** `tests/check_celeba_overparam_results.py` (5 tests) and the arm checks of `tests/check_celeba_overparam.py`: N1i equals R1's initial FFN outputs (unrounded float64 4.439e−15, float32 2.161e−6), the collapsed N2 equals the uncollapsed one (5.218e−15 in float64), native state and RNG unchanged. The legacy replay of the 15 earlier arms and the CUDA preflights were not rerun; their receipts are in `cpu.json` and `readiness.json`.
- **Budget gate.** The empirical projection is 14.225 GPU-h against the registered 15. N2's estimate is 4.518, above the approximate 4 per arm. The actual cap is 18 GPU-h and is enforced by watching `status`.
- **Learning rate.** The 2x and 4x arms scale only the two projection matrices of each block. All other parameters keep the recipe.
- **Next.** Merge, launch the epoch-100 screens from a frozen Torch checkout of the merged commit, register the launch commit.
