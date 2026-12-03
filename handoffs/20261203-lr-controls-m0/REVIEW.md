# Review: learning-rate controls M0 (S4 and R1-4x)

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_ad4161882adf`) · **Accepted**

- **Scope.** Only the files named in the brief changed. `model_jit.py` is untouched.
- **Read:** the full diff of `ffn.py`, `main_jit.py`, `util/`, `scripts/`, `slurm/celeba_ablation.slurm` and the two changed test files. The two new test files and the new wrapper were not read line by line.
- **Rerun by the reviewer:** the four collector tests (lrcontrols, overparam, n1, gate), and an independent check that both arms have their parent's initial state and RNG and that exactly the FFN parameters carry `lr_scale` 4. The legacy replay, the CUDA preflights and the registration simulation were not rerun; their receipts are in the docs folder.
- **Continuation.** The fallback without `afterok` applies only when Slurm reports an invalid job id, `sacct` shows the parent COMPLETED 0:0 and both checkpoints exist. Any other controller error stops the submission.
- **Budget gate.** Empirical projection 7.656 GPU-h against 9. The actual cap is 10.
- **Next.** Merge, launch the epoch-100 screens from a frozen Torch checkout, register the launch commit.
