# Review: K1-4x M0

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_f1aeb7857e0c`) · **Accepted**

- **Scope.** Only the files named in the brief changed. `model_jit.py` is untouched.
- **Read:** the full diff of `ffn.py`, `main_jit.py`, `util/`, `scripts/` and `slurm/celeba_ablation.slurm`. The new tests, the new wrapper and the changes to existing tests were not read line by line.
- **Rerun by the reviewer:** all eight `tests/check_celeba_*_results.py` collector tests (exit 0), and an independent check that the arm has order 1, K1's initial state and RNG, 130,402,560 parameters, and `lr_scale` 4 on exactly the FFN parameters. The legacy replay of the 21 earlier configurations, the CUDA preflight and the registration simulation were not rerun.
- **Other running studies.** `overparam` and `lrcontrols` keep their ledgers and their collector tests pass. The frozen checkouts they run from are not touched.
- **Budget gate.** Empirical projection 4.132 GPU-h against 4.5. The actual cap is 5.
- **Note.** K1-4x saves its 24 operators after every epoch, as K1 does (about 138 MB per epoch), so norms and folds can be measured.
