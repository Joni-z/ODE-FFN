# Brief: Addendum 10 evidence and the Report4 update

5 Dec 2026 · Coordinator: Claude · Worker: Codex

K1-4x and R1-4x were continued from epoch 100 to 160 ([plan, Addendum 10](../../refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation)). All 12 jobs completed. The outcome and the registered readings are already in the plan. Two parts: first the evidence, then the report.

## Part 1: evidence

The receipts are on Torch. `ssh torch` works through an open master connection: use it read-only (no `sbatch`, `scancel` or file changes on Torch). If the connection is gone, stop with `STATUS: BLOCKED`.

- Runs: `/scratch/zz5070/ODE_FFN/runs/celeba/20261203-isrud-4x-w1200-k1-s0` (study `k14x`, arm `isru_d_4x`) and `.../20261203-linear-4x-w1200-s0` (study `lrcontrols`, arm `linear_shell_4x`). Ledgers: `operations/celeba-k1-4x-20261203/training/launch.json` and `operations/celeba-lr-controls-20261203/training/launch.json`, now 16 jobs each for the continued arm's study (10 screen jobs, 6 continuation jobs). The earlier ledgers are saved as `launch.before-addendum10.json`. Submission log: `operations/addendum10-20261205/submit.log`.
- Extend `scripts/collect_celeba_ablation.py` so that `results` and `status` accept these ledgers for exactly the Addendum 10 continuation jobs (job IDs 25683200–25683211 and 25683282–25683294, launched by `scripts/continue_after_deviation.py`), and refuse any other change. Keep every existing check for the other studies.
- Write epochs 120, 140 and 160 into `docs/celeba128-k1-4x-20261203/results.{json,csv}` and `docs/celeba128-lr-controls-20261203/results.{json,csv}` with full precision, job IDs, GPU types and GPU-hours (4.480 for the 12 jobs). Record the deviation and the budget amendment. Add the five contrasts of the plan's outcome table with the rule's verdicts, computed by code.
- Update `tests/check_celeba_k14x_results.py` and `tests/check_celeba_lrcontrols_results.py` and run them.
- Add a short section "Continuation to epoch 160 (Addendum 10, 5 December)" to both READMEs, with the table and a link to the plan. No interpretation beyond the plan's outcome.
- Descriptive, if the snapshots exist: folded maps and median ‖P‖₂ of K1-4x at 120, 140 and 160 with the E3b code (`docs/report4/ode-properties/geometry-k14x*`). Add them as new rows or a new file, without changing earlier rows. Skip this item and say so if it would take more than 30 minutes.

## Part 2: Report4

`reports/report4/` is a draft (not finalized). Keep three main and at most four supporting pages, margins and fonts unchanged. Every new number gets an `\ev` key that `verify_report.py` recomputes from the committed evidence. Rebuild with `bash reports/report4/build.sh`, rerun `python3 -B reports/report4/verify_report.py`, look at every page.

1. **Section 1.** K1-4x is no longer unknown: "K1-4x, the only ODE block tested at a larger rate, was continued to epoch 160 under a recorded deviation and was negligible against native (24.586 against 24.304)." The screens paragraph adds that K1-4x and R1-4x continued after missing their screens, under an amendment recorded before their later FIDs, and that the compute cap was raised from 3.5 to 5.0 GPU-h before any later FID was read (4.480 used).
2. **Linear factors (Sections 1, 3 and 6).** The current claim "On CelebA128 a larger effective learning rate explains their measured advantage for the factors tested" no longer holds as stated. Replace it with the plan's reading: raising only the MLP's rate by 4 beat R1 at the base rate (1.317), but at an equal factor of 4 R1-4x beat N1i-4x by 1.487, a registered difference whose epoch-100 screen had pointed the other way (+0.070). The order of N1, R1, N1i-4x and R1-4x matches their effective steps if the factors multiply the step by about 3 (E7c). This is consistent with the effective-learning-rate reading, but no MLP was trained at R1-4x's effective rate, so it is not established. Change the conclusion's falsification sentence to match.
3. **Section 5.** Replace the K1-4x paragraph (`data/k1-4x.tex`) by the result: K1-4x − R1-4x negligible at factor 4 (−0.117, +0.317, +0.352), so the ISRU response adds nothing measurable there either; the epoch-100 lead of 1.006 did not last. R1-4x is negligible against native (−0.070 at 160) with 95.8M inference parameters against 130.4M. Native SwiGLU was trained to epoch 160 at the base rate only (S4 stopped at epoch 100).
4. **Tables and figure.** Table 1: add K1-4x and R1-4x. Its caption says which models used the factor 4 and gives inference parameters (R1 and R1-4x collapse to 95.8M; say "inference"). Table 2: epoch-160 values for K1-4x and R1-4x. Table 3: extend the K1-4x and R1-4x rows to 160 and add K1-4x against R1-4x. Figure 2, panel "Nonlinear response": the K1-4x and R1-4x curves to 160.
5. **Limitations.** Add: epoch-100 screens reversed after epoch 100 in R1-4x and K1-4x, so the six stopped arms (N1i, N1i-2x, N2, S4, T2, Gexp) have unknown epoch-160 results; native SwiGLU's FFN rate was tested to epoch 160 at the base rate only; FIDs after epoch 100 for these two arms ran on A100, the others on mixed cards.
6. **Space.** To fit, shorten Section 2 and the E7 paragraph, or move the S2b paragraph to a supporting page with one sentence left in the main text. Say what moved.

## Rules

- Edit only `scripts/collect_celeba_ablation.py`, the two test files, the two docs folders named above, `docs/report4/ode-properties/geometry-k14x*` (new rows or files only), `reports/report4/` and your round report. Do not touch `refine-logs/`, `STATUS.md`, other docs, Reports 1 to 3, or Torch.
- Do not commit, push or merge. No GPU. Time limit 2 hours.
- If the evidence disagrees with the plan's outcome table, stop and report it instead of writing it.
- Report as `handoffs/20261205-addendum10-report/round-1-report.md` in the format of `handoffs/README.md`: files changed, commands with exit codes, the verifier's final lines, the page count, what moved.
