# Review: status and results collection for W1–W3

30 Nov 2026 · Reviewer: Claude · **Verdict: accept**

One round, no questions.

## What I checked

- **Commit binding** (`util/ablation_proof.launch_eval_hashes`): the file set comes from the launch commit's own `cpu.json`, and each file is hashed from its Git blob at that commit. The function fails if the commit is absent or if the blobs differ from that record. It never reads the working tree.
- **Ledger checks** (`ledger_jobs`): the ledger's commit, job names, arms, phases, targets and output paths must equal the launcher's schedule, and every job id must be unique and present in `sacct`.
- **Receipts** (`checked_fids`): arm, epoch, ledger job id, seed, EMA, image count, batch, sampler, source hashes and checkpoint path are each compared, and the FID must be finite.
- **`results` for the width study:** refuses unless all 48 jobs are `COMPLETED 0:0`, all jobs ran under `torch_pr_637_tandon_advanced`, each run has epochs 1 to 160 and eight FIDs, the logged parameter count plus the frozen position embedding equals the registered count, and `operators-0000.pt` exists. It records I = X − K1 and G = X − native with the plan's rule and writes no interpretation.
- **R1/R4 protection:** if the reproduced R1/R4 bytes differ from the published files, the phase raises and writes nothing.
- **`status`:** two SSH calls, no file written, exit code 3 when a job has failed. It skips a half-written last line of `epochs.jsonl`.

## Reruns

On Mac mini, against Torch where noted:
- `tests/check_celeba_width_results.py`: 4 tests pass. `tests/check_celeba_ablation_schedule.py`: 3 tests pass.
- R1/R4 `results` (real): `Q1 negligible, Q2 difference`, and `docs/celeba128-ablation-20261130/` is unchanged.
- Width `status` (real): W1 at 15 of 160 epochs, W2 and W3 at 4, no FID yet, exit 0.
- Width `results` (real): refuses with `PENDING=45, RUNNING=3` and writes nothing.

## Notes

- **`verdict` changed in one edge case.** A difference of exactly zero at 120 or 140 no longer counts as having the sign of the difference at 160. The plan says "the same sign", and zero has none, so I accept it. It does not change the R1/R4 verdicts.
- **Hashed files changed on main.** `scripts/collect_celeba_ablation.py` and `util/ablation_proof.py` are in the width study's source set, so the launcher's gate no longer passes from main. This is expected. The launch checkout on Torch is frozen at `b038c8a`, and any resubmission must be made from there.
- The width `results.json` keeps `source_sha256` in each FID receipt, which makes it long. I left it.
