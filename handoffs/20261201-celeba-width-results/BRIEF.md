# CelebA128 width study: status and results collection for W1–W3

30 Nov 2026 · Implementer: Codex · Reviewer: Claude · Plan: [refine-logs/EXPERIMENT_PLAN.md, Addendum 1](../../refine-logs/EXPERIMENT_PLAN.md#addendum-1-30-november-three-operator-restrictions-that-buy-width-w1w3)

## Goal

Two commands exist for the width study and are checked:

- `python -B scripts/collect_celeba_ablation.py --study width status` prints where the three runs stand while they train. It writes nothing.
- `python -B scripts/collect_celeba_ablation.py --study width results` runs once all 48 jobs have completed. It verifies every receipt, writes the results table and applies the plan's two contrasts per run.

The R1/R4 `results` phase works again from the current source and reproduces its committed files byte for byte.

## Context

- W1–W3 were launched on 30 November from commit `b038c8a49cd5dd7fccc78cce223a9bf183181991` as jobs 25184464 to 25184673, under the Slurm account `torch_pr_637_tandon_advanced`. They are running or queued now. Records: `docs/celeba128-width-20261130/README.md` and `handoffs/20261130-celeba-width-m0/REVIEW.md`.
- On Torch (`ssh torch`):
  - ledger and monitor: `/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130/training/{launch,monitor}.json`;
  - launch checkout, frozen: `/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130/committed-b038c8a49cd5dd7fccc78cce223a9bf183181991/`;
  - run directories: `/scratch/zz5070/ODE_FFN/runs/celeba/20261201-{shared-w1536,lowrank-w2048-r192,diag-w3071}-s0/`.
- Read `scripts/collect_celeba_ablation.py` (`results`, `verdict`), `util/ablation_proof.py`, `util/celeba_ablation.py` and the R1/R4 results in `docs/celeba128-ablation-20261130/`.
- **Why the old phase is broken.** `results()` compares each receipt's `source_sha256` with `eval_hashes(CODE)`, the hashes of the working tree. `ffn.py` changed for the width study, so the R1/R4 phase now fails on main. The same will happen to the width study as soon as any hashed file changes, including the collector itself.

## Scope

You may change, in your worktree only:
- `scripts/collect_celeba_ablation.py`, `util/ablation_proof.py`, `util/celeba_ablation.py`
- `tests/` (a new check script, and existing ones only if an import needs it)
- `docs/celeba128-width-20261130/README.md`: add a short "Status and results" section with the two commands

Do not touch:
- `ffn.py`, `main_jit.py`, `engine_jit.py`, `denoiser.py`, `model_jit.py`, the stage script, the launcher or the Slurm wrappers
- `docs/celeba128-ablation-20261130/` (its files must come out unchanged), `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, `studies/`
- anything on Torch. Every Torch access in this task is read-only.

## Requirements

### Bind receipts to the launch commit

- Receipts are compared with the source hashes **of the ledger's `source_commit`**, read from Git (`git show <commit>:<path>` or equivalent), not from the working tree. The file set is the one `eval_hashes(root, study)` selects at that commit.
- If the commit is not in the local repository, the command fails with a clear message. It does not fall back to the working tree.
- Use this for both studies. The expected launch commits stay explicit in the code: `9bb73f5158a5070182e33eedd8f42e279aad94d9` (32 jobs) for R1/R4 and `b038c8a49cd5dd7fccc78cce223a9bf183181991` (48 jobs) for the width study.

### `results` for the width study

Same checks as R1/R4, per arm (`shared_flow`, `lowrank_flow`, `diag_flow`):
- one `sacct` call for all ledger jobs, every job `COMPLETED` with exit `0:0`;
- each `fid.json` matches its arm, epoch, ledger job id, seed 0, EMA 0.9999, 50,000 images, batch 256, sampler `single-branch Heun50` and the launch commit's hashes;
- `epochs.jsonl` covers 1 to 160, `progress.json` is complete at 160, and FIDs exist at 20, 40, …, 160;
- the parameter count equals the study's registered count;
- `operators-0000.pt` exists in the run directory. Record its SHA256 and size. Record the SHA256 that each FID receipt gives for its milestone checkpoint.

Decision, with the existing `verdict` and margin 1.0 on epochs 120, 140 and 160 (epoch 100 is reported as a screen only):
- for each run X in W1, W2, W3: `I = X − K1` and `G = X − native`, using `docs/celeba128-wide-20261114/continuation-160/matched-FID.csv` for K1 and native;
- record each delta, each verdict and the sign of the difference at 160.

Do not write the plan's combined readings or any interpretation. Claude does that.

Outputs, at full precision:
- `docs/celeba128-width-20261130/results.json`: source commit, account, references, per-arm receipts and job records (without the `command` field), and the decision block;
- `docs/celeba128-width-20261130/results.csv`: columns `epoch, baseline, K1, R1, R4, W1, W2, W3` for epochs 20 to 160. Take R1 and R4 from `docs/celeba128-ablation-20261130/results.csv`.

`results` refuses to write anything unless every check passes.

### `status` for the width study

- Works at any time, including now. Read-only on Torch and writes no file.
- Prints, per arm: completed epochs (from `progress.json` or `epochs.jsonl`, whichever exists), the count of jobs in each Slurm state, and every FID available so far to three decimals with its GPU type.
- Prints any job that is `FAILED`, `TIMEOUT`, `CANCELLED`, `NODE_FAIL` or `OUT_OF_MEMORY`, with its name. Exit code 0 when there is none, 3 when there is at least one.
- For each available FID at 100, 120, 140 or 160, also print `X − K1` and `X − native`.
- Keep it to one or two SSH calls so that it is quick on a loaded login node.

### Tests (CPU, no SSH)

A new `tests/check_celeba_width_results.py`:
1. **Verdicts.** With `remote` replaced by a local fixture (a fake ledger, `sacct` output and receipts built in a temporary directory), `results` writes the two files and gives the expected verdicts for at least: a run that is a negative difference against K1 and negligible against native; a run that is negligible against K1; and an inconclusive case (sign change between 120 and 160).
2. **Refusals.** `results` writes nothing and raises when: one job is not `COMPLETED`; one receipt has a wrong job id; one receipt's source hashes differ; an FID epoch is missing.
3. **Commit binding.** The hashes computed from Git for `b038c8a` equal the `source_sha256` stored in `docs/celeba128-width-20261130/E0.json`, with the `tests/` entries excluded as `eval_hashes` does.
4. **Status** on a partial fixture prints the available FIDs and returns 3 when a job is `TIMEOUT`.

### Regression

- Run the R1/R4 phase for real: `python -B scripts/collect_celeba_ablation.py results`. Afterwards `git status docs/celeba128-ablation-20261130/` shows no change.
- Run `--study width status` for real and paste its output.
- The existing `tests/check_celeba_ablation_schedule.py` and `tests/check_celeba_width.py` still pass. Changing the collector changes a hashed file, so `check_celeba_width.py`'s recorded `cpu.json` no longer matches the working tree. That is expected: do not regenerate `cpu.json`, `readiness.json`, `timing.json` or `E0.json`, and do not run the `preflight` or `e0` phases.

## Acceptance checks

- The new test script passes. Report the command and its output.
- The R1/R4 `results` run leaves its two files byte-identical.
- `--study width status` runs against Torch and its output is in the report.
- `--study width results` currently refuses, because the jobs are not complete, and writes nothing. Show the message.
- `git status` shows only files in scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if:
- the R1/R4 files cannot be reproduced byte for byte;
- the hashes from Git for a launch commit do not equal the receipts' hashes;
- a requirement conflicts with the code or the plan.

## Approvals

- Read-only SSH to Torch is approved. Submit, cancel, hold or modify **no** job, and write no file on Torch. If you see a failed job, report it; do not act on it.
- Use the interpreter `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python` on the Mac mini.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
