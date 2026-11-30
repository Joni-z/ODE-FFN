STATUS: BLOCKED

**W1–W3 passed every CPU and CUDA check. The only open item is the dense K1 E0 replay.** Job `25130927` was still pending after 3 h 00 min 23 s, which triggered the brief’s stop condition. Native SwiGLU reproduced its historical FID50k at **24.304**. E0 remains `PENDING`, and no 160-epoch run was submitted.

## Changes

| | Files |
|---|---|
| Modified model and checkpoint code | `ffn.py`, `main_jit.py`, `util/misc.py` |
| Modified study and launch machinery | `util/celeba_ablation.py`, `util/ablation_proof.py`, `scripts/celeba_ablation_stage.py`, `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py`, `slurm/celeba_ablation.slurm` |
| Modified existing CUDA timing harness | `tests/check_celeba_ablation.py` |
| Created | `tests/check_celeba_width.py`, `slurm/celeba_width.slurm` |
| Created under `docs/celeba128-width-20261130/` | `README.md`, `cpu.json`, `readiness.json`, `timing.json`, `E0.json` |

The [study README](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/README.md) contains the launch commands, run directories, FID paths and exact M0 submission commands. All changes are uncommitted in the assigned worktree. No files were deleted.

## Checks

All three arms had the exact registered parameter count. On one A100-SXM4-80GB at batch 256, each completed eight optimizer updates and the Heun50 timing check. [Readiness](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/readiness.json) · [Timing](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/timing.json)

| Arm | Total params | FFN params/block | Max error vs. dense K1, float64 | Seconds/update | Projected GPU-h, including 8 FIDs |
|---|---:|---:|---:|---:|---:|
| W1 shared | 130,347,264 | 4,718,592 | 0 | 0.127 | 10.171 |
| W2 rank-192 | 130,347,264 | 4,718,592 | 3.55×10⁻¹⁵ | 0.124 | 10.105 |
| W3 diagonal | 130,402,536 | 4,723,198 | 0 | 0.119 | 10.291 |

All six existing configurations matched commit `c21d127a` on initial tensors, fixed-batch loss and gradients. W1 received gradients from both uses of its operator, had one optimizer entry, and retained the tie after loading the model and each EMA. All three arms preserved the native backbone and RNG state and rejected mismatched resumes. [CPU evidence](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/cpu.json)

The following commands each exited **0**. `PY`, `T` and `AUTHOR` identify the interpreter, temporary output directory and upstream fixture used.

```bash
PY=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
T=/var/folders/nd/m51rck1n5_1d86w6w53xpryr0000gn/T/tmppa3z6z7h
AUTHOR=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official

"$PY" -B tests/check_celeba_width.py --output docs/celeba128-width-20261130/cpu.json
"$PY" -B tests/check_celeba_ablation.py --device cpu
"$PY" -B tests/check_celeba_ablation_schedule.py
"$PY" -B tests/check_wide_ffn.py --device cpu --output "$T/wide.json"
"$PY" -B tests/check_periodic_eval.py --output "$T/periodic.json"
"$PY" -B tests/check_upstream.py --upstream "$AUTHOR"
"$PY" -B tests/check_midpoint_transfer.py
"$PY" -B tests/check_unconditional_sampler.py
"$PY" -B scripts/submit_celeba_ablation.py --study width --dry-run
"$PY" -B scripts/collect_celeba_ablation.py --study width preflight
git diff --check
git status --short --untracked-files=all
```

The dry run printed `24 training allocations, 24 FID50k allocations; dry run`. The dependency check verified each FID follows its own checkpoint and each training stage follows the previous training stage. All 23 source hashes matched between the worktree and Torch. Git status listed only the files above.

| Torch check | Job | Outcome |
|---|---:|---|
| W1 / W2 / W3 preflight | `25130923` / `25130924` / `25130925` | All `COMPLETED`, exit `0:0` |
| Native E0 | `25130926` | `COMPLETED`, exit `0:0`. FID **24.30356739484563** against **24.30356788635254** |
| Dense K1 E0 | `25130927` | `PENDING (Priority)` in `l40s_public`, zero GPU time at 04:44:50 UTC |

## Questions

1. May I continue past the three-hour limit and collect the result from the existing K1 job `25130927` when it finishes?

## Notes

I requested A100s for timing and the earlier replay’s GPU types for E0. Slurm rejected an attempt to widen the pending jobs’ partitions. K1 remains in its original queue. The launcher requires both E0 scores to pass. [E0 receipt and queue record](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/E0.json)

R1/R4’s receipts remain bound to `9bb73f5`. Their historical source-hash checks require that revision.