STATUS: DONE

## Changes

R1 (`linear_shell`) and R4 (`swiglu_narrow`) are ready for PI review. Both E0 replays passed, and the projected cost of each arm is below 15 GPU-h. The launcher was dry-run only. All changes remain uncommitted in the assigned worktree.

| Action | Files |
|---|---|
| Modified | `ffn.py`, `main_jit.py` |
| Created | `util/celeba_ablation.py`, `util/ablation_proof.py` |
| Created | `scripts/celeba_ablation_stage.py`, `scripts/collect_celeba_ablation.py`, `scripts/submit_celeba_ablation.py`, `slurm/celeba_ablation.slurm` |
| Created | `tests/check_celeba_ablation.py`, `tests/check_celeba_ablation_schedule.py` |
| Created under `docs/celeba128-ablation-20261130/` | `README.md`, `cpu.json`, `readiness.json`, `timing.json`, `E0.json`, `regression-periodic.json`, `regression-wide.json` |

No files were deleted. The [launch guide](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-ablation-m0/docs/celeba128-ablation-20261130/README.md) includes the commands, run directories and FID output paths.

## Checks

**E0 reproduced both historical FID50k values.** Each job read the epoch-160 EMA checkpoint and scored 50,000 images. The acceptance tolerance was 0.3. [Full-precision evidence](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-ablation-m0/docs/celeba128-ablation-20261130/E0.json)

| Checkpoint | Historical FID | Replay FID | Absolute difference | Slurm job | GPU | Wall time |
|---|---:|---:|---:|---:|---|---:|
| Native | 24.303568 | 24.303465 | 0.000103 | 25088754 | H100 | 9m 25s |
| K1 | 27.788681 | 27.784140 | 0.004541 | 25088755 | L40S | 22m 21s |

**All three CUDA preflights passed** at batch 256 on A100s. Each ran eight optimizer steps. The projection includes 160 training epochs and eight FIDs. [Timing records](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-ablation-m0/docs/celeba128-ablation-20261130/timing.json)

| Arm | Exact parameters | Seconds/update | Heun50 seconds/batch | Peak training GiB | Projected GPU-h | Slurm job |
|---|---:|---:|---:|---:|---:|---:|
| Native | 130,405,632 | 0.111 | 3.593 | 12.999 | 9.850 | 25088794 |
| R1 | 130,402,560 | 0.112 | 3.691 | 12.427 | 9.892 | 25088795 |
| R4 | 106,939,776 | 0.097 | 3.114 | 11.321 | 9.461 | 25088796 |

The commands below ran from the assigned worktree. **Each exited 0.** For brevity, `P` is `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python`, `D` is `docs/celeba128-ablation-20261130`, and `JIT_AUTHOR` is `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official`.

| Command | Key output |
|---|---|
| `PYTHONDONTWRITEBYTECODE=1 "$P" -B tests/check_celeba_ablation.py --device cpu --output "$D/cpu.json"` | Checks **1, 2, 3, 6 PASS**. Native initial tensors, loss `4.185904502868652`, and all 182 parameter gradients matched baseline source `17b61a56`. R1 matched K1 in all 12 blocks. R4 passed Xavier/zero-bias replay. Both arms rejected wrong FFN and width on resume. |
| `"$P" -B tests/check_celeba_ablation_schedule.py` | `Ran 3 tests` · `OK` |
| `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 "$P" -B tests/check_wide_ffn.py --device cpu --output "$D/regression-wide.json"` | `WIDE_FFN_CPU_PASS` |
| `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 "$P" -B tests/check_upstream.py --upstream "$JIT_AUTHOR"` | `UPSTREAM_COMPATIBILITY_PASS` |
| `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 "$P" -B tests/check_midpoint_transfer.py` | `MIDPOINT_TRANSFER_CPU_PASS` |
| `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 "$P" -B tests/check_unconditional_sampler.py` | Identical final samples for SwiGLU, two-step midpoint and four-step midpoint |
| `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 "$P" -B tests/check_periodic_eval.py --output "$D/regression-periodic.json"` | Model, optimizer, both EMAs and training RNG matched bit for bit |
| `"$P" -B scripts/collect_celeba_ablation.py preflight` and `"$P" -B scripts/collect_celeba_ablation.py e0` | Collected completed jobs and verified source hashes |
| `"$P" -B scripts/submit_celeba_ablation.py --dry-run` | `16 training allocations, 16 FID50k allocations; dry run` |
| `bash -n slurm/celeba_ablation.slurm` and `git diff --check` | Passed |
| `git status --short --branch --untracked-files=all` | Branch `codex/20261130-celeba-ablation-m0`; only the files listed above |

## Questions

None.

## Notes

Formal training submissions: **0**. R2 and R5 are absent from the diff. The launcher rejected the dirty worktree as required. After review and commit, Claude can launch from a clean checkout whose source hashes match the readiness and E0 records.