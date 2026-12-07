STATUS: DONE

## Changes

Worktree `/Users/mr.z/Projects/ODEFFN-worktrees/20261208-steplr-m0`, branch `claude/20261208-steplr-m0`, cut from `main` at `4e1e964`. Nothing is committed. The coordinator approved the two files outside the brief's Scope (`slurm/celeba_ablation.slurm`, `util/ablation_proof.py`; message `msg_8c9d3971d090`).

| File | Change |
|---|---|
| `ffn.py` | `MLP_INIT_ARMS` gains `mlp_init_3x` and `mlp_init_12x`; construction is `mlp_init`'s. |
| `util/misc.py` | `ffn_param_groups` scales 3 and 12 for the two arms. |
| `util/celeba_ablation.py` | `OVERPARAM` now lists its three MLP arms explicitly (`OVERPARAM_MLP`) so it does not grow with `MLP_INIT_ARMS`. New `STEPLR` study: ops `/scratch/zz5070/ODE_FFN/operations/celeba-steplr-20261208`, run names `20261208-mlp-init-{3x,12x}-w1200-s0`, 95,842,560 parameters, no screen gate. |
| `util/ablation_proof.py` | `steplr` added to every study tuple, plus `tests/check_celeba_steplr*.py`. Additive. |
| `slurm/celeba_ablation.slurm` | One `steplr)` case line. |
| new `slurm/celeba_steplr.slurm` | The overparam wrapper with the steplr ops path and study name. |
| `scripts/collect_celeba_ablation.py` | `COMMITS['steplr'] = None`; labels N1i-3x/N1i-12x. `preflight` validates the loss trace and the post-warmup group rates, and reuses N1i-4x's stage seconds when both H200 speed ratios are within 10 % (`timing.json: n1i_4x_reuse`). `status` prints GPU-h against the 14 GPU-h cap, D = N1i-12x − R1-4x or E = N1i-3x − R1, and X − N1i-4x per milestone, plus the verdict once 120/140/160 exist. `results` writes D, E and `versus_N1i-4x`. References: R1 (ablation), R1-4x (lr-controls), N1i-4x (overparam) `results.csv`. No operator files are requested for steplr. |
| `tests/check_celeba_ablation.py` | `cuda()`: for `steplr`, set the post-warmup rates, record losses and the group rates. Other studies are unchanged. |
| `tests/check_celeba_width_results.py` | Fixture parameter map gains the two arms; no operator snapshot for steplr. |
| new `tests/check_celeba_steplr.py` | Pairing, groups, 2-step update, resume refusal, legacy replay against `4e1e964` (22 arm/order pairs and 9 study definitions), earlier-study inventories, CPU-suite binding, and the CUDA preflight entry. |
| new `tests/check_celeba_steplr_results.py` | Schedule (16 + 16 stages, chain, no continuation), status/results contrasts and verdicts on a local fixture, rate validation, timing reuse, unregistered-commit refusal. |
| new `docs/celeba128-steplr-20261208/{README.md,cpu.json,readiness.json,timing.json,E0.json}` | M0 evidence and launch commands. |

Ignored helpers in the worktree's `handoffs/20261208-steplr-m0/run/`: `check-suite.sh`, `suite.json`, `stage.sh`, `staged.sha256`, `submit-m0.sh`, logs.

## Checks

Local interpreter `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python` (torch 2.10.0), one thread per script (`OMP/MKL/OPENBLAS/VECLIB/NUMEXPR_NUM_THREADS=1`, `TORCH_COMPILE_DISABLE=1`).

| Command | Exit | Key output |
|---|---:|---|
| `bash handoffs/20261208-steplr-m0/run/check-suite.sh` (every `tests/check_*.py` except the steplr proof; upstream with MPS off) | 0 | 24 scripts, all exit 0; `run/suite.json`. |
| `python -B tests/check_celeba_steplr.py --output docs/celeba128-steplr-20261208/cpu.json --suite handoffs/20261208-steplr-m0/run/suite.json` | 0 | `STEPLR_M0 cpu PASS`; the suite's exit codes are embedded. |
| `python -B tests/check_celeba_steplr_results.py` | 0 | 5 tests OK. |
| `python -B scripts/submit_celeba_ablation.py --study steplr --dry-run` | 0 | `16 training allocations, 16 FID50k allocations`: 8 + 8 per arm, epochs 20–160, each FID after its train stage, train stages chained. |
| `validate(STEPLR)` from `submit_celeba_ablation.py` on a committed scratch copy of the 40 inventory files plus the docs | 0 | The `--submit` gate passes (readiness, CPU/CUDA hashes, per-arm ≤ 15 GPU-h, E0). No Slurm call. |
| `bash -n` on both wrappers; `git diff --check`; `git diff --cached --quiet` | 0 | Index clean. |

**Requirement 1.**
- Both arms reproduce `mlp_init`'s 159 state tensors in order, bit for bit, and its post-construction RNG. Each has 95,842,560 parameters (1,843,200 per FFN), and its recipe equals `mlp_init_4x`'s except `ffn`.
- After warmup, groups of 90 and 44 tensors train at 5e-5 and the 24 projections at 1.5e-4 (3x) or 6e-4 (12x). Decay is 0. The tensors, groups and order are N1i-4x's.
- 2-step float64 AdamW check with identical random fixed gradients (production `TwoFlowFFN`/`LinearLayer`, `ffn_param_groups`, `lr_sched`):
  - Every non-projection update is bitwise equal.
  - The cumulative projection updates equal 3× or 12× the control's within 2.220e-16 (3x) and 1.110e-15 (12x). The float64 storage-rounding bounds, (scale+1)·steps·eps·max|p|, are 1.328e-15 and 4.320e-15.
  - My first fixed tolerance of 1e-15 failed at 1.110e-15 for 12x. That came from rounding of the stored parameters, so I replaced it with this bound.
- Resume refuses every pairing with the 21 other arms, in both directions.

**Requirement 2.**
- All 22 earlier arm/order pairs match `4e1e964` in initial state, initial and active loss, gradient digests and ordered optimizer groups. All nine earlier study definitions (ops, arms, counts, dates, gates) are equal.
- Every earlier study keeps exactly its `main` source and eval file list. The digest values cannot all stay identical, because `ffn.py` and `util/*.py` are in every inventory. Only files edited here differ. For example, overparam source has 34 files: 26 unchanged and 8 changed (`ffn.py`, the collector, `slurm/celeba_ablation.slurm`, `tests/check_celeba_ablation.py`, `tests/check_celeba_width_results.py`, `util/ablation_proof.py`, `util/celeba_ablation.py`, `util/misc.py`). The per-study lists are in `cpu.json: earlier_inventories`.
- Launched studies are unaffected: their collectors read hashes from their launch commits (`launch_eval_hashes`).

**Requirement 3, Torch.**
- `ssh torch` worked. The source was staged as exactly the 40 inventory files and `sha256sum -c` passed. A first tar copied macOS `._*` files; I deleted those 40 files, the check then passed, and `stage.sh` now sets `COPYFILE_DISABLE=1`.
- Submitted 05:48 on 8 Dec (`submit-m0.sh`). All jobs started within a few minutes and completed with exit `0:0` on `torch_pr_637_tandon_advanced`.
- `python -B scripts/collect_celeba_ablation.py --study steplr preflight` and `... e0` both exited 0.

| Job | Allocation | GPU | GPU-seconds | Result |
|---:|---|---|---:|---|
| 25939879 | preflight N1i-3x | H200 | 156 | 8 finite losses: 1.120, 0.979, 1.065, 1.071, 0.851, 1.004, 0.926, 0.862 |
| 25939880 | preflight N1i-12x | H200 | 101 | 8 finite losses: 1.120, 0.979, 1.065, 1.070, 0.850, 0.999, 0.916, 0.841 |
| 25939881 | E0 native, epoch 160 | H200 | 564 | FID50k 24.305, Δ +1.058e-3 |
| 25939882 | E0 K1, epoch 160 | H200 | 565 | FID50k 27.836, Δ +4.704e-2 |

- **Preflight rates.** The preflights ran at the post-warmup rates from the first update. The groups recorded on the GPU are 90/44 tensors at 5e-5 and 24 at 1.5e-4 or 6e-4. The first three losses agree across arms because the zero-initialized head and AdaLN block the FFN gradients at the first update.
- **Timing.** Speed ratios against N1i-4x's H200 preflight are train 1.010 and Heun50 1.008 (3x), and 1.000 and 1.001 (12x). Both are within 10 %, so both arms reuse N1i-4x's stage seconds: limits of 74 minutes (train) and 29 minutes (FID), 9.061 GPU-h inherited per arm. N1i-4x's actual 16 allocations to epoch 160 were 3.813 GPU-h, which projects 7.627 GPU-h for both arms against the 14 GPU-h cap.
- **E0.** It was rerun, not reused: the steplr eval inventory has `slurm/celeba_steplr.slurm` instead of `celeba_overparam.slurm`, and 8 digests differ. Both receipts match the overparam and K1-4x E0 checkpoint SHA-256, seed, EMA, image count, batch, sampler and data reference.
- M0 total: **1,386 GPU-seconds (0.385 GPU-h)**.

**Requirement 4.** The dry run is shown above. No training chain was submitted.

## Questions

None. The scope question was answered by the coordinator.

## Notes

- **Launch.** Merge, then clone the merged commit to `$ops/committed-<commit>` on Torch and run `submit_celeba_ablation.py --study steplr --submit` (README "Coordinator launch"). Then set `COMMITS['steplr']`.
- **Launch identity.** The preflight receipts bind the staged source. Its hashes equal the current worktree's, because no inventory file changed after staging; `run/staged.sha256` was re-diffed before `cpu.json` was written. Committing the worktree exactly as it is keeps `validate()` passing. Any edit to an inventory file before launch requires a new `cpu.json`, preflight and E0.
- **Unvalidated preflights.** `submit_celeba_ablation.validate()` was not changed (out of scope). It does not re-validate steplr's preflight losses; the collector's `preflight` phase does.
- **Step-rate check.** The 2-step check uses a small float64 model with the production classes, as in the overparam M0. The real-model grouping is checked separately on the full 95.8M-parameter model.
