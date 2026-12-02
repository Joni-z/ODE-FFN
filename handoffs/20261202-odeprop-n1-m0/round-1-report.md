STATUS: DONE

N1 passed CPU, CUDA preflight and both E0 checks. The preview listed eight training stages and eight detached FID evaluations.

## Changes

| Files | Change |
|---|---|
| `ffn.py`, `main_jit.py` | Added `--ffn mlp --ode_hidden_dim 1200`. N1 draws the R1 block, then replaces its two dense operators with identity modules. Only the two bias-free projections carry FFN parameters. |
| `util/celeba_ablation.py`, `util/ablation_proof.py` | Registered study `n1`, its run name, parameter count and M0 source inventory. |
| `scripts/collect_celeba_ablation.py` | Added N1 − R1 and N1 − K1 in status and results. The two contrasts use the existing verdict at 120/140/160. The launch commit is unregistered. |
| `slurm/celeba_ablation.slurm`, new `slurm/celeba_n1.slurm` | Routed N1 through R1's staging and evaluation under account `torch_pr_637_tandon_advanced`. |
| `tests/check_celeba_ablation.py`, `tests/check_celeba_width_results.py` | Recorded every N1 preflight loss and extended the existing collector fixture to N1. |
| New `tests/check_celeba_n1.py`, `tests/check_celeba_n1_results.py` | Checked initialization, the formula, old arms, incompatible resumes, both collector verdicts and unregistered-launch refusal. |
| New `docs/celeba128-n1-20261202/{README.md,cpu.json,readiness.json,timing.json,E0.json}` | Launch commands, CPU checks, CUDA preflight, timing and historical checkpoint replays. |
| New `handoffs/20261202-odeprop-n1-m0/round-1-report.md` | This report. |

## Checks

**CPU.** All 12 FFNs contained 1,843,200 parameters each. The model contained 95,842,560. All 24 outer projections, all 159 retained state tensors and the post-construction RNG state equaled R1's at seed 0. The direct float64 formula had zero maximum absolute error. Fourteen existing model/order settings matched main (`01acdfd`) on initialization, fixed-batch loss and gradients with both the initial and opened output heads. All 17 CPU scripts exited 0. The collector reproduced the six published ablation, width and twin CSV/JSON files byte for byte in temporary directories. [CPU evidence](../../docs/celeba128-n1-20261202/cpu.json)

The N1 and R1 CLI recipes agreed on all 52 fields besides the FFN name.

Run from the assigned worktree. These commands omit only the redirection of each check's stdout and stderr to its own log.

~~~sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
d=handoffs/20261202-odeprop-n1-m0/run
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
"$P" -B tests/check_celeba_n1_results.py
"$P" -B tests/check_celeba_n1.py --output docs/celeba128-n1-20261202/cpu.json
for test in tests/check_*.py; do
  name=$(basename "$test" .py)
  case "$name" in
    check_celeba_n1|check_celeba_n1_results) continue ;;
    check_upstream) "$P" -B -c 'import runpy,sys,torch; from unittest.mock import patch; sys.argv[0]="tests/check_upstream.py";sys.path.insert(0,"tests");patch.object(torch.backends.mps,"is_available",return_value=False).start();runpy.run_path(sys.argv[0],run_name="__main__")' --upstream /Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official ;;
    check_periodic_eval|check_wide_ffn) "$P" -B "$test" --output "$d/$name.json" ;;
    *) "$P" -B "$test" ;;
  esac
done
~~~

**Torch staging.** The copy at `/scratch/zz5070/ODE_FFN/operations/celeba-n1-20261202/src/` matched all 5,703 files in its transfer manifest. The 32 M0 source digests also matched the CUDA and CPU receipts. The manifest is in the study's operations directory as `staged.sha256`.

| Command | Exit | Key output |
|---|---:|---|
| `cd "$ops/src" && sha256sum --check --quiet - < "$ops/staged.sha256"` on Torch | 0 | All staged files matched. |
| `"$P" -B scripts/collect_celeba_ablation.py --study n1 preflight` | 0 | Projected 9.220 GPU-h through epoch 160 including eight FID50k evaluations. |
| `"$P" -B scripts/submit_celeba_ablation.py --study n1 --dry-run` | 0 | 8 training allocations, 8 FID50k allocations. All 16 names and dependencies matched the registered stages. |
| `"$P" -B scripts/collect_celeba_ablation.py --study n1 status` and `results` | 1 each, expected | Both refused the unregistered launch before remote reads. |
| `bash -n slurm/celeba_n1.slurm`, `bash -n slurm/celeba_ablation.slurm`, `git diff --check`, `git diff --cached --quiet` | 0 each | Shell syntax, whitespace and index checks passed. |
| `"$P" -B scripts/collect_celeba_ablation.py --study n1 e0` | 0 | Native 24.352, K1 27.835. Both passed ±0.300. |

**Compute.** The Mac mini ran the CPU checks with one or two compute threads. The H200 preflight (25415483) used 143 GPU-seconds for eight batch-256 updates. All losses were finite (0.851–1.120), with 0.040 s per steady update and 10.543 GiB peak training memory. The E0 jobs each evaluated 50,000 images.

| Epoch-160 checkpoint | Job | GPU | FID50k | Δ from historical | GPU-seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25415484 | NVIDIA L40S | 24.352 | +0.048 | 1,280 |
| Dense K1 | 25415485 | NVIDIA H200 | 27.835 | +0.046 | 573 |

All three jobs used one GPU and exited `0:0`, totaling **1,996 GPU-seconds (0.554 GPU-h)**. The two E0 receipts match all 21 evaluator source digests, their historical checkpoint hashes and the historical evaluation settings. [Job evidence and launch commands](../../docs/celeba128-n1-20261202/README.md)

## Questions

None.

## Notes

- No deviation from the brief. The worktree was at `e127281` and main had advanced by one documentation-only commit (`01acdfd`) at the initial check. The regression proof used that main commit.
- The timing model projects 9.220 GPU-h for training and eight FIDs. Addendum 6 expected less than R1's measured 5.085 GPU-h. N1's full training cost is unmeasured.
- The verified edits remain uncommitted in the assigned worktree for Claude's review. Only the three M0 jobs were submitted. Training and registration of its launch commit remain with the coordinator.
