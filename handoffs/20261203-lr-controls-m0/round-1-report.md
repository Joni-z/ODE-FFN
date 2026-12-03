STATUS: DONE

## Changes

S4 and R1-4x passed M0. The epoch-100 projection is **7.656 GPU-h** against the 9.000 gate. The four Torch jobs completed with exit `0:0` and used **0.362 GPU-h** in total. Claude owns the training launch after review.

The input was the clean assigned worktree at `c27555bc68d4dd18232a13b0e58849ac402e9ab6`. All paths below are relative to that worktree.

| Files | Change |
|---|---|
| `ffn.py`, `main_jit.py`, `util/misc.py` | Select the original native or R1 constructor and split the FFN parameters into fourfold-learning-rate groups while retaining their weight decay. |
| `util/celeba_ablation.py`, `util/ablation_proof.py` | Register the study, exact reference, empirical gate and source inventory. |
| `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py` | Schedule epoch-100 screens, validate a single-arm continuation, handle purged parents, report contrasts, decisions and allocated GPU-hours. |
| `slurm/celeba_ablation.slurm`, new `slurm/celeba_lrcontrols.slurm` | Route the new study to the advanced account and its own operations directory. |
| `tests/check_celeba_ablation.py`, `tests/check_celeba_width_results.py` | Reuse the CUDA loss/timing probe and the mock ledger for both arms. |
| New `tests/check_celeba_lrcontrols.py`, `tests/check_celeba_lrcontrols_results.py` | Prove tensor/RNG pairing, group membership, two-step scaling, legacy parity, receipt-based screens, job accounting and continuation. |
| New `docs/celeba128-lr-controls-20261203/{README.md,cpu.json,n1i-4x-reference.json,readiness.json,timing.json,E0.json}` | Reproduction and launch commands, paired CPU proof, pinned Torch reference, per-step CUDA losses, empirical and inherited timing, historical E0 receipts. |
| New `handoffs/20261203-lr-controls-m0/round-1-report.md` | This report. Local command logs are in the ignored sibling `run/` directory. |

## Checks

Both arms matched all 183 state tensors and the post-construction RNG of their own parent. S4 matched 130,405,632 total parameters and R1-4x matched 130,402,560. All 19 distinct legacy arm/order configurations reproduced the pinned main revision for the initial state, initial and active fixed-batch losses, all gradient digests and ordered optimizer groups. Resume refused mismatched FFN identities in both directions. [CPU checks](../../docs/celeba128-lr-controls-20261203/cpu.json)

| Arm | Group sizes at 5e-5 | Group sizes at 2e-4 | Max two-step FFN update error against 4× |
|---|---|---|---:|
| S4 | 90, 44 | 24 biases, 24 weights | 5.551e-17 |
| R1-4x | 90, 44 | 48 matrices | 2.220e-16 |

Each group has zero weight decay. The two-step float64 AdamW probe used common fixed gradients and measured each step separately. Every non-FFN update matched bit for bit.

Local commands below ran from the assigned worktree. The suite wrapper executes each remaining `tests/check_*.py` with the same interpreter, puts required output in `run/`, and supplies the pinned JiT upstream path to `check_upstream.py`. It disables the optional MPS branch for the CPU-only check. The isolated registration runner uses a copy of the same source and a non-null placeholder in the collector.

~~~sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
doc=docs/celeba128-lr-controls-20261203
d=handoffs/20261203-lr-controls-m0/run
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
"$P" -B tests/check_celeba_lrcontrols_results.py
"$P" -B -u tests/check_celeba_lrcontrols.py --output "$doc/cpu.json"
for test in tests/check_*.py; do
  name=$(basename "$test" .py)
  case "$name" in
    check_celeba_lrcontrols|check_celeba_lrcontrols_results) continue ;;
    check_upstream) "$P" -B -c 'import runpy,sys,torch; from unittest.mock import patch; sys.argv[0]="tests/check_upstream.py";sys.path.insert(0,"tests");patch.object(torch.backends.mps,"is_available",return_value=False).start();runpy.run_path(sys.argv[0],run_name="__main__")' --upstream /Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official ;;
    check_periodic_eval|check_wide_ffn) "$P" -B "$test" --output "$d/$name.json" ;;
    *) "$P" -B "$test" ;;
  esac
done
bash "$d/simulate-registration.sh"
"$P" -B scripts/submit_celeba_ablation.py --study lrcontrols --dry-run
for arm in swiglu_4x linear_shell_4x; do
  "$P" -B scripts/submit_celeba_ablation.py --study lrcontrols --continue-arm "$arm" --dry-run
done
for phase in status results; do
  "$P" -B scripts/collect_celeba_ablation.py --study lrcontrols "$phase"
done
~~~

| Check | Exit | Output |
|---|---:|---|
| CPU proof and all 21 local check scripts | 0 each | Two parent matches and 19 distinct main replays passed. The four collector/launcher tests include a non-null registered ledger. |
| Purged-parent Slurm stub | 0 | Checked the parent in `sacct` and both checkpoints. First train stage omitted `afterok`, subsequent dependencies resolved to the new job IDs. Repeating continuation issued zero additional submissions. |
| Mock screening and failure cases | 0 | An exact −1.000 continued, −0.9999 stopped, a missing FID stayed pending. A failed parent, a missing checkpoint and an unrelated controller error each blocked the fallback. A 9.00001 GPU-hour projection failed the gate. |
| Default dry run and both continuation dry runs | 0 each | Ten training and ten FID50k allocations through epoch 100. Each continuation printed three training and three FID allocations at 120/140/160. |
| Collector status and results before registration | 1 each, expected | Both exited with `lrcontrols launch commit is not registered`. |

Torch verified the 36-file source inventory with `sha256sum -c --quiet ../staged.sha256` from the staged source directory (exit 0). The N1i-4x reference receipt was written by FID job 25441215. It contains 35.624235569124835 and has SHA-256 `9e0891a3c817b0d32ac08d715ead3c6ed68cf7f44319d4664c90c8b64a0489a0`. [Receipt path and digest](../../docs/celeba128-lr-controls-20261203/n1i-4x-reference.json)

The isolated source-copy run also passed all 21 scripts with a non-null collector registration. The real worktree keeps `COMMITS['lrcontrols'] = None`. Both sets of exit codes are in `cpu.json`. `bash -n slurm/celeba_{ablation,lrcontrols}.slurm` (each separately), `git diff --check` and `git diff --cached --quiet` exited 0.

`python -B scripts/collect_celeba_ablation.py --study lrcontrols preflight` exited 0. Both H200 probes completed eight batch-256 updates with finite losses. S4 job 25481369 used 139 seconds and R1-4x job 25481370 used 105 seconds. Projected screen cost is 3.645 + 4.011 = **7.656 GPU-h** against the 9.000 gate and 10.000 actual-allocation cap. The inherited per-arm projections through 160 are 9.337 and 9.259 GPU-h. [CUDA](../../docs/celeba128-lr-controls-20261203/readiness.json) · [Timing](../../docs/celeba128-lr-controls-20261203/timing.json)

`python -B scripts/collect_celeba_ablation.py --study lrcontrols e0` exited 0. Both historical checkpoints matched their recorded SHA-256, sampler, seed, batch size, image count, EMA and reference split. Both receipts matched all 21 evaluator source hashes. [E0 receipts](../../docs/celeba128-lr-controls-20261203/E0.json)

| Historical EMA at 160 | Job | GPU | FID50k | Δ vs full-precision reference | Allocated seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25481371 | H100 80 GB | 24.305 | +0.001 | 527 |
| Dense K1 | 25481372 | H200 | 27.835 | +0.046 | 531 |

`python -B handoffs/20261203-lr-controls-m0/run/check-receipts.py` exited 0. It checked both full CPU suites, both empirical timing components and the 9.000 gate, the four Slurm accounting rows on `torch_pr_637_tandon_advanced`, and the Torch reference against its original bytes. It also ran the launcher's validation on the actual evidence with only the clean/tracked Git check simulated. Torch had no training ledger for this study. Total compute was 1,302 GPU-seconds (0.362 GPU-h) plus local CPU checks limited to at most two threads. [Exact M0 and coordinator launch commands](../../docs/celeba128-lr-controls-20261203/README.md)

## Questions

None.

## Notes

No deviations from the brief. The empirical estimator follows the overparameterization M0, using G2's H200 speed and completed gated allocations for S4, and N1's H200 speed and completed ungated allocations for R1-4x. The two ratios independently scale train and FID time. The inherited estimator sets Slurm job limits.

The initial registration simulation failed in its nested copy because Git listed the historical source relative to that copy. The runner now sets its Git directory and work tree explicitly. The assigned source and the Torch snapshot were unaffected. Only jobs 25481369 and 25481370 (preflights) and 25481371 and 25481372 (E0) were submitted.
